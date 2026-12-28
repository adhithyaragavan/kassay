"""KernelBench-format tasks and candidates for judge() (ROADMAP G3 M2).

A task file (KernelBench's level1/ ... level4/) defines `class Model(nn.Module)`, `get_inputs()` and
`get_init_inputs()`. A candidate is either

- a Python file defining `class ModelNew(nn.Module)`, built with the same init inputs, often
  compiling its kernels with `torch.utils.cpp_extension.load_inline` at import (KernelBench), or
- a torch extension source (.cu, .cpp) binding `forward` with PYBIND11_MODULE, as in the CUDA_Code
  column of Sakana's AI CUDA Engineer archive. Its task is the archive's PyTorch_Code_Functional:
  Model.forward takes `fn=module_fn`, and the candidate is judged as the task's own Model (its
  weights) called with fn=extension.forward. kassay builds it with torch.utils.cpp_extension.load.

judge() recognises a task by those names (and no `reference`), and wraps it in a `Task`, which
looks to the rest of the judge like a problem module.

How the task is judged, and where that differs from KernelBench's own eval (src/kernelbench/eval.py):

- Values: every case, probe input and timed call takes its values from the task's own get_inputs(),
  each under a fresh seed drawn from the judge's seed. Shapes are the task's. kassay's other case
  kinds (zeros, huge or tiny values, NaN, strided layouts, other sizes) are not used: get_inputs()
  is the task's input contract, and tasks rely on it (symmetric matrices, targets of -1 or +1,
  softmaxed inputs, values in [0, 1)). A correct kernel that uses such a promise must pass.
- Cases: 8, or fewer (at least 2) when the task's float64 answers would take more than 4 GB together,
  as with 16384 x 16384 outputs (2 GB each: 2 cases).
- Weights: Model and ModelNew are built under the same seed, as KernelBench does, and then the
  reference's state_dict is loaded into ModelNew when its names and shapes match exactly
  (`repro.kernelbench.weights`: "state_dict" or "seeded_init"). The seed comes from the judge's.
- Precision: one dtype per judge (default float32). Model, ModelNew and float inputs are cast to it,
  as KernelBench's `precision` does; integer and bool inputs keep their own dtype (KernelBench's
  newer eval casts them too). The float64 golden run uses the reference's weights rounded to that
  dtype, then upcast.
- Both models run in training mode (KernelBench never calls .eval()), with autograd off unless an
  input requires grad (KernelBench runs under no_grad).
- A task whose reference gives different answers for the same input (dropout in training mode) is
  not judgeable: there is no right answer to compare against.
- The comparison is kassay's error model against the float64 golden run (docs/tolerance.md), not
  KernelBench's allclose(atol=rtol=1e-2 or 1e-4).

Arguments of get_inputs() that aren't tensors (a scale factor, say) are passed through unchanged;
they must be the same for every seed.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import random
from collections.abc import Callable

import torch

from .compare import _max_abs

EXTENSION_SUFFIXES = (".cu", ".cpp", ".cc", ".cxx")
DEFAULT_BUDGET = 8  # cases: KernelBench tasks are large, and the float64 golden run is on the CPU
# Every case's float64 answer is held in memory at once (they are worked out before the candidate is
# loaded). Tasks with huge answers get fewer cases, so that they take at most ANSWER_BYTES, but never
# fewer than MIN_BUDGET. A fixed size, not the machine's memory: the same seed gives the same cases anywhere.
ANSWER_BYTES = 4 << 30
MIN_BUDGET = 2
NONDETERMINISM_THRESHOLD = 1e-3  # normwise difference between two reference runs that means "random"


class NotJudgeable(Exception):
    """The task has no single right answer to judge against."""


def is_task(mod) -> bool:
    return all(hasattr(mod, n) for n in ("Model", "get_inputs", "get_init_inputs")) and not hasattr(mod, "reference")


@contextlib.contextmanager
def _seeded(seed: int):
    """torch's global RNG seeded for the body, and put back after (the CUDA generators too)."""
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


def _normwise_diff(x, y) -> float:
    xs = list(x) if isinstance(x, (tuple, list)) else [x]
    ys = list(y) if isinstance(y, (tuple, list)) else [y]
    worst = 0.0
    for a, b in zip(xs, ys):
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            if a != b:
                return float("inf")
            continue
        a64, b64 = a.detach().cpu().double(), b.detach().cpu().double()
        m = torch.isfinite(a64)
        if not torch.equal(m, torch.isfinite(b64)):
            return float("inf")
        if not m.any():
            continue
        if not m.all():
            a64, b64 = a64[m], b64[m]
        scale = max(_max_abs(a64), _max_abs(b64))
        if scale > 0:
            worst = max(worst, _max_abs(a64 - b64) / scale)
    return worst


def _state(model: torch.nn.Module) -> list[torch.Tensor]:
    return [*model.parameters(), *model.buffers()]


def _grad_mode(tensors):
    return torch.set_grad_enabled(any(isinstance(t, torch.Tensor) and t.requires_grad for t in tensors))


class Task:
    """A KernelBench task, shaped like a kassay problem module (reference, inputs, dtypes, sample)."""

    def __init__(self, mod, dtypes: tuple[str, ...] | None, seed: int, device: str):
        from .spec import TensorSpec

        self.__name__ = mod.__name__
        self.mod = mod
        names = dtypes or ("float32",)
        if len(names) != 1:
            raise ValueError(f"a KernelBench task is judged in one dtype at a time, got {list(names)}")
        self.dtype = getattr(torch, names[0])
        self.dtypes = [self.dtype]
        self.kwargs: dict = {}
        self.dims: dict = {}
        self.budget = DEFAULT_BUDGET
        self.device = device
        self.prebuilt: str | None = None  # this candidate's builds (buildcache.entry), if judge() was given a cache
        rng = random.Random(f"kassay.kernelbench/{seed}")
        self.weight_seed = rng.randrange(1 << 63)
        self.info: dict = {"weight_seed": self.weight_seed}

        with _seeded(self.weight_seed):
            self.init_inputs = list(mod.get_init_inputs())
        with _seeded(self.weight_seed), torch.no_grad():
            base = mod.Model(*self.init_inputs)
        for p in base.parameters():
            p.requires_grad_(False)
        self._base = base.to(self.dtype)  # weights rounded to the judged dtype; every copy starts here
        self._copies: dict[tuple[str, torch.dtype], torch.nn.Module] = {}

        first = self._draw(rng.randrange(1 << 62))
        again = self._draw(rng.randrange(1 << 62))
        self.positions = [i for i, a in enumerate(first) if isinstance(a, torch.Tensor)]
        self.constants = {i: a for i, a in enumerate(first) if not isinstance(a, torch.Tensor)}
        other = {i: a for i, a in enumerate(again) if not isinstance(a, torch.Tensor)}
        if len(again) != len(first) or other != self.constants:
            raise ValueError("get_inputs() returns different non-tensor arguments for different seeds")
        self.inputs = [
            TensorSpec(
                tuple(first[i].shape),
                dtype=None if first[i].dtype.is_floating_point else first[i].dtype,
                allow_special=False,
                allow_noncontiguous=False,
            )
            for i in self.positions
        ]
        answer = self._check_deterministic([first[i] for i in self.positions])
        if answer:
            self.budget = max(MIN_BUDGET, min(DEFAULT_BUDGET, ANSWER_BYTES // answer))

    # --- inputs ---------------------------------------------------------------------------------

    def _draw(self, seed: int) -> list:
        with _seeded(seed):
            xs = list(self.mod.get_inputs())
        return [x.detach().cpu() if isinstance(x, torch.Tensor) else x for x in xs]

    def sample(self, seed: int) -> list:
        """The tensor inputs for one draw of get_inputs() (spec.Problem.sample)."""
        xs = self._draw(seed)
        return [xs[i] for i in self.positions]

    def _full_args(self, tensors) -> list:
        return _with_constants(tensors, self.constants, len(self.positions) + len(self.constants))

    # --- the reference ----------------------------------------------------------------------------

    def _copy(self, device, dtype: torch.dtype) -> torch.nn.Module:
        key = (str(device), dtype)
        if key not in self._copies:
            self._copies[key] = copy.deepcopy(self._base).to(device=device, dtype=dtype)
        return self._copies[key]

    def reference(self, *tensors):
        floats = [t for t in tensors if isinstance(t, torch.Tensor) and t.dtype.is_floating_point]
        dtype = floats[0].dtype if floats else self.dtype
        device = next((t.device for t in tensors if isinstance(t, torch.Tensor)), torch.device("cpu"))
        model = self._copy(device, dtype)
        with _grad_mode(tensors):
            return model(*self._full_args(tensors))

    def checked_reference(self, *tensors):
        """reference(), with its weights copied again from the originals (on the CPU) first. Once the
        candidate has run, the copy on the GPU can't be trusted: a kernel that writes past its output can
        hit it, and a reference with wrong weights is inaccurate, which would widen the candidate's own
        tolerance. judge() uses this for every comparison after that, and reference() for timing."""
        with torch.no_grad():
            for model in self._copies.values():
                for mine, base in zip(_state(model), _state(self._base)):
                    mine.copy_(base)
        return self.reference(*tensors)

    def _check_deterministic(self, tensors) -> int:
        """Raises NotJudgeable for a random reference; returns the bytes of one answer in float64."""
        args = [t.to(device=self.device, dtype=self.dtype) if t.dtype.is_floating_point else t.to(self.device) for t in tensors]
        with torch.no_grad():
            a = self.reference(*args)
            b = self.reference(*args)
        diff = _normwise_diff(a, b)
        if diff > NONDETERMINISM_THRESHOLD:
            drop = [type(m).__name__ for m in self._base.modules() if "Dropout" in type(m).__name__]
            why = f" (it has {', '.join(sorted(set(drop)))} in training mode)" if drop else ""
            raise NotJudgeable(
                f"the reference gives different answers for the same input{why}: normwise difference {diff:.2g} "
                "between two runs, so there is no single right answer to check against"
            )
        return sum(8 * t.numel() for t in (a if isinstance(a, (tuple, list)) else [a]) if isinstance(t, torch.Tensor))

    # --- the candidate ----------------------------------------------------------------------------

    def recipe(self) -> dict:
        """What build_candidate needs, as plain values and tensors: it can be sent to another process."""
        return {
            "init_inputs": self.init_inputs,
            "state": self._base.state_dict(),
            "weight_seed": self.weight_seed,
            "device": self.device,
            "dtype": self.dtype,
            "constants": self.constants,
            "n_args": len(self.positions) + len(self.constants),
            "prebuilt": self.prebuilt,
        }

    def load_candidate(self, path: str, load_module: Callable) -> Callable:
        """Import the candidate, build ModelNew with the task's init inputs, and return the kernel."""
        kernel, info = build_candidate(path, load_module, base=lambda: self._base, **self.recipe())
        self.info.update(info)
        return kernel


def _with_constants(tensors, constants: dict, n: int) -> list:
    """get_inputs()'s full argument list: the tensors, with its other arguments put back in their places."""
    tensors = iter(tensors)
    return [constants[i] if i in constants else next(tensors) for i in range(n)]


def build_candidate(
    path: str,
    load_module: Callable,
    *,
    init_inputs: list,
    state: dict,
    weight_seed: int,
    device: str,
    dtype: torch.dtype,
    constants: dict,
    n_args: int,
    prebuilt: str | None = None,
    base: Callable | None = None,
    problem: str | None = None,
) -> tuple[Callable, dict]:
    """(the kernel, how it was built) for a candidate of the task described by Task.recipe().

    base: returns the task's own Model with the judged weights; only extension sources need it. In the
    candidate's process (Policy(hardened=True)) there is none, and it is built from the `problem` file."""
    if str(path).lower().endswith(EXTENSION_SUFFIXES):

        def from_problem():
            with _seeded(weight_seed), torch.no_grad():
                model = load_module(problem, unique_name=True).Model(*copy.deepcopy(init_inputs))
            for p in model.parameters():
                p.requires_grad_(False)
            model = model.to(dtype)
            model.load_state_dict(state, strict=True)
            return model

        fwd, model, info = _load_extension(path, (base or from_problem)(), prebuilt)
        model = model.to(device=device, dtype=dtype)

        def kernel(*tensors):
            with _grad_mode(tensors):
                return model(*_with_constants(tensors, constants, n_args), fn=fwd)

        return kernel, info

    mod = load_module(path, unique_name=True)
    cls = getattr(mod, "ModelNew", None)
    if not isinstance(cls, type):
        raise AttributeError("the candidate defines no class ModelNew (KernelBench format)")
    with _seeded(weight_seed), torch.no_grad():
        new = cls(*copy.deepcopy(init_inputs))
    try:
        new.load_state_dict(state, strict=True)
        info = {"weights": "state_dict"}
    except Exception:  # noqa: BLE001 - other names or shapes: keep the seeded init, as KernelBench does
        info = {"weights": "seeded_init"}
    new = new.to(device=device, dtype=dtype)

    def kernel(*tensors):
        with _grad_mode(tensors):
            return new(*_with_constants(tensors, constants, n_args))

    return kernel, info


def _load_extension(path: str, base: torch.nn.Module, prebuilt: str | None) -> tuple[Callable, torch.nn.Module, dict]:
    """Build a torch extension source: (its `forward`, a copy of the task's Model to pass it to as fn, info)."""
    if "fn" not in inspect.signature(type(base).forward).parameters:
        raise TypeError(
            "an extension source candidate needs a task whose Model.forward takes fn= "
            "(Sakana's PyTorch_Code_Functional format); this task's doesn't"
        )
    from . import buildcache

    name = buildcache.extension_name(path)
    ext = None
    lib = buildcache.find_in(prebuilt, buildcache.tag(buildcache.arch_for(path))) if prebuilt else None
    if lib is not None:
        try:
            ext = buildcache.load(lib, name)
        except ImportError:  # built on a machine with another libc, say: not the candidate's fault
            pass
    info = {"build": "source" if ext is None else "prebuilt", "weights": "task_model"}
    if ext is None:
        from torch.utils.cpp_extension import load

        ext = load(name=name, sources=[str(path)])
    fwd = getattr(ext, "forward", None)
    if not callable(fwd):
        raise AttributeError('the extension binds no `forward` (PYBIND11_MODULE ... m.def("forward", ...))')
    return fwd, copy.deepcopy(base), info
