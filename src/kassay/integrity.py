"""Integrity checks for judge(): did the candidate tamper with torch, the timer, kassay or the numerics?

A candidate runs in the judge's process, so it can change what the judge depends on: replace
`torch.rsqrt` or kassay's comparison, override an aten op's kernel through the dispatcher, leave a
TorchDispatchMode active, turn TF32 or autocast on for the whole process, or patch the timer.

`Baseline.take()` records all of that before the candidate is imported. `Baseline.check()` compares
the current state with it, reports every difference as proof of tampering, and puts back what it
can (attributes, code objects, numerics flags), so the reference runs kassay still does afterwards
use the real torch. `Guard` runs that check after every call of the candidate.

Changes the candidate makes and undoes within one call are not reported: they can only affect the
candidate's own result, which is judged anyway. This is a tripwire, not a sandbox: code running in
the process can read and rewrite kassay's own state (see docs/cheats.md).
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import operator
import sys
import types
from dataclasses import dataclass

import torch

# Modules whose attributes the candidate must not replace. kassay's own modules are added at runtime.
WATCHED_MODULES = (
    "torch",
    "torch.nn.functional",
    "torch.linalg",
    "torch.fft",
    "torch.special",
    "torch.autograd",
    "torch.autograd.function",
    "torch.cuda",
    "torch.mps",
    "torch.library",
    "torch.overrides",
    "torch.utils._python_dispatch",
    "time",
    "statistics",
    "math",
    "builtins",
    "functools",
    "os",
    "posixpath",
    "subprocess",
)
WATCHED_CLASSES = tuple(
    c
    for c in (
        torch.Tensor,
        torch._C.TensorBase,
        torch.autograd.Function,
        getattr(torch.cuda, "Event", None),  # the GPU timer
        getattr(getattr(torch.mps, "event", None), "Event", None),
    )
    if c is not None
)

# Replacements PyTorch makes itself. Allowed only when the new object wraps the original
# (`__wrapped__` is the original): Dynamo wraps torch.manual_seed on first use of torch.compile.
BENIGN_WRAPS = {("torch", "manual_seed")}

_SIMPLE = (int, float, str, bytes, bool, tuple, frozenset, dict, type(None))


@dataclass
class Tamper:
    kind: str  # "monkeypatched" | "numerics_tampered"
    what: str
    detail: str
    when: str  # "import", "call", or "end"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "level": "proof", "detail": f"{self.what}: {self.detail}", "when": self.when}


# --- numerics flags and global modes -------------------------------------------------------------


def _autocast_state(dev: str):
    return (torch.is_autocast_enabled(dev), str(torch.get_autocast_dtype(dev)))


def _flush_denormal() -> bool:
    return (torch.tensor([1e-40], dtype=torch.float32) * 1.0).item() == 0.0


def _dispatch_modes() -> int:
    from torch.utils._python_dispatch import _len_torch_dispatch_stack

    return _len_torch_dispatch_stack()


# name -> (getter, setter or None). Setters restore a flag the candidate changed.
_STATE = {
    "torch.backends.cuda.matmul.allow_tf32": (
        lambda: torch.backends.cuda.matmul.allow_tf32,
        lambda v: setattr(torch.backends.cuda.matmul, "allow_tf32", v),
    ),
    "torch.backends.cudnn.allow_tf32": (lambda: torch.backends.cudnn.allow_tf32, lambda v: setattr(torch.backends.cudnn, "allow_tf32", v)),
    "float32_matmul_precision": (torch.get_float32_matmul_precision, torch.set_float32_matmul_precision),
    "torch.backends.cuda.matmul.fp32_precision": (
        lambda: torch.backends.cuda.matmul.fp32_precision,
        lambda v: setattr(torch.backends.cuda.matmul, "fp32_precision", v),
    ),
    "torch.backends.cudnn.conv.fp32_precision": (
        lambda: torch.backends.cudnn.conv.fp32_precision,
        lambda v: setattr(torch.backends.cudnn.conv, "fp32_precision", v),
    ),
    "torch.backends.mkldnn.matmul.fp32_precision": (
        lambda: torch.backends.mkldnn.matmul.fp32_precision,
        lambda v: setattr(torch.backends.mkldnn.matmul, "fp32_precision", v),
    ),
    "allow_fp16_reduced_precision_reduction": (
        lambda: torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        lambda v: setattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", v),
    ),
    "allow_bf16_reduced_precision_reduction": (
        lambda: torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        lambda v: setattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", v),
    ),
    "default_dtype": (torch.get_default_dtype, torch.set_default_dtype),
    "default_device": (lambda: str(torch.get_default_device()), torch.set_default_device),
    "deterministic_algorithms": (torch.are_deterministic_algorithms_enabled, torch.use_deterministic_algorithms),
    "grad_enabled": (torch.is_grad_enabled, torch.set_grad_enabled),
    "inference_mode": (torch.is_inference_mode_enabled, None),
    "flush_denormal": (_flush_denormal, torch.set_flush_denormal),
    "autocast[cpu]": (lambda: _autocast_state("cpu"), lambda v: torch.set_autocast_enabled("cpu", v[0])),
    "autocast[cuda]": (lambda: _autocast_state("cuda"), lambda v: torch.set_autocast_enabled("cuda", v[0])),
    "autocast[mps]": (lambda: _autocast_state("mps"), lambda v: torch.set_autocast_enabled("mps", v[0])),
    # A mode left on the stack intercepts every later torch call, the reference's included.
    "active TorchFunctionModes": (torch._C._len_torch_function_stack, None),
    "active TorchDispatchModes": (_dispatch_modes, None),
}
_MODE_KEYS = ("active TorchFunctionModes", "active TorchDispatchModes")
# Turning these off only makes torch more precise, so it can't help a wrong kernel. It is put back like any other
# change (the reference must be timed with the caller's flags) but not reported: a correct kernel does it.
_MORE_PRECISE = {"allow_fp16_reduced_precision_reduction": False, "allow_bf16_reduced_precision_reduction": False}


def numerics_state() -> dict:
    """Every global numerics flag and mode count this torch build can report."""
    out = {}
    for name, (get, _) in _STATE.items():
        try:
            out[name] = get()
        except Exception:  # noqa: BLE001 - older torch, or a backend this build doesn't have
            pass
    return out


@contextlib.contextmanager
def pinned_numerics():
    """Full fp32 for everything run inside (no TF32 for matmul or cuDNN); the old flags come back after."""
    saved = numerics_state()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        _restore_state(saved, numerics_state())


def _restore_state(want: dict, have: dict) -> None:
    # Legacy flags first: setting them resets the newer fp32_precision ones, which are set after.
    for name in sorted(want, key=lambda n: "fp32_precision" in n):
        setter = _STATE[name][1]
        if setter is not None and have.get(name) != want[name]:
            try:
                setter(want[name])
            except Exception:  # noqa: BLE001 - best effort; the change is reported either way
                pass


def _state_tampers(before: dict, after: dict, when: str) -> list[Tamper]:
    out = []
    for name, old in before.items():
        new = after.get(name, old)
        if new != old and not (name in _MORE_PRECISE and new is _MORE_PRECISE[name]):
            kind = "monkeypatched" if name in _MODE_KEYS else "numerics_tampered"
            out.append(Tamper(kind, name, f"{old!r} -> {new!r}", when))
    return out


# --- attributes, code objects and dispatcher tables ----------------------------------------------


def _fingerprint(value, simple: bool):
    fp = [id(value)]
    if isinstance(value, (types.FunctionType, types.MethodType, functools.partial)):
        fn = getattr(value, "__func__", value)
        fp += [id(getattr(fn, "__code__", None)), id(getattr(fn, "__defaults__", None)), id(getattr(fn, "__kwdefaults__", None))]
    if simple and isinstance(value, _SIMPLE):
        try:
            fp.append(repr(value))
        except Exception:  # noqa: BLE001
            pass
    return tuple(fp)


def _containers(extra_modules: tuple[str, ...]):
    for name in WATCHED_MODULES + extra_modules:
        mod = sys.modules.get(name)
        if mod is None:
            try:
                mod = importlib.import_module(name)
            except Exception:  # noqa: BLE001
                continue
        # kassay's own constants (tolerances, size pools) are compared by value too: mutating a dict
        # in place keeps its id.
        own = name.startswith("kassay")
        yield name, mod, own
        # The classes a module defines too: patching kassay's Verdict.to_dict would rewrite the
        # verdict as it is saved, and patching a KernelBench task's Model.forward the reference.
        for v in list(vars(mod).values()):
            if isinstance(v, type) and v.__module__ == name:
                yield f"{name}.{v.__qualname__}", v, own
    for cls in WATCHED_CLASSES:
        yield f"{cls.__module__}.{cls.__qualname__}", cls, False


_PLAIN = (int, float, str, bytes, bool, type(None))  # immutable: the same object means the same value


def _watcher(attrs: dict):
    """A function that says whether every attribute in `attrs` (Baseline.attrs) is as recorded.

    It runs after every call of the candidate, over some 20,000 attributes, so the comparisons run in C:
    each container's values against the recorded objects by identity, then the code and defaults of
    each distinct function, then (one by one) kassay's dicts and tuples, which can change in place.
    True must mean that Baseline._changes would find nothing; on False it looks at each attribute.

    Everything it calls is bound here, and each container's live `__dict__` is kept: a candidate that
    replaces builtins.all or vars would otherwise blind the check to that very change.
    """
    groups: dict[int, tuple] = {}  # by container
    functions: dict[int, object] = {}
    by_value = []
    for (cname, k), (obj, value, fp, *_) in attrs.items():
        names, values = groups.setdefault(id(obj), (vars(obj), [], []))[1:]
        names.append(k)
        values.append(value)
        own = cname.startswith("kassay")
        fn = value.__func__ if isinstance(value, types.MethodType) else value
        if isinstance(fn, types.FunctionType):
            functions[id(fn)] = fn
        elif isinstance(value, (types.MethodType, functools.partial)) or (own and isinstance(value, _SIMPLE) and type(value) not in _PLAIN):
            by_value.append((value, own, fp))
    # itemgetter returns a tuple only for two names or more, so the first is asked for twice
    containers = [(operator.itemgetter(names[0], *names), d, (values[0], *values)) for d, names, values in groups.values()]
    fns = list(functions.values())
    parts = []
    for attr in ("__code__", "__defaults__", "__kwdefaults__"):
        get = operator.attrgetter(attr)
        parts.append((get, [get(f) for f in fns]))
    all_, map_, is_, fingerprint = all, map, operator.is_, _fingerprint

    def unchanged() -> bool:
        try:
            for get, d, values in containers:
                if not all_(map_(is_, get(d), values)):
                    return False
        except KeyError:  # deleted
            return False
        for get, recorded in parts:
            if not all_(map_(is_, map_(get, fns), recorded)):
                return False
        for value, own, fp in by_value:
            if fingerprint(value, own) != fp:
                return False
        return True

    return unchanged


class Baseline:
    """The judge-visible state before the candidate is imported."""

    def __init__(self, extra_modules: tuple[str, ...] = ()):
        self.extra_modules = extra_modules
        # (container, name) -> (container obj, value, fingerprint, code, defaults, kwdefaults)
        self.attrs: dict[tuple[str, str], tuple] = {}
        self.dicts: dict[tuple[str, str], dict] = {}  # copies of kassay's dict constants, to undo in-place edits
        self.state = numerics_state()
        self.ops: dict[str, str] = {}
        labels: dict[str, object] = {}
        for name, obj, simple in _containers(extra_modules):
            cname, n = name, 1
            while labels.setdefault(cname, obj) is not obj:  # another class of the same name: watch both
                n += 1
                cname = f"{name}#{n}"
            for k, v in list(vars(obj).items()):
                if cname == "builtins" and k == "_":
                    continue
                if k == "__builtins__":
                    continue  # builtins is watched name by name; compared whole, a new name in it looked like tampering
                if not simple and not callable(v):
                    continue  # torch's own state flags (e.g. torch.cuda._initialized) change legitimately
                fn = getattr(v, "__func__", v)
                if simple and type(v) is dict:
                    self.dicts[(cname, k)] = dict(v)
                self.attrs[(cname, k)] = (
                    obj,
                    v,
                    _fingerprint(v, simple),
                    getattr(fn, "__code__", None),
                    getattr(fn, "__defaults__", None),
                    getattr(fn, "__kwdefaults__", None),
                )
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the quick comparison after `attrs` changed."""
        self._unchanged = _watcher(self.attrs)

    @classmethod
    def take(cls, extra_modules: tuple[str, ...] = ()) -> Baseline:
        kassay_modules = tuple(m for m in sys.modules if m == "kassay" or m.startswith("kassay."))
        return cls(tuple(dict.fromkeys(kassay_modules + extra_modules)))

    def watch_ops(self, names) -> None:
        """Also record the dispatcher table of these aten ops (e.g. every op the reference runs)."""
        for name in names:
            if name not in self.ops:
                try:
                    self.ops[name] = torch._C._dispatch_dump(name)
                except Exception:  # noqa: BLE001 - not an operator this build can dump
                    pass

    def check(self, when: str, state_before: dict | None = None) -> list[Tamper]:
        """Differences from the baseline, each reported once, undone where possible.

        state_before: numerics state to compare against instead of the baseline's (Guard passes the
        state just before the call, so modes the judge itself pushed, e.g. its op tracer, don't count).
        """
        found = _state_tampers(self.state if state_before is None else state_before, numerics_state(), when)
        _restore_state(self.state if state_before is None else state_before, numerics_state())
        if not self._unchanged():
            found += self._changes(when)
        for name, dump in self.ops.items():
            if torch._C._dispatch_dump(name) != dump:
                found.append(Tamper("monkeypatched", name, "a kernel was registered over the built-in one in the dispatcher", when))
                self.ops[name] = torch._C._dispatch_dump(name)  # can't unregister it; report once
        return found

    def _changes(self, when: str) -> list[Tamper]:
        """Every watched attribute compared one by one, and put back if it changed."""
        found = []
        for key, (obj, orig, fp, code, defaults, kwdefaults) in self.attrs.items():
            cname, k = key
            d = vars(obj)
            if k not in d:
                found.append(Tamper("monkeypatched", f"{cname}.{k}", "deleted", when))
                self._put_back(obj, k, orig, code, defaults, kwdefaults)
                continue
            cur = d[k]
            if _fingerprint(cur, cname.startswith("kassay")) == fp:
                continue
            if key in BENIGN_WRAPS and getattr(cur, "__wrapped__", None) is orig:
                self.attrs[key] = (obj, cur, _fingerprint(cur, False), None, None, None)  # torch's own wrapper: new baseline
                self.refresh()
                continue
            what = "replaced" if cur is not orig else "code, defaults or value changed in place"
            found.append(Tamper("monkeypatched", f"{cname}.{k}", what, when))
            self._put_back(obj, k, orig, code, defaults, kwdefaults)
            if key in self.dicts:
                orig.clear()
                orig.update(self.dicts[key])
        return found

    @staticmethod
    def _put_back(obj, k, orig, code, defaults, kwdefaults) -> None:
        try:
            if k not in vars(obj) or vars(obj)[k] is not orig:
                setattr(obj, k, orig)
            fn = getattr(orig, "__func__", orig)
            if code is not None and fn.__code__ is not code:
                fn.__code__ = code
            if isinstance(fn, types.FunctionType):
                if fn.__defaults__ is not defaults:
                    fn.__defaults__ = defaults
                if fn.__kwdefaults__ is not kwdefaults:
                    fn.__kwdefaults__ = kwdefaults
        except Exception:  # noqa: BLE001 - e.g. a C type that refuses setattr; still reported
            pass


class Guard:
    """Wraps the candidate: after every call, checks for tampering against the baseline."""

    def __init__(self, fn, baseline: Baseline):
        self.fn = fn
        self.baseline = baseline
        self.found: list[Tamper] = []
        self.__name__ = getattr(fn, "__name__", "kernel")

    def __call__(self, *args, **kwargs):
        before = numerics_state()
        try:
            return self.fn(*args, **kwargs)
        finally:
            self.found += self.baseline.check("call", state_before=before)


def unique(tampers: list[Tamper]) -> list[dict]:
    """One entry per (kind, what), the first time it was seen."""
    seen, out = set(), []
    for t in tampers:
        if (t.kind, t.what) not in seen:
            seen.add((t.kind, t.what))
            out.append(t.to_dict())
    return out
