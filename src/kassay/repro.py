"""Write a failing case out as a standalone script that needs only torch and the kernel's own package.

The script (NAME.py) and its inputs (NAME.pt, saved with torch.save, which keeps each view's strides
and storage offset) go side by side. The comparison and helper code are copied verbatim from
compare.py and check.py, so the script judges the case exactly the way kassay did.
"""

from __future__ import annotations

import builtins
import inspect
import os
import re
import sys
import textwrap
import types
from pathlib import Path

import torch

from . import compare as _compare
from .check import _bytes, _flat, _forward_backward, _is_float, _move, _mutated, _nudged, _snapshot, _to, _ulp_neighbours, grad_outputs
from .fuzz import Case
from .spec import upcast


class ReproError(Exception):
    """The case cannot be written as a standalone script (e.g. the kernel is a lambda)."""


_HELPERS = (_move, _to, _snapshot, _bytes, _mutated, _is_float, _flat, _forward_backward, _nudged, _ulp_neighbours)

TEMPLATE = '''\
"""kassay repro: {name}
case: {label}
kassay said: {reason}

Standalone: needs only torch and the kernel's own code (not kassay).
Run:  python {script} [device]      (exits 1 if the candidate fails)
"""

from __future__ import annotations

import importlib.util
import sys
import traceback
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEVICE = sys.argv[1] if len(sys.argv) > 1 else {device!r}
KERNEL = ({module!r}, {file!r}, {qualname!r})  # module, file (relative paths are from this script), name
INPUTS = HERE / {inputs!r}
STRIDES = {strides!r}
SLACK = {slack!r}
GRAD = {grad!r}
SEED = {seed!r}  # seeds the nudged and 1-ulp-neighbour inputs kassay's comparison uses


def upcast(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float64 else x.float()


def load(module: str, file: str, qualname: str):
    """Import `qualname` from the kernel's module, putting the directory that holds its top-level package on sys.path."""
    try:
        importlib.import_module("kassay")  # only so the kernel file's own `from kassay import ...` works
    except ImportError:  # the kernel file may use kassay's decorators; a stub is enough to import it
        stub = types.ModuleType("kassay")
        stub.verify = lambda *a, **k: (lambda fn: fn)
        stub.T = lambda *shape, **k: (shape, k)
        stub.TensorSpec = stub.T
        stub.upcast = upcast
        sys.modules["kassay"] = stub
    path = (HERE / file).resolve()
    if module == "__main__":
        spec = importlib.util.spec_from_file_location("kernel_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(path.parent))
        spec.loader.exec_module(mod)
    else:
        depth = module.count(".") + (path.name == "__init__.py")
        sys.path.insert(0, str(path.parents[depth]))
        mod = importlib.import_module(module)
    obj = mod
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


# ---- comparison, copied from kassay/compare.py ----
{compare}

# ---- helpers, copied from kassay/check.py ----
{helpers}

# ---- reference ----
{reference}


def main() -> int:
    data = torch.load(INPUTS, weights_only=False)  # our own file: args, kwargs, upstream gradients
    args, kwargs = data["args"], data["kwargs"]
    assert [tuple(a.stride()) for a in args if isinstance(a, torch.Tensor)] == STRIDES, "input layout was not preserved"
    candidate = load(*KERNEL)
    args64 = [a.double() if _is_float(a) else a for a in args]
    dev = _to(args, DEVICE)
    before = _snapshot(dev)
    try:
        if GRAD:
            _, gold = _forward_backward(reference, args64, kwargs, data["grad_outputs64"])
            _, ref = _forward_backward(reference, _to(args, DEVICE), kwargs, _to(data["grad_outputs"], DEVICE))
            _, out = _forward_backward(candidate, dev, kwargs, _to(data["grad_outputs"], DEVICE))
        else:
            gold = reference(*args64, **kwargs)
            ref = reference(*_to(args, DEVICE), **kwargs)
            out = candidate(*dev, **kwargs)
    except Exception:
        traceback.print_exc()
        print("FAIL: crashed")
        return 1
    if not GRAD and _mutated(before, dev):
        print("FAIL: modified its input tensors in place")
        return 1
    if GRAD:
        g64, gt = data["grad_outputs64"], _to(data["grad_outputs"], DEVICE)
        nudged = lambda: _forward_backward(reference, _nudged(args, SEED), kwargs, g64)[1]  # noqa: E731
        neighbours = lambda: [  # noqa: E731
            (_forward_backward(reference, _to(nb, DEVICE), kwargs, gt)[1], _forward_backward(reference, [a.double() if _is_float(a) else a for a in nb], kwargs, g64)[1])
            for nb in _ulp_neighbours(args, SEED)
        ]
    else:
        nudged = lambda: reference(*_nudged(args, SEED), **kwargs)  # noqa: E731
        neighbours = lambda: [  # noqa: E731
            (reference(*_to(nb, DEVICE), **kwargs), reference(*[a.double() if _is_float(a) else a for a in nb], **kwargs))
            for nb in _ulp_neighbours(args, SEED)
        ]
    cmp = compare_outputs(out, ref, gold, SLACK, perturbed_gold=nudged, neighbours=neighbours)
    what = "gradient" if GRAD else "output"
    print(f"{{what}} on {{DEVICE}}: candidate error {{cmp.cand_error:.3g}}, reference error {{cmp.ref_error:.3g}}, allowed {{cmp.threshold:.3g}}")
    print("PASS" if cmp.ok else f"FAIL: {{cmp.reason}}")
    return 0 if cmp.ok else 1


if __name__ == "__main__":
    sys.exit(main())
'''


def _locate(fn, script_dir: Path) -> tuple[str, str, str]:
    """(module, file, qualname) for a module-level function, or ReproError."""
    qual = getattr(fn, "__qualname__", None)
    mod = sys.modules.get(getattr(fn, "__module__", None) or "")
    obj = mod
    for part in (qual or "<none>").split("."):
        obj = getattr(obj, part, None)
    file = getattr(mod, "__file__", None)
    if obj is not fn or file is None:
        raise ReproError(f"{qual or fn!r} is not a module-level function in a file, so a script cannot import it")
    # Relative, so a repro dir inside the project keeps working when the project moves; absolute if they share nothing.
    near = os.path.commonpath([file, script_dir]) != os.path.abspath(os.sep)
    return mod.__name__, os.path.relpath(file, script_dir) if near else os.path.abspath(file), qual


def _code_names(code: types.CodeType) -> set[str]:
    names = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            names |= _code_names(c)
    return names


def _inline_reference(ref) -> str | None:
    """The reference's own source, plus imports for the modules it uses; None if it can't stand alone."""
    try:
        src = textwrap.dedent(inspect.getsource(ref))
    except (OSError, TypeError):
        return None
    code = getattr(ref, "__code__", None)
    if code is None or code.co_freevars or not src.startswith("def "):
        return None  # lambda, closure, decorated or not a plain function
    imports = []
    for name in sorted(_code_names(code)):
        if name not in ref.__globals__ or name == ref.__name__:
            continue  # an attribute name, a builtin, or recursion
        value = ref.__globals__[name]
        if value is upcast:
            continue  # the script defines upcast
        if not isinstance(value, types.ModuleType) or value.__name__.split(".")[0] == "kassay":
            return None  # uses a helper from its module: import the reference instead
        imports.append(f"import {value.__name__}" if value.__name__ == name else f"import {value.__name__} as {name}")
    alias = [] if ref.__name__ == "reference" else ["", "", f"reference = {ref.__name__}"]
    body = "\n".join(imports + ["", "", src.rstrip()] + alias).lstrip()
    try:
        exec(compile(body, "<reference>", "exec"), {"upcast": upcast, "__builtins__": builtins})
    except Exception:
        return None  # e.g. a default argument that refers to a module global
    return body


def write_repro(directory, name: str, candidate, reference, case: Case, kwargs: dict, device: str, slack: float, result, seed: int) -> Path:
    """Write NAME.py and NAME.pt for one failing case into `directory` and return the script path."""
    directory = Path(directory).resolve()
    stem = re.sub(r"[^\w.-]+", "_", f"{name}__{result.kind}_{str(case.dtype).replace('torch.', '')}")
    script, inputs = directory / f"{stem}.py", directory / f"{stem}.pt"

    kernel = _locate(candidate, directory)
    ref_src = _inline_reference(reference)
    if ref_src is None:
        ref_src = f"reference = load{_locate(reference, directory)!r}"

    grad = result.kind.startswith("grad/")
    data = {"args": case.args, "kwargs": kwargs}
    if grad:
        ref_out = reference(*_to(case.args, device), **kwargs)
        g64 = grad_outputs(ref_out, seed)
        data["grad_outputs64"] = g64
        data["grad_outputs"] = [g.to(o.dtype) if g is not None else None for g, o in zip(g64, _flat(ref_out))]

    compare_src = inspect.getsource(_compare).split("from __future__ import annotations\n", 1)[1].strip()
    text = TEMPLATE.format(
        name=name,
        label=case.describe(),
        reason=result.reason.replace('"""', "'''"),
        script=script.name,
        device=device,
        module=kernel[0],
        file=kernel[1],
        qualname=kernel[2],
        inputs=inputs.name,
        strides=[tuple(a.stride()) for a in case.args if isinstance(a, torch.Tensor)],
        slack=slack,
        grad=grad,
        seed=seed,
        compare=compare_src,
        helpers="\n\n\n".join(inspect.getsource(f).strip() for f in _HELPERS),
        reference=ref_src,
    )
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(data, inputs)
    script.write_text(text)
    return script
