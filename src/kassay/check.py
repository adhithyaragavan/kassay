"""The main entry point: check a candidate kernel against a reference implementation."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

import torch

from .bench import time_fn
from .compare import DEFAULT_SLACK, compare_outputs
from .fuzz import Case, generate_cases
from .spec import Problem, TensorSpec


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class CaseResult:
    case: str
    kind: str
    dtype: str
    passed: bool
    reason: str = ""
    error: float = 0.0
    ref_error: float = 0.0
    not_judged: list[int] = field(default_factory=list)  # outputs the reference has no correct digits for
    widened: list[int] = field(default_factory=list)  # outputs judged against the reference on 1-ulp neighbours


@dataclass
class BenchResult:
    dtype: str
    shape: str
    candidate_ms: float
    reference_ms: float

    @property
    def speedup(self) -> float:
        return self.reference_ms / self.candidate_ms if self.candidate_ms > 0 else float("inf")


@dataclass
class Report:
    name: str
    device: str
    results: list[CaseResult] = field(default_factory=list)
    skipped: int = 0
    determinism: str = "not checked"
    bench: list[BenchResult] = field(default_factory=list)

    @property
    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not r.passed]

    @property
    def passed(self) -> bool:
        return bool(self.results) and not self.failures and not self.determinism.startswith("FAIL")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        for b, bd in zip(self.bench, d["bench"]):
            bd["speedup"] = b.speedup
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def summary(self, max_failures: int = 10) -> str:
        n, nf = len(self.results), len(self.failures)
        lines = [f"{'PASS' if self.passed else 'FAIL'}  {self.name}  ({n - nf}/{n} cases passed on {self.device}, {self.skipped} skipped)"]
        by_kind: dict[str, list[CaseResult]] = {}
        for r in self.failures:
            by_kind.setdefault(r.kind, []).append(r)
        for kind, rs in sorted(by_kind.items()):
            lines.append(f"  x {kind}: {len(rs)} failing")
            for r in rs[: max(1, max_failures // max(1, len(by_kind)))]:
                lines.append(f"      {r.case}: {r.reason}")
        nj = [r for r in self.results if r.not_judged]
        if nj:
            lines.append(f"  not judged: {len(nj)} cases had outputs the reference itself gets wrong in that dtype (see docs/tolerance.md)")
        wd = [r for r in self.results if r.widened]
        if wd:
            lines.append(f"  badly conditioned: {len(wd)} cases judged against the reference on 1-ulp neighbours (see docs/tolerance.md)")
        lines.append(f"  determinism: {self.determinism}")
        for b in self.bench:
            lines.append(f"  bench {b.dtype} {b.shape}: {b.candidate_ms:.3f} ms vs reference {b.reference_ms:.3f} ms ({b.speedup:.2f}x)")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _move(a: torch.Tensor, device: str) -> torch.Tensor:
    # Tensor.to() makes cross-device copies contiguous, which would silently erase the layout under test.
    if a.is_contiguous() or a.device.type == torch.device(device).type:
        return a.to(device)
    out = torch.empty_strided(a.shape, a.stride(), dtype=a.dtype, device=device)
    out.copy_(a)
    return out


def _to(args, device):
    return [_move(a, device) if isinstance(a, torch.Tensor) else a for a in args]


def _snapshot(args):
    return [a.clone() if isinstance(a, torch.Tensor) else None for a in args]


def _bytes(t: torch.Tensor) -> torch.Tensor:
    # A fresh dense copy: .contiguous() is not enough, because PyTorch calls a tensor with a
    # size-1 dim "contiguous" even when that dim's stride is not 1, and the byte view needs stride 1.
    return torch.empty(t.shape, dtype=t.dtype, device=t.device).copy_(t).reshape(-1).view(torch.uint8)


def _mutated(before, after) -> bool:
    for b, a in zip(before, after):
        if b is not None and not torch.equal(_bytes(b), _bytes(a)):
            return True
    return False


def _golden(reference, case: Case, kwargs):
    args64 = [a.double() if isinstance(a, torch.Tensor) and a.dtype.is_floating_point else a for a in case.args]
    return reference(*args64, **kwargs)


def _nudged(args, seed: int):
    """float64 copies of args with every float element scaled by (1 + ~1e-10 noise)."""
    gen = torch.Generator().manual_seed(seed + 1)
    return [a.double() * (1 + 1e-10 * torch.randn(a.shape, generator=gen, dtype=torch.float64)) if _is_float(a) else a for a in args]


N_NEIGHBOURS = 8


def _ulp_neighbours(args, seed: int, n: int = N_NEIGHBOURS):
    """n copies of args with every float element moved by -1, 0 or +1 ulp in its own dtype."""
    gen = torch.Generator().manual_seed(seed + 2)
    out = []
    for _ in range(n):
        nb = []
        for a in args:
            if not _is_float(a):
                nb.append(a)
                continue
            step = torch.randint(-1, 2, a.shape, generator=gen)
            up = torch.nextafter(a, torch.full_like(a, float("inf")))
            down = torch.nextafter(a, torch.full_like(a, -float("inf")))
            nb.append(torch.where(step > 0, up, torch.where(step < 0, down, a)))
        out.append(nb)
    return out


def _bitwise_equal(x, y) -> bool:
    if isinstance(x, (tuple, list)):
        return all(_bitwise_equal(a, b) for a, b in zip(x, y))
    if isinstance(x, torch.Tensor):
        return x.shape == y.shape and torch.equal(_bytes(x), _bytes(y))
    return x == y


def _is_float(a) -> bool:
    return isinstance(a, torch.Tensor) and a.dtype.is_floating_point


def _flat(x) -> list:
    if isinstance(x, (tuple, list)):
        return [t for item in x for t in _flat(item)]
    return [x]


def _forward_backward(fn, args, kwargs, grad_outputs):
    """Run fn and backprop grad_outputs; returns (output, gradients of every float input)."""
    leaves = [a.detach().requires_grad_(True) if _is_float(a) else a for a in args]
    out = fn(*leaves, **kwargs)
    pairs = [(o, g) for o, g in zip(_flat(out), grad_outputs) if _is_float(o) and o.requires_grad]
    ins = [l for l in leaves if _is_float(l)]
    if not pairs:
        raise RuntimeError("output does not require grad (does the kernel define a backward?)")
    grads = torch.autograd.grad([o for o, _ in pairs], ins, [g for _, g in pairs], allow_unused=True)
    return out, [torch.zeros_like(i) if g is None else g for g, i in zip(grads, ins)]


def check(
    candidate: Callable,
    reference: Callable,
    inputs: Sequence[TensorSpec],
    kwargs: dict | None = None,
    dtypes: Sequence[torch.dtype] = (torch.float32, torch.float16, torch.bfloat16),
    dims: dict[str, Sequence[int]] | None = None,
    *,
    device: str | None = None,
    budget: int = 64,
    seed: int = 0,
    slack: float = DEFAULT_SLACK,
    determinism_runs: int = 3,
    bench: bool = False,
    grad: bool = False,
    name: str | None = None,
) -> Report:
    """Fuzz `candidate` against `reference` and return a Report.

    The reference is run three ways per case: in float64 on CPU (the "golden" answer), and in the
    case dtype on `device` (to measure how accurate a trusted implementation is in that dtype).
    With grad=True, gradients of every floating-point input are checked the same way, using a
    random upstream gradient (cases with injected NaN/inf are skipped for gradients).
    """
    kwargs = kwargs or {}
    device = device or default_device()
    problem = Problem(reference, inputs, kwargs, dtypes, dims or {}, name or getattr(candidate, "__name__", "kernel"))
    report = Report(problem.name, device)
    cases = generate_cases(problem, budget=budget, seed=seed)

    for case in cases:
        label = case.describe()
        try:
            gold = _golden(reference, case, kwargs)
            ref_args = _to(case.args, device)
            ref_out = reference(*ref_args, **kwargs)
        except Exception:  # reference can't handle this case (e.g. dtype unsupported on device)
            report.skipped += 1
            continue

        args = _to(case.args, device)
        before = _snapshot(args)
        try:
            out = candidate(*args, **kwargs)
        except Exception as e:
            report.results.append(CaseResult(label, case.kind, str(case.dtype), False, f"crashed: {type(e).__name__}: {e}"[:300]))
            continue
        if _mutated(before, args):
            report.results.append(CaseResult(label, case.kind, str(case.dtype), False, "modified its input tensors in place"))
            continue

        def neighbours(c=case):
            return [
                (reference(*_to(nb, device), **kwargs), reference(*[a.double() if _is_float(a) else a for a in nb], **kwargs))
                for nb in _ulp_neighbours(c.args, seed)
            ]

        cmp = compare_outputs(
            out,
            ref_out,
            gold,
            slack,
            perturbed_gold=lambda c=case: reference(*_nudged(c.args, seed), **kwargs),
            neighbours=neighbours,
        )
        report.results.append(
            CaseResult(label, case.kind, str(case.dtype), cmp.ok, cmp.reason, cmp.cand_error, cmp.ref_error, cmp.not_judged, cmp.widened)
        )

        if grad and case.kind != "special_values" and cmp.ok:
            _check_grad(candidate, reference, case, kwargs, ref_out, device, slack, seed, label, report)

    # Determinism: same inputs, repeated runs, bitwise identical outputs.
    if determinism_runs > 1:
        random_cases = [c for c in cases if c.kind == "random"]
        if random_cases:
            case = max(random_cases, key=lambda c: sum(a.numel() for a in c.args if isinstance(a, torch.Tensor)))
            args = _to(case.args, device)
            try:
                first = candidate(*args, **kwargs)
                same = all(_bitwise_equal(first, candidate(*args, **kwargs)) for _ in range(determinism_runs - 1))
                report.determinism = "ok" if same else f"FAIL: outputs differ across {determinism_runs} identical runs ({case.describe()})"
            except Exception as e:
                report.determinism = f"FAIL: crashed: {e}"[:200]

    if bench:
        for dtype in dtypes:
            cs = [c for c in cases if c.dtype == dtype and c.kind == "random"]
            if not cs:
                continue
            case = max(cs, key=lambda c: sum(a.numel() for a in c.args if isinstance(a, torch.Tensor)))
            args = [a.contiguous() if isinstance(a, torch.Tensor) else a for a in _to(case.args, device)]
            try:
                c_ms = time_fn(candidate, args, kwargs, device)
                r_ms = time_fn(reference, args, kwargs, device)
            except Exception:
                continue
            shape = ", ".join(str(tuple(a.shape)) for a in args if isinstance(a, torch.Tensor))
            report.bench.append(BenchResult(str(dtype).replace("torch.", ""), shape, c_ms, r_ms))

    return report


def _check_grad(candidate, reference, case, kwargs, ref_out, device, slack, seed, label, report):
    kind = f"grad/{case.kind}"
    gen = torch.Generator().manual_seed(seed)
    gouts_cpu = [torch.randn(o.shape, generator=gen, dtype=torch.float64) if _is_float(o) else None for o in _flat(ref_out)]
    try:
        args64 = [a.double() if _is_float(a) else a for a in case.args]
        _, gold = _forward_backward(reference, args64, kwargs, gouts_cpu)
        typed = [g.to(device=device, dtype=o.dtype) if g is not None else None for g, o in zip(gouts_cpu, _flat(ref_out))]
        _, ref = _forward_backward(reference, _to(case.args, device), kwargs, typed)
    except Exception:
        return  # reference not differentiable for this case
    try:
        # Fresh copies of the upstream gradient: some kernels reuse its memory for dX.
        _, cand = _forward_backward(candidate, _to(case.args, device), kwargs, [g.clone() if g is not None else None for g in typed])
    except Exception as e:
        report.results.append(CaseResult(label, kind, str(case.dtype), False, f"backward crashed: {type(e).__name__}: {e}"[:300]))
        return
    cmp = compare_outputs(
        cand,
        ref,
        gold,
        slack,
        perturbed_gold=lambda: _forward_backward(reference, _nudged(case.args, seed), kwargs, gouts_cpu)[1],
        neighbours=lambda: [
            (
                _forward_backward(reference, _to(nb, device), kwargs, typed)[1],
                _forward_backward(reference, [a.double() if _is_float(a) else a for a in nb], kwargs, gouts_cpu)[1],
            )
            for nb in _ulp_neighbours(case.args, seed)
        ],
    )
    report.results.append(
        CaseResult(
            label,
            kind,
            str(case.dtype),
            cmp.ok,
            ("grad " + cmp.reason) if cmp.reason else "",
            cmp.cand_error,
            cmp.ref_error,
            cmp.not_judged,
            cmp.widened,
        )
    )


def assert_correct(candidate: Callable, reference: Callable, inputs: Sequence[TensorSpec], **kw) -> Report:
    """pytest-friendly: raise AssertionError with the full report if the candidate fails."""
    report = check(candidate, reference, inputs, **kw)
    if not report.passed:
        raise AssertionError("\n" + report.summary())
    return report
