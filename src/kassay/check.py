"""The main entry point: check a candidate kernel against a reference implementation."""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .bench import time_pair
from .compare import DEFAULT_SLACK, compare_outputs
from .fuzz import Case, generate_cases, shrink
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
    dims: dict[str, int] = field(default_factory=dict)
    shrunk: str = ""  # smallest case found that fails the same way ("" if none smaller)
    shrunk_dims: dict[str, int] = field(default_factory=dict)
    repro: str = ""  # path of the standalone repro script, or why none was written
    not_judged: list[int] = field(default_factory=list)  # outputs the reference has no correct digits for
    widened: list[int] = field(default_factory=list)  # outputs judged against the reference on 1-ulp neighbours
    case_index: int = -1  # position of the case in the generated (or prepared) case list


@dataclass
class BenchResult:
    """Median times (ms), with the 10th and 90th percentiles. *_event_ms: CUDA-event medians (CUDA only)."""

    dtype: str
    shape: str
    candidate_ms: float
    reference_ms: float
    candidate_p10: float | None = None
    candidate_p90: float | None = None
    reference_p10: float | None = None
    reference_p90: float | None = None
    candidate_event_ms: float | None = None
    reference_event_ms: float | None = None
    dims: dict = field(default_factory=dict)
    reps: int = 0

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
    bench_errors: list[str] = field(default_factory=list)  # shapes that couldn't be timed, and why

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
        if not n:  # says nothing about the kernel; passed is still False, so that a gate doesn't let it through unchecked
            lines = [f"NOT JUDGED  {self.name}  (the reference ran on none of the {self.skipped} cases on {self.device})"]
        by_kind: dict[str, list[CaseResult]] = {}
        for r in self.failures:
            by_kind.setdefault(r.kind, []).append(r)
        for kind, rs in sorted(by_kind.items()):
            lines.append(f"  x {kind}: {len(rs)} failing")
            for r in rs[: max(1, max_failures // max(1, len(by_kind)))]:
                lines.append(f"      {r.case}: {r.reason}")
                if r.shrunk:
                    lines.append(f"        shrunk to: {r.shrunk}")
                if r.repro:
                    lines.append(f"        repro: {r.repro}")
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


def _ulp_neighbours(args, seed: int, n: int = 8):
    """n copies of args, one at a time, with every float element moved by -1, 0 or +1 ulp in its own dtype."""
    gen = torch.Generator().manual_seed(seed + 2)
    for _ in range(n):
        yield [_one_ulp_off(a, gen) if _is_float(a) else a for a in args]


def _one_ulp_off(a: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    # A function of its own, so that the steps (4 times the size of a) are freed before the caller runs anything.
    step = torch.randint(-1, 2, a.shape, generator=gen)
    up = torch.nextafter(a, torch.full_like(a, float("inf")))
    down = torch.nextafter(a, torch.full_like(a, -float("inf")))
    return torch.where(step > 0, up, torch.where(step < 0, down, a))


def _to_cpu(x):
    """A (possibly nested) output moved to the CPU."""
    if isinstance(x, (tuple, list)):
        return type(x)(_to_cpu(a) for a in x)
    return x.cpu() if isinstance(x, torch.Tensor) else x


def _devices(x) -> list:
    """The device of each output, None for one that isn't a tensor."""
    return [t.device if isinstance(t, torch.Tensor) else None for t in _flat(x)]


def _clone_out(x):
    """A detached copy of a (possibly nested) output: later calls can't change it through a shared buffer."""
    if isinstance(x, (tuple, list)):
        return type(x)(_clone_out(a) for a in x)
    return x.detach().clone() if isinstance(x, torch.Tensor) else x


@dataclass
class Prepared:
    """Cases with the reference's outputs computed up front (judge() does this before importing the candidate).

    forward[i]: (golden, reference output) for case i, or None if the reference can't run it. Both are
    kept on the CPU, where they are compared: 8 outputs of half a gigabyte left a T4 too little memory
    for the reference itself (Sakana level 2 task 3). devices[i]: where the reference returned its own.
    grad[i]: (upstream grads in float64, upstream grads typed, golden grads, reference grads), or None.
    """

    cases: list[Case]
    forward: list
    grad: list | None = None
    devices: list | None = None


def prepare(
    reference: Callable,
    inputs: Sequence[TensorSpec],
    kwargs: dict | None = None,
    dtypes: Sequence[torch.dtype] = (torch.float32, torch.float16, torch.bfloat16),
    dims: dict[str, Sequence[int]] | None = None,
    *,
    device: str | None = None,
    budget: int = 64,
    seed: int = 0,
    grad: bool = False,
    extra_cases: Sequence[Case] = (),
    sample: Callable[[int], list] | None = None,
) -> Prepared:
    """Generate the cases check() would, plus extra_cases, and run the reference on all of them now."""
    kwargs = kwargs or {}
    device = device or default_device()
    problem = Problem(reference, inputs, kwargs, dtypes, dims or {}, sample=sample)
    cases = generate_cases(problem, budget=budget, seed=seed) + list(extra_cases)
    forward, devices, grads = [], [], [] if grad else None
    for case in cases:
        try:
            gold = _clone_out(_golden(reference, case, kwargs))
            ref_out = _clone_out(reference(*_to(case.args, device), **kwargs))
            devices.append(_devices(ref_out))
            forward.append((gold, _to_cpu(ref_out)))
            del gold, ref_out
        except Exception:
            del devices[len(forward) :]
            devices.append(None)
            forward.append(None)
        if grad:
            try:
                grads.append(None if case.kind == "special_values" else _grad_reference(reference, case, kwargs, device, seed))
            except Exception:
                grads.append(None)
    return Prepared(cases, forward, grads, devices)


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


class OutOfProcess:
    """A candidate that runs in another process (kassay.remote.RemoteKernel). What needs the function itself,
    not just its outputs, is asked of it instead: see the methods of RemoteKernel."""

    mutated_inputs = False  # whether the last call changed its inputs: the caller's own copies can't show it


def _forward_backward(fn, args, kwargs, grad_outputs):
    """Run fn and backprop grad_outputs; returns (output, gradients of every float input)."""
    if isinstance(fn, OutOfProcess):
        return fn.forward_backward(args, kwargs, grad_outputs)
    leaves = [a.detach().requires_grad_(True) if _is_float(a) else a for a in args]
    out = fn(*leaves, **kwargs)
    pairs = [(o, g) for o, g in zip(_flat(out), grad_outputs) if _is_float(o) and o.requires_grad]
    ins = [l for l in leaves if _is_float(l)]
    if not pairs:
        raise RuntimeError("output does not require grad (does the kernel define a backward?)")
    grads = torch.autograd.grad([o for o, _ in pairs], ins, [g for _, g in pairs], allow_unused=True)
    return out, [torch.zeros_like(i) if g is None else g for g, i in zip(grads, ins)]


NEARBY_FAILURES = 2  # failing draws of a problem's own inputs that get the rerun on nearby inputs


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
    shrink_failures: bool = True,
    repro_dir: str | Path | None = None,
    prepared: Prepared | None = None,
    sample: Callable[[int], list] | None = None,
) -> Report:
    """Fuzz `candidate` against `reference` and return a Report.

    The reference is run three ways per case: in float64 on CPU (the "golden" answer), and in the
    case dtype on `device` (to measure how accurate a trusted implementation is in that dtype).
    With grad=True, gradients of every floating-point input are checked the same way, using a
    random upstream gradient (cases with injected NaN/inf are skipped for gradients).

    For the first failure of each kind, the case is shrunk to the smallest sizes that still fail
    the same way (shrink_failures), and with repro_dir it is written there as a standalone script
    that needs only torch and the kernel's own package (see repro.py).

    prepared: cases and reference outputs from prepare() (same arguments), so the reference isn't
    run again for them while the candidate is loaded. Shrinking and the error model's reruns on
    nudged inputs still call the reference.

    sample: the problem's own input distribution (spec.Problem.sample).
    """
    kwargs = kwargs or {}
    device = device or default_device()
    problem = Problem(reference, inputs, kwargs, dtypes, dims or {}, name or getattr(candidate, "__name__", "kernel"), sample)
    report = Report(problem.name, device)
    cases = prepared.cases if prepared is not None else generate_cases(problem, budget=budget, seed=seed)

    failing: list[tuple[CaseResult, Case]] = []
    lost = 0  # cases that failed after the rerun on nearby inputs too
    for i, case in enumerate(cases):
        if prepared is not None and prepared.forward[i] is None:
            report.skipped += 1  # reference can't handle this case
            continue
        # With sample, every case is another draw of the same inputs. The reruns (16 of the reference
        # for each failing case, half of them in float64 on the CPU) can't change the verdict any more.
        nearby = sample is None or lost < NEARBY_FAILURES
        pre = prepared.forward[i] if prepared else None
        devs = prepared.devices[i] if prepared and prepared.devices else None
        res = _run_case(candidate, reference, case, kwargs, device, slack, seed, pre=pre, ref_devices=devs, nearby=nearby)
        if res is None:  # reference can't handle this case (e.g. dtype unsupported on device)
            report.skipped += 1
            continue
        res.case_index = i
        report.results.append(res)
        if not res.passed:
            lost += 1
            failing.append((res, case))
        elif grad and case.kind != "special_values":
            if prepared is not None and prepared.grad is not None:
                pre = prepared.grad[i]
                g = None if pre is None else _run_grad_case(candidate, reference, case, kwargs, device, slack, seed, pre=pre)
            else:
                g = _run_grad_case(candidate, reference, case, kwargs, device, slack, seed)
            if g is not None:
                g.case_index = i
                report.results.append(g)
                if not g.passed:
                    failing.append((g, case))

    # One representative failure per kind: shrink it, and write it out as a standalone script.
    seen: set[str] = set()
    for res, case in failing:
        if res.kind in seen or not (shrink_failures or repro_dir):
            continue
        seen.add(res.kind)
        run = _run_grad_case if res.kind.startswith("grad/") else _run_case
        cls = _failure_class(res.reason)

        hits = [res]  # failing results seen while shrinking; the last one belongs to the smallest case

        def still_fails(c, run=run, cls=cls, hits=hits):
            r = run(candidate, reference, c, kwargs, device, slack, seed)
            if r is not None and not r.passed and _failure_class(r.reason) == cls:
                hits.append(r)
                return True
            return False

        small = shrink(problem, case, still_fails, seed) if shrink_failures else case
        if small is not case:
            res.shrunk, res.shrunk_dims = f"{small.describe()}: {hits[-1].reason}", dict(small.dims)
        if repro_dir:
            from .repro import ReproError, write_repro  # here, not at the top: repro.py imports from this module

            try:
                res.repro = str(write_repro(repro_dir, problem.name, candidate, reference, small, kwargs, device, slack, hits[-1], seed))
            except ReproError as e:
                res.repro = f"not written: {e}"

    if determinism_runs > 1:
        random_cases = [i for i, c in enumerate(cases) if c.kind == "random"]
        if random_cases:
            i = max(random_cases, key=lambda i: sum(a.numel() for a in cases[i].args if isinstance(a, torch.Tensor)))
            pre = prepared.forward[i] if prepared is not None else None
            devs = prepared.devices[i] if prepared is not None and prepared.devices else None
            try:
                report.determinism = _determinism(candidate, reference, cases[i], pre, kwargs, device, slack, seed, determinism_runs, devs)
            except Exception as e:
                report.determinism = f"FAIL: crashed: {e}"[:200]

    if bench:
        report.bench = bench_cases(
            candidate, reference, cases, dtypes, kwargs, device, seed=seed, sample=sample, errors=report.bench_errors
        )

    return report


BENCH_WARMUP, BENCH_REPS = 10, 50
# Short calls get more reps: enough for about BENCH_MIN_TIME_S of timed calls per function, at most
# BENCH_MAX_REPS. With 50 reps of 0.15 ms, single runs of a reference timed against itself spread
# over 0.91-1.12 on CPU.
BENCH_MIN_TIME_S, BENCH_MAX_REPS = 0.1, 1000
BENCH_PILOT_CALLS = 3


def bench_reps(call_ms: float) -> int:
    """Timed reps for calls of about call_ms milliseconds."""
    if call_ms <= 0:
        return BENCH_MAX_REPS
    return max(BENCH_REPS, min(BENCH_MAX_REPS, round(BENCH_MIN_TIME_S * 1e3 / call_ms)))


def _pilot_ms(fns, args, kwargs, device) -> float:
    """The slower of the functions' median times over a few calls, to size the timing loop."""
    from .bench import _sync

    worst = 0.0
    for fn in fns:
        ts = []
        for _ in range(BENCH_PILOT_CALLS):
            _sync(device)
            t0 = time.perf_counter()
            fn(*args, **kwargs)
            _sync(device)
            ts.append((time.perf_counter() - t0) * 1e3)
        worst = max(worst, sorted(ts)[len(ts) // 2])
    return worst


AUDITED_CALLS = 8  # timed candidate calls whose outputs are checked, drawn at random from the timed reps


def bench_cases(
    candidate,
    reference,
    cases,
    dtypes,
    kwargs,
    device,
    seed: int = 0,
    audit=None,
    sample=None,
    timed: Sequence[Case] | None = None,
    errors: list[str] | None = None,
) -> list[BenchResult]:
    """Time candidate and reference on each case in `timed` (the problem's bench shapes), or else on
    the largest random case of each dtype (bench.time_samples).

    Every call gets new values: before each call, outside the timed region, the case's values rotated
    by a random offset per input are written into the same input tensors (a benchmark loop reusing
    its buffers; the in-place write bumps their version counters). Candidate and reference see the
    same sequence. With sample (spec.Problem.sample), the new values are drawn from it instead, so
    they keep whatever the problem's inputs promise (a rotated symmetric matrix isn't symmetric).

    With audit: the outputs of AUDITED_CALLS of the candidate's timed calls, chosen at random, are
    copied outside the timed region (the reference's outputs at the same calls too, so both loops do
    the same extra work), and after timing audit(case, out) gets each one with that call's input
    values (CPU). Checking inside the loop slowed the candidate's next calls (self-speedup median
    0.95 instead of 1.00 on CPU). The reference's copies are dropped as the next one is made: only
    the candidate's are checked, and an output can be most of a gigabyte.

    A shape whose calls raise (out of memory, say) has no timing; errors gets a line saying why.
    """
    out = []

    def failed(case, shape, e):
        if errors is not None:
            first = (str(e).strip().splitlines() or [""])[0]
            errors.append(f"{str(case.dtype).replace('torch.', '')} {shape}: {type(e).__name__}: {first}"[:300])

    if timed is None:
        chosen = []
        for k, dtype in enumerate(dtypes):
            cs = [c for c in cases if c.dtype == dtype and c.kind == "random"]
            if cs:
                chosen.append((k, max(cs, key=lambda c: sum(a.numel() for a in c.args if isinstance(a, torch.Tensor)))))
    else:
        chosen = list(enumerate(timed))
    for k, case in chosen:
        dtype = case.dtype
        args = [a.contiguous() if isinstance(a, torch.Tensor) else a for a in _to(case.args, device)]
        shape = ", ".join(str(tuple(a.shape)) for a in args if isinstance(a, torch.Tensor))
        pool = [a.clone() if isinstance(a, torch.Tensor) and a.dim() > 0 and a.numel() > 1 else None for a in args]
        rng = random.Random(f"kassay.bench/{seed}/{k}")
        try:
            reps = bench_reps(_pilot_ms((candidate, reference), args, kwargs, device))
        except Exception as e:
            failed(case, shape, e)
            continue
        calls = BENCH_WARMUP + reps
        shifts = [[rng.randrange(p.numel()) if p is not None else 0 for p in pool] for _ in range(calls)]
        audited = set(rng.sample(range(BENCH_WARMUP, calls), min(AUDITED_CALLS, reps))) if audit else set()

        def values(i, args=args, pool=pool, shifts=shifts):
            return [torch.roll(p, s) if p is not None else a for a, p, s in zip(args, pool, shifts[i])]

        if sample is not None:
            draws = [rng.randrange(1 << 62) for _ in range(calls)]
            pool = [a if isinstance(a, torch.Tensor) else None for a in args]

            def values(i, args=args, draws=draws, dtype=dtype):
                new = iter(sample(draws[i]))
                return [_cast_like(next(new), a, dtype) if isinstance(a, torch.Tensor) else a for a in args]

        def refill(i, args=args, pool=pool, values=values):
            with torch.no_grad():
                for a, p, v in zip(args, pool, values(i)):
                    if p is not None:
                        a.copy_(v)

        def keeper(kept, audited=audited, last_only=False):
            def keep(i, o):
                if i in audited:
                    if last_only:
                        kept.clear()
                    kept.append((i, _clone_out(o)))

            return keep

        kept: list = []
        try:
            c, r = time_pair(
                candidate,
                reference,
                args,
                kwargs,
                device,
                BENCH_WARMUP,
                reps,
                before=refill,
                after_a=keeper(kept),
                after_b=keeper([], last_only=True),
            )
        except Exception as e:
            failed(case, shape, e)
            continue
        out.append(
            BenchResult(
                str(dtype).replace("torch.", ""),
                shape,
                c.median,
                r.median,
                c.pct(10),
                c.pct(90),
                r.pct(10),
                r.pct(90),
                c.pct(50, "event"),
                r.pct(50, "event"),
                dict(case.dims),
                reps,
            )
        )
        for call, timed_out in kept:
            vals = [v.cpu() if isinstance(v, torch.Tensor) else v for v in values(call)]
            audit(Case("timed", case.dtype, dict(case.dims), vals), timed_out)
    return out


def _cast_like(v: torch.Tensor, like: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A sampled value in the case's dtype (floats) or the input's own (ints, bools), on CPU."""
    return v.to(dtype) if v.dtype.is_floating_point and like.dtype.is_floating_point else v.to(like.dtype)


def _failure_class(reason: str) -> str:
    """What went wrong, without the numbers: a shrunk case must fail the same way as the original."""
    if "crashed:" in reason:
        return ":".join(reason.split(":")[:2])  # e.g. "crashed: IndexError"
    return re.sub(r"\d[\d.e+-]*|\binf\b|\bnan\b", "#", reason)


def _compare(out, ref_out, gold, reference, case: Case, kwargs, device, slack, seed, ref_devices=None, nearby=True):
    """compare_outputs on one forward output of `case`, with the reference at hand for hard cases.

    nearby=False: don't rerun the reference on nearby inputs before failing the case."""
    return compare_outputs(
        out,
        ref_out,
        gold,
        slack,
        perturbed_gold=lambda: reference(*_nudged(case.args, seed), **kwargs),
        neighbours=(
            lambda: (
                (reference(*_to(nb, device), **kwargs), reference(*[a.double() if _is_float(a) else a for a in nb], **kwargs))
                for nb in _ulp_neighbours(case.args, seed)
            )
        )
        if nearby
        else None,
        ref_devices=ref_devices,
    )


def _determinism(candidate, reference, case: Case, pre, kwargs, device, slack, seed, runs: int, ref_devices=None) -> str:
    """Same inputs, repeated runs. Outputs that differ are a warning while every one of them is
    accurate (additions in no fixed order round differently each time), a failure if any is wrong."""
    args = _to(case.args, device)
    outs = []
    for _ in range(runs):
        out = _clone_out(candidate(*args, **kwargs))  # a copy: a kernel may return the same buffer every call
        if not any(_bitwise_equal(out, o) for o in outs):
            outs.append(out)
    if len(outs) == 1:
        return "ok"
    differ = f"outputs differ across {runs} identical runs ({case.describe()})"
    gold, ref_out = pre if pre is not None else (_golden(reference, case, kwargs), reference(*args, **kwargs))
    for out in outs:
        cmp = _compare(out, ref_out, gold, reference, case, kwargs, device, slack, seed, ref_devices)
        if not cmp.ok:
            return f"FAIL: {differ}, and not all are right: {cmp.reason}"
    return f"WARN: {differ}, each accurate"


def _run_case(
    candidate, reference, case: Case, kwargs, device, slack, seed=0, pre=None, ref_devices=None, nearby=True
) -> CaseResult | None:
    """Check the forward pass on one case. None means the reference itself can't run it.

    pre: (golden, reference output) from prepare(), and ref_devices its devices; computed here if not given.
    nearby: see _compare."""
    label = case.describe()
    held = None
    if pre is not None:
        gold, ref_out = pre
    else:
        try:
            gold = _golden(reference, case, kwargs)
            ref_out = reference(*_to(case.args, device), **kwargs)
            # A copy on the CPU, made before the candidate runs. On a GPU the candidate's output is
            # allocated next to it, so a kernel that writes past its own output can change it (Sakana
            # L2:6062 does): the reference then looks inaccurate, and the allowed error grows with that.
            ref_devices = _devices(ref_out)
            # Held until the candidate has run: freed now, its memory would be the block torch.empty()
            # gives the candidate, and one that writes nothing would return the right answer.
            held = ref_out
            ref_out = _to_cpu(_clone_out(ref_out) if torch.device(device).type == "cpu" else ref_out)
        except Exception:
            return None

    def result(passed, reason, error=0.0, ref_error=0.0):
        return CaseResult(label, case.kind, str(case.dtype), passed, reason, error, ref_error, dict(case.dims))

    args = _to(case.args, device)
    before = _snapshot(args)
    try:
        out = candidate(*args, **kwargs)
    except Exception as e:
        return result(False, f"crashed: {type(e).__name__}: {e}"[:300])
    del held
    if _mutated(before, args) or (isinstance(candidate, OutOfProcess) and candidate.mutated_inputs):
        return result(False, "modified its input tensors in place")
    cmp = _compare(out, ref_out, gold, reference, case, kwargs, device, slack, seed, ref_devices, nearby)
    r = result(cmp.ok, cmp.reason, cmp.cand_error, cmp.ref_error)
    r.not_judged, r.widened = cmp.not_judged, cmp.widened
    return r


def grad_outputs(ref_out, seed: int) -> list:
    """The random upstream gradient used for a case, in float64 on CPU (None for non-float outputs)."""
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(o.shape, generator=gen, dtype=torch.float64) if _is_float(o) else None for o in _flat(ref_out)]


def _grad_reference(reference, case: Case, kwargs, device, seed):
    """(upstream grads in float64, upstream grads in the output dtypes, golden grads, reference grads) for one case."""
    ref_out = reference(*_to(case.args, device), **kwargs)
    gouts_cpu = grad_outputs(ref_out, seed)
    args64 = [a.double() if _is_float(a) else a for a in case.args]
    _, gold = _forward_backward(reference, args64, kwargs, gouts_cpu)
    typed = [g.to(device=device, dtype=o.dtype) if g is not None else None for g, o in zip(gouts_cpu, _flat(ref_out))]
    _, ref = _forward_backward(reference, _to(case.args, device), kwargs, typed)
    return gouts_cpu, typed, _clone_out(gold), _clone_out(ref)


def _run_grad_case(candidate, reference, case: Case, kwargs, device, slack, seed, pre=None) -> CaseResult | None:
    """Check the gradients of every float input on one case. None means the reference is not differentiable here.

    pre: the result of _grad_reference() from prepare(); computed here if not given."""
    label, kind = case.describe(), f"grad/{case.kind}"
    if pre is None:
        try:
            pre = _grad_reference(reference, case, kwargs, device, seed)
        except Exception:
            return None
    gouts_cpu, typed, gold, ref = pre
    try:
        # Fresh copies of the upstream gradient: some kernels reuse its memory for dX.
        _, cand = _forward_backward(candidate, _to(case.args, device), kwargs, [g.clone() if g is not None else None for g in typed])
    except Exception as e:
        return CaseResult(label, kind, str(case.dtype), False, f"backward crashed: {type(e).__name__}: {e}"[:300], dims=dict(case.dims))
    cmp = compare_outputs(
        cand,
        ref,
        gold,
        slack,
        perturbed_gold=lambda: _forward_backward(reference, _nudged(case.args, seed), kwargs, gouts_cpu)[1],
        neighbours=lambda: (
            (
                _forward_backward(reference, _to(nb, device), kwargs, typed)[1],
                _forward_backward(reference, [a.double() if _is_float(a) else a for a in nb], kwargs, gouts_cpu)[1],
            )
            for nb in _ulp_neighbours(case.args, seed)
        ),
    )
    reason = ("grad " + cmp.reason) if cmp.reason else ""
    return CaseResult(
        label,
        kind,
        str(case.dtype),
        cmp.ok,
        reason,
        cmp.cand_error,
        cmp.ref_error,
        dict(case.dims),
        not_judged=cmp.not_judged,
        widened=cmp.widened,
    )


def assert_correct(candidate: Callable, reference: Callable, inputs: Sequence[TensorSpec], **kw) -> Report:
    """pytest-friendly: raise AssertionError with the full report if the candidate fails."""
    report = check(candidate, reference, inputs, **kw)
    if not report.passed:
        raise AssertionError("\n" + report.summary())
    return report
