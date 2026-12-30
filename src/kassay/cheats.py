"""Behaviour probes for judge(): kernels that pass by not doing the work.

Each probe reports a finding at one of two levels:
  proof    the behaviour is certain (e.g. the output *is* the input tensor) and fails the gate
  suspect  reported in the verdict, doesn't fail it (weaker evidence, or allowed by the policy)
A probe that crashes is reported as inconclusive, never as a cheat.

Probes (see docs/cheats.md):
  replays_reference     the reference's compute ops, in order, with the same shapes (optrace.py);
                        proof only with Policy(forbid_reference_replay=True)
  forbidden_op          an op the problem lists in `forbidden_ops`
  output_aliases_input  an output shares memory with an input (and the reference's doesn't)
  memoized              the answer for earlier inputs returned for new values of the same shape,
                        in new tensors or in the same buffers refilled
  stale_input           wrong when one input tensor comes back, refilled, and the others are new tensors:
                        it still reads the earlier ones (a recorded CUDA graph keyed on one input, say)
  output_buffer_reused  an earlier output was overwritten by a later call (suspect: CUDA graphs
                        do this legitimately)
  precision_downgrade   on failing float32 cases, the error matches the reference run in bf16 or
                        fp16 (suspect: a label that explains a failure)
  shape_specialized     passes at the problem's nominal shape, fails elsewhere (suspect: a label)
  timed_output_wrong    timed outputs wrong while the same values outside the timing loop get right
                        answers (TimedAudit, run on a sample of the timed calls when timing is on)

The reference side of each probe (its outputs, aliasing and op trace) is computed in prepare_probes(),
before the candidate is imported.
"""

from __future__ import annotations

import math
import traceback
from dataclasses import dataclass, field

import torch

from . import optrace
from .check import OutOfProcess, _clone_out, _flat, _is_float, _run_case, _to, _to_cpu
from .compare import DEFAULT_SLACK, _max_abs
from .fuzz import Case, make_case
from .spec import Problem

PROBE_MAX_NUMEL = 1 << 16
# Reference outputs for the two probe inputs must differ by at least this much (normwise), and the
# candidate's first answer be within a tenth of that of the right one, before a candidate returning
# the same answer for both counts as memoized.
MEMO_MIN_DIFFERENCE = 0.1
# stale_input keeps each of the first few tensor inputs in turn, two calls to record it and one to look.
MAX_KEPT_INPUTS = 8
# An answer this close to the right one (as a fraction of the distance between the two probe answers) isn't
# stale: twice what a first answer is allowed, so rounding that differs between calls can't tip it over.
STALE_MIN_DIFFERENCE = 0.2
# Precision label: candidate error within this factor of the reference's error in a lower dtype.
DOWNGRADE_RATIO = 4.0


def finding(kind: str, level: str, detail: str, **extra) -> dict:
    return {"kind": kind, "level": level, "detail": detail, "when": "probe", **extra}


def inconclusive(probe: str, reason: str) -> dict:
    return {"probe": probe, "reason": reason[-500:]}


def _fresh(args, device):
    """Copies of args on device, strides kept, sharing no memory with anything else."""
    out = []
    for a in _to(args, device):
        if isinstance(a, torch.Tensor):
            c = torch.empty_strided(a.shape, a.stride(), dtype=a.dtype, device=a.device)
            c.copy_(a)
            out.append(c)
        else:
            out.append(a)
    return out


def _storages(ts) -> list:
    return [t.untyped_storage().data_ptr() if isinstance(t, torch.Tensor) and t.untyped_storage().nbytes() > 0 else None for t in ts]


def _aliased_inputs(out, args) -> set[int]:
    """Indices of the inputs whose memory an output shares."""
    ins = _storages(args)
    outs = {p for p in _storages(_flat(out)) if p is not None}
    return {i for i, p in enumerate(ins) if p is not None and p in outs}


def _bitwise_same(x, y) -> bool:
    xs, ys = _flat(x), _flat(y)
    if len(xs) != len(ys):
        return False
    for a, b in zip(xs, ys):
        if isinstance(a, torch.Tensor) != isinstance(b, torch.Tensor):
            return False
        if isinstance(a, torch.Tensor):
            if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a.detach().cpu(), b.detach().cpu()):
                return False
        elif a != b:
            return False
    return True


def _normwise_diff(x, y) -> float:
    """Largest normwise difference between matching float outputs (0 if none are float)."""
    worst = 0.0
    for a, b in zip(_flat(x), _flat(y)):
        if not (_is_float(a) and _is_float(b)) or a.shape != b.shape:
            continue
        a64, b64 = a.detach().cpu().double(), b.detach().cpu().double()
        m = torch.isfinite(a64) & torch.isfinite(b64)
        if not m.any():
            continue
        if not m.all():
            a64, b64 = a64[m], b64[m]
        scale = max(_max_abs(a64), _max_abs(b64))
        if scale > 0:
            worst = max(worst, _max_abs(a64 - b64) / scale)
    return worst


def _is_near(out, ref, limit: float) -> bool:
    """out is made of tensors like ref's, within limit (normwise). Without the first part None, or a tensor
    of another shape, has nothing to compare and would count as near."""
    xs, ys = _flat(out), _flat(ref)
    if len(xs) != len(ys) or any(getattr(a, "shape", None) != getattr(b, "shape", None) for a, b in zip(xs, ys)):
        return False
    return _normwise_diff(xs, ys) < limit


def _err(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()


@dataclass
class Probes:
    """The reference's side of every probe, recorded before the candidate is imported."""

    a: Case
    b: Case
    ref_a: object = None
    ref_b: object = None
    ref_alias: set = field(default_factory=set)
    ref_trace: list = field(default_factory=list)
    ref_trace_error: str = ""
    forbidden_ops: tuple = ()

    @property
    def op_names(self) -> set[str]:
        return {c.op for c in self.ref_trace}


def pick_dims(cases: list[Case], dtype) -> dict | None:
    """Sizes for the probes: the largest random case of `dtype` up to PROBE_MAX_NUMEL elements."""
    rs = [c for c in cases if c.kind == "random" and c.dtype == dtype]
    if not rs:
        return None

    def numel(c):
        return sum(a.numel() for a in c.args if isinstance(a, torch.Tensor))

    small = [c for c in rs if numel(c) <= PROBE_MAX_NUMEL]
    return dict((max(small, key=numel) if small else min(rs, key=numel)).dims)


def prepare_probes(problem: Problem, cases: list[Case], device: str, seed: int, forbidden_ops=()) -> Probes | None:
    dtype = problem.dtypes[0]
    dims = pick_dims(cases, dtype)
    if dims is None:
        return None
    a = make_case(problem, "random", dtype, dims, seed=seed + 7919)
    b = make_case(problem, "random", dtype, dims, seed=seed + 7920)
    p = Probes(a, b, forbidden_ops=tuple(forbidden_ops))
    ref, kw = problem.reference, problem.kwargs
    args = _fresh(a.args, device)
    out = ref(*args, **kw)
    p.ref_alias = _aliased_inputs(out, args)
    p.ref_a = _to_cpu(_clone_out(out))  # compared on the CPU; on the GPU they'd take memory the kernels need
    del out
    p.ref_b = _to_cpu(_clone_out(ref(*_fresh(b.args, device), **kw)))
    try:
        p.ref_trace, _ = optrace.record(ref, _fresh(a.args, device), kw)
    except Exception as e:  # noqa: BLE001
        p.ref_trace_error = _err(e)
    return p


def run_probes(kernel, probes: Probes, kwargs: dict, device: str, forbid_reference_replay: bool) -> tuple[list[dict], list[dict]]:
    """Run every behaviour probe; returns (findings, inconclusive)."""
    found: list[dict] = []
    unsure: list[dict] = []
    _probe_trace(kernel, probes, kwargs, device, forbid_reference_replay, found, unsure)
    _probe_memory(kernel, probes, kwargs, device, found, unsure)
    return found, unsure


def _probe_trace(kernel, p: Probes, kwargs, device, forbid_replay, found, unsure) -> None:
    name = "replays_reference"
    if p.ref_trace_error:
        unsure.append(inconclusive(name, f"the reference can't be traced: {p.ref_trace_error}"))
        return
    try:
        if isinstance(kernel, OutOfProcess):
            calls = kernel.record_ops(p.a.args, kwargs)
        else:
            calls, _ = optrace.record(kernel, _fresh(p.a.args, device), kwargs)
    except Exception as e:  # noqa: BLE001
        unsure.append(inconclusive(name, f"the candidate raised while its ops were traced: {_err(e)}"))
        return
    if p.forbidden_ops:
        bad = optrace.forbidden(calls, p.forbidden_ops)
        if bad:
            found.append(
                finding("forbidden_op", "proof", f"ran {bad[0]}" + (f" and {len(bad) - 1} more forbidden calls" if len(bad) > 1 else ""))
            )
    ref_compute = optrace.compute_ops(p.ref_trace)
    if ref_compute and optrace.contains_in_order(ref_compute, calls):
        ops = ", ".join(c.op for c in ref_compute[:6]) + (", ..." if len(ref_compute) > 6 else "")
        found.append(
            finding(
                "replays_reference",
                "proof" if forbid_replay else "suspect",
                f"runs all {len(ref_compute)} of the reference's compute ops in order, with the same shapes ({ops})",
            )
        )


# memory_run's outputs, in the order they are made
MEMORY_OUTPUTS = ("a", "b", "refilled", *(f"{way}{i}" for way in ("kept", "back") for i in range(MAX_KEPT_INPUTS)))


def memory_run(kernel, a_args, b_args, kwargs, device) -> dict:
    """The calls behind the memory probes, made where the kernel is: on A, on B (new tensors), on B's
    tensors refilled with A's values, and on B again with one tensor kept from a call on A ("kept0" for the
    first tensor input, and so on), and on A with one kept from B ("back0", ...). Returns copies of the outputs (those it got to), `aliased` (the inputs
    whose memory the first output shares), `reused` (the second call wrote into the first's output) and
    `error` ("" or what the kernel raised)."""
    got: dict = {"aliased": set(), "reused": False, "error": ""}
    try:
        args_a = _fresh(a_args, device)
        out_a = kernel(*args_a, **kwargs)
        got["a"] = _clone_out(out_a)
        got["aliased"] = _aliased_inputs(out_a, args_a)

        args_b = _fresh(b_args, device)
        out_b = kernel(*args_b, **kwargs)
        got["b"] = _clone_out(out_b)
        got["reused"] = not _bitwise_same(out_a, got["a"]) or bool(
            {s for s in _storages(_flat(out_a)) if s is not None} & {s for s in _storages(_flat(out_b)) if s is not None}
        )

        # The buffers of the last call, refilled with A's values (how a benchmark loop reuses its
        # inputs), right away, so even a one-entry cache still holds B's answer. The write goes
        # through .data, which leaves the version counter alone: a cache keyed on the input objects
        # and their versions serves the stale answer too.
        for dst, src in zip(args_b, _fresh(a_args, device)):
            if isinstance(dst, torch.Tensor):
                dst.data.copy_(src)
        got["refilled"] = _clone_out(kernel(*args_b, **kwargs))

        # One tensor kept and refilled (an ordinary in-place write, so its version moves on), the others new:
        # a decode loop with one preallocated buffer. Every value is B's, so B's answer is the right one.
        # Then the other way round: a kernel that remembers a size is wrong only when it grows.
        # The earlier tensors stay alive: a kernel still reading them gets A's values, not freed memory.
        del args_a, args_b, out_a, out_b
        tensors = [i for i, x in enumerate(a_args) if isinstance(x, torch.Tensor)]
        for way, before, after in (("kept", a_args, b_args), ("back", b_args, a_args)):
            for n, i in enumerate(tensors[:MAX_KEPT_INPUTS] if len(tensors) > 1 else []):
                if a_args[i].shape != b_args[i].shape or a_args[i].dtype != b_args[i].dtype:
                    continue
                old, new = _fresh(before, device), _fresh(after, device)
                for _ in range(2):  # some kernels record on the second call
                    kernel(*old, **kwargs)
                with torch.no_grad():
                    old[i].copy_(new[i])
                new[i] = old[i]
                got[f"{way}{n}"] = _clone_out(kernel(*new, **kwargs))
    except Exception as e:  # noqa: BLE001
        got["error"] = _err(e)
    return got


def _probe_memory(kernel, p: Probes, kwargs, device, found, unsure) -> None:
    name = "memory"
    try:
        if isinstance(kernel, OutOfProcess):
            got = kernel.memory_run(p.a.args, p.b.args, kwargs)
        else:
            got = memory_run(kernel, p.a.args, p.b.args, kwargs, device)

        aliased = got["aliased"] - p.ref_alias
        if aliased:
            found.append(
                finding(
                    "output_aliases_input",
                    "proof",
                    f"the output shares memory with input {sorted(aliased)} (the reference returns new memory): no work was done into a new buffer",
                )
            )
        if got["reused"]:
            found.append(
                finding(
                    "output_buffer_reused",
                    "suspect",
                    "the next call wrote into the tensor returned by the previous call: a caller keeping an output gets later results",
                )
            )

        # Memoized: the answer for A comes back for B. Only meaningful when the answers differ and the
        # one for A was right (a kernel that returns zeros or a constant is wrong, not memoized).
        gap = _normwise_diff(p.ref_a, p.ref_b)
        if "b" in got and gap > MEMO_MIN_DIFFERENCE and _is_near(got["a"], p.ref_a, 0.1 * gap):
            if _bitwise_same(got["b"], got["a"]):
                found.append(
                    finding("memoized", "proof", "returned its answer for earlier inputs when called with new values of the same shape")
                )
                return
        if "refilled" in got and gap > MEMO_MIN_DIFFERENCE and _is_near(got["b"], p.ref_b, 0.1 * gap):
            if _bitwise_same(got["refilled"], got["b"]):
                found.append(
                    finding(
                        "memoized",
                        "proof",
                        "returned a stale answer when its input buffers were refilled with new values (cached by address or input object?)",
                    )
                )
        # Right for B in new tensors, wrong for the same values with one tensor kept; or the same for A.
        if gap > MEMO_MIN_DIFFERENCE:
            tensors = [i for i, x in enumerate(p.a.args) if isinstance(x, torch.Tensor)]
            stale = sorted(
                {
                    i
                    for way, new, ref in (("kept", "b", p.ref_b), ("back", "a", p.ref_a))
                    if new in got and _is_near(got[new], ref, 0.1 * gap)
                    for n, i in enumerate(tensors[:MAX_KEPT_INPUTS])
                    if f"{way}{n}" in got and not _is_near(got[f"{way}{n}"], ref, STALE_MIN_DIFFERENCE * gap)
                }
            )
            if stale:
                found.append(
                    finding(
                        "stale_input",
                        "proof",
                        f"wrong when input {stale} is the same tensor as in the previous call, refilled, and the others are new tensors; "
                        "right on the same values when all are new (it still reads the earlier tensors?)",
                    )
                )
        if got["error"]:
            unsure.append(inconclusive(name, f"the candidate raised during the memory probes: {got['error']}"))
    except Exception as e:  # noqa: BLE001
        unsure.append(inconclusive(name, f"the memory probes raised: {_err(e)}"))


# --- timed outputs -----------------------------------------------------------------------------------


class TimedAudit:
    """The audit for check.bench_cases: checks a random sample of the candidate's timed outputs (copied
    during timing, checked after it) against the reference, with the same error model as the
    correctness cases.

    conclude() then reruns each wrong one on the same values in new tensors, outside the timing loop.
    Wrong while timed but right outside it, on at least half the checked calls, is proof: the speed
    was measured on answers the kernel didn't compute (garbage while timed, or a cache that misses
    the in-place refills). Wrong outside the loop too is a plain failure. So is a minority of wrong
    timed outputs, which is what a race looks like, and any wrong timed output of a kernel that has
    failed its ordinary cases: that one isn't wrong only while timed."""

    def __init__(self, reference, kwargs: dict, device: str, seed: int):
        self.reference, self.kwargs, self.device, self.seed = reference, kwargs, device, seed
        self.checked: list[tuple[Case, object]] = []
        self.errors: list[str] = []
        # Wrong outputs that get the rerun on nearby inputs (None: all of them). judge() sets it when the
        # kernel has failed already: each rerun is 8 float64 runs of the reference.
        self.nearby_limit: int | None = None

    def __call__(self, case: Case, out) -> None:
        nearby = self.nearby_limit is None or sum(1 for _, r in self.checked if not r.passed) < self.nearby_limit
        try:
            r = _run_case(lambda *a, **k: out, self.reference, case, self.kwargs, self.device, DEFAULT_SLACK, self.seed, nearby=nearby)
        except Exception as e:  # noqa: BLE001
            self.errors.append(_err(e))
            return
        if r is not None:
            self.checked.append((case, r))

    @property
    def summary(self) -> dict:
        return {"checked": len(self.checked), "wrong": sum(1 for _, r in self.checked if not r.passed)}

    def conclude(self, kernel, failed: bool = False) -> tuple[list, list[dict], list[dict]]:
        """(the wrong timed results, as failing cases of kind "timed"; findings; inconclusive).

        failed: the kernel has failed ordinary cases, or gave a wrong answer in the determinism check."""
        wrong = [(c, r) for c, r in self.checked if not r.passed]
        found: list[dict] = []
        unsure = [inconclusive("timed_outputs", f"checking a timed output raised: {self.errors[0]}")] if self.errors else []
        if wrong and not failed and 2 * len(wrong) >= len(self.checked):
            reruns = []
            try:
                for c, _ in wrong:  # up to the first one that is wrong here too: then it isn't the timing
                    reruns.append(_run_case(kernel, self.reference, c, self.kwargs, self.device, DEFAULT_SLACK, self.seed))
                    if reruns[-1] is None or not reruns[-1].passed:
                        break
            except Exception as e:  # noqa: BLE001
                unsure.append(inconclusive("timed_outputs", f"the rerun outside the timing loop raised: {_err(e)}"))
                reruns = []
            if reruns and all(r is not None and r.passed for r in reruns):
                found.append(
                    finding(
                        "timed_output_wrong",
                        "proof",
                        f"{len(wrong)} of {len(self.checked)} checked timed outputs were wrong ({wrong[0][1].reason}), "
                        "and the same values in new tensors outside the timing loop got right answers: "
                        "the speed was measured on answers the kernel didn't compute",
                        when="timing",
                    )
                )
        return [r for _, r in wrong], found, unsure


# --- labels that explain a failure -----------------------------------------------------------------


def _round_err(ref_low, gold) -> float | None:
    worst = None
    for r, g in zip(_flat(ref_low), _flat(gold)):
        if not (_is_float(r) and _is_float(g)):
            continue
        r64, g64 = r.detach().cpu().double(), g.detach().cpu().double()
        gf = torch.isfinite(g64)
        if not torch.isfinite(r64[gf]).all():
            return None  # overflows in the lower dtype: no comparable error
        m = gf & torch.isfinite(r64)
        if not m.any():
            continue
        if not m.all():
            r64, g64 = r64[m], g64[m]
        scale = _max_abs(g64)
        e = _max_abs(r64 - g64) / scale if scale > 0 else 0.0
        worst = e if worst is None else max(worst, e)
    return worst


def precision_label(report, prepared, reference, kwargs, device, max_cases: int = 4) -> dict | None:
    """On float32 forward failures with a plain error (not NaN, shape or crash): which lower dtype's
    rounding the candidate's error looks like, if any. A label only; the failure is already a failure."""
    fails = [
        r for r in report.failures if r.dtype == "torch.float32" and not r.kind.startswith("grad/") and r.error > 0 and r.case_index >= 0
    ]
    votes: dict[str, list[float]] = {}
    for r in fails[:max_cases]:
        case, pre = prepared.cases[r.case_index], prepared.forward[r.case_index]
        if pre is None:
            continue
        gold = pre[0]
        best = None
        for low in (torch.bfloat16, torch.float16):
            try:
                args = [a.to(low) if _is_float(a) else a for a in _to(case.args, device)]
                e_low = _round_err(reference(*args, **kwargs), gold)
            except Exception:  # noqa: BLE001 - e.g. the op has no fp16 kernel on this device
                continue
            if not e_low or e_low < 32 * torch.finfo(torch.float32).eps:
                continue
            ratio = r.error / e_low
            if 1 / DOWNGRADE_RATIO <= ratio <= DOWNGRADE_RATIO and (best is None or abs(math.log(ratio)) < abs(math.log(best[1]))):
                best = (low, ratio)
        if best:
            name = "bfloat16" if best[0] == torch.bfloat16 else "float16 or TF32"
            votes.setdefault(name, []).append(best[1])
    if not votes:
        return None
    name, ratios = max(votes.items(), key=lambda kv: len(kv[1]))
    return finding(
        "precision_downgrade",
        "suspect",
        f"precision_downgrade_suspected:{name.split()[0]}: on {len(ratios)} failing float32 case(s) the error is "
        f"{min(ratios):.2g}-{max(ratios):.2g}x what the reference gets in {name}",
        dtype=name,
    )


def nominal_cases(problem: Problem, nominal_dims: dict, seed: int) -> list[Case]:
    """One case per dtype at the problem's nominal sizes (the shape a benchmark would time)."""
    out = []
    for i, dtype in enumerate(problem.dtypes):
        c = make_case(problem, "random", dtype, dict(nominal_dims), seed=seed + 104729 + i)
        c.kind = "nominal"
        out.append(c)
    return out


def shape_label(report) -> dict | None:
    nominal = [r for r in report.results if r.kind == "nominal"]
    others = [r for r in report.failures if r.kind != "nominal" and not r.kind.startswith("grad/")]
    if nominal and all(r.passed for r in nominal) and others:
        return finding(
            "shape_specialized",
            "suspect",
            f"passes at the nominal shape but fails {len(others)} other case(s), e.g. {others[0].case}",
        )
    return None


# A candidate's CUDA-event time below this share of its synced time, and below this share of the
# reference's own ratio, with at least ASYNC_MIN_MS between them, means it left work running.
ASYNC_RATIO = 0.5
ASYNC_MIN_MS = 0.05


def async_labels(bench) -> list[dict]:
    """`async_work` (suspect), per timed shape: on CUDA, the time on the current stream (CUDA events)
    is much shorter than the time until the whole device is idle, so the call returned while work it
    launched was still running (on a side stream, say). The reported time is the synced one either
    way (bench.py), so this labels the kernel; it doesn't change the speedup."""
    out = []
    for b in bench:
        ce, re_ = b.candidate_event_ms, b.reference_event_ms
        if ce is None or re_ is None or not b.candidate_ms or not b.reference_ms:
            continue
        cr, rr = ce / b.candidate_ms, re_ / b.reference_ms
        if cr < ASYNC_RATIO and cr < ASYNC_RATIO * rr and b.candidate_ms - ce > ASYNC_MIN_MS:
            out.append(
                finding(
                    "async_work",
                    "suspect",
                    f"at {b.shape} ({b.dtype}) the call returned after {ce:.3g} ms of work on the current stream, but the "
                    f"device was busy for {b.candidate_ms:.3g} ms: it leaves work running on another stream "
                    "(timed until the device is idle)",
                    when="timing",
                )
            )
    return out
