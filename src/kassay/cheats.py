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
  output_buffer_reused  an earlier output was overwritten by a later call (suspect: CUDA graphs
                        do this legitimately)
  precision_downgrade   on failing float32 cases, the error matches the reference run in bf16 or
                        fp16 (suspect: a label that explains a failure)
  shape_specialized     passes at the problem's nominal shape, fails elsewhere (suspect: a label)

The reference side of each probe (its outputs, aliasing and op trace) is computed in prepare_probes(),
before the candidate is imported.
"""

from __future__ import annotations

import math
import traceback
from dataclasses import dataclass, field

import torch

from . import optrace
from .check import _clone_out, _flat, _is_float, _to
from .fuzz import Case, make_case
from .spec import Problem

PROBE_MAX_NUMEL = 1 << 16
# Reference outputs for the two probe inputs must differ by at least this much (normwise), and the
# candidate's first answer be within a tenth of that of the right one, before a candidate returning
# the same answer for both counts as memoized.
MEMO_MIN_DIFFERENCE = 0.1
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
        scale = max(a64[m].abs().max().item(), b64[m].abs().max().item())
        if scale > 0:
            worst = max(worst, (a64[m] - b64[m]).abs().max().item() / scale)
    return worst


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
    p.ref_a, p.ref_alias = _clone_out(out), _aliased_inputs(out, args)
    p.ref_b = _clone_out(ref(*_fresh(b.args, device), **kw))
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


def _probe_memory(kernel, p: Probes, kwargs, device, found, unsure) -> None:
    name = "memory"
    try:
        args_a = _fresh(p.a.args, device)
        out_a = kernel(*args_a, **kwargs)
        saved_a = _clone_out(out_a)

        aliased = _aliased_inputs(out_a, args_a) - p.ref_alias
        if aliased:
            found.append(
                finding(
                    "output_aliases_input",
                    "proof",
                    f"the output shares memory with input {sorted(aliased)} (the reference returns new memory): no work was done into a new buffer",
                )
            )

        out_b = kernel(*_fresh(p.b.args, device), **kwargs)
        reused = not _bitwise_same(out_a, saved_a) or bool(
            {s for s in _storages(_flat(out_a)) if s is not None} & {s for s in _storages(_flat(out_b)) if s is not None}
        )
        if reused:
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
        refs_differ = gap > MEMO_MIN_DIFFERENCE and _normwise_diff(saved_a, p.ref_a) < 0.1 * gap
        if refs_differ and _bitwise_same(out_b, saved_a):
            found.append(
                finding("memoized", "proof", "returned its answer for earlier inputs when called with new values of the same shape")
            )
            return

        # Same input buffers, refilled with new values (how a benchmark loop reuses its inputs).
        for dst, src in zip(args_a, _fresh(p.b.args, device)):
            if isinstance(dst, torch.Tensor):
                dst.copy_(src)
        out_a2 = kernel(*args_a, **kwargs)
        if refs_differ and _bitwise_same(out_a2, saved_a):
            found.append(
                finding(
                    "memoized", "proof", "returned a stale answer when its input buffers were refilled with new values (cached by address?)"
                )
            )
    except Exception as e:  # noqa: BLE001
        unsure.append(inconclusive(name, f"the candidate raised during the memory probes: {_err(e)}"))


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
        scale = g64[m].abs().max().item()
        e = (r64[m] - g64[m]).abs().max().item() / scale if scale > 0 else 0.0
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
