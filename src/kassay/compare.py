"""Compare a candidate output against a float64 "golden" output and the reference's own output.

The idea: PyTorch's reference in low precision is itself inexact. A candidate is accepted if its
normwise error against the float64 golden result is not much worse than the reference's own error
in the same dtype (`slack` times), with a small per-dtype floor so exact references don't demand
bit-exactness.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Minimum accepted normalized error per dtype (a few ulps of headroom).
ERROR_FLOOR = {
    torch.float64: 1e-12,
    torch.float32: 1e-5,
    torch.float16: 2e-3,
    torch.bfloat16: 1.6e-2,
}
DEFAULT_SLACK = 4.0


@dataclass
class Comparison:
    ok: bool
    reason: str = ""
    cand_error: float = 0.0
    ref_error: float = 0.0
    threshold: float = 0.0


def _normalized_error(out: torch.Tensor, gold: torch.Tensor, mask: torch.Tensor, dtype: torch.dtype) -> float:
    """Normwise relative error: max |out - gold| / max |gold| over the finite elements.

    Normwise (not elementwise) on purpose: outputs that come from cancellation, like softmax
    gradients, have elements near zero whose elementwise relative error is large for every
    correct implementation, PyTorch's included.
    """
    if mask.sum() == 0:
        return 0.0
    o, g = out[mask], gold[mask]
    scale = g.abs().max().item()
    err = (o - g).abs().max().item()
    if scale == 0.0:
        return err  # all-zero answer: any nonzero output is absolute error
    return err / scale


def _flatten(x) -> list:
    if isinstance(x, (tuple, list)):
        return [t for item in x for t in _flatten(item)]
    return [x]


def compare_outputs(cand, ref, gold, slack: float = DEFAULT_SLACK) -> Comparison:
    cands, refs, golds = _flatten(cand), _flatten(ref), _flatten(gold)
    if len(cands) != len(refs):
        return Comparison(False, f"returned {len(cands)} outputs, reference returns {len(refs)}")

    worst = Comparison(True)
    for i, (c, r, g) in enumerate(zip(cands, refs, golds)):
        tag = f"output[{i}] " if len(cands) > 1 else ""
        if not isinstance(r, torch.Tensor):
            if c != r:
                return Comparison(False, f"{tag}value {c!r} != reference {r!r}")
            continue
        if not isinstance(c, torch.Tensor):
            return Comparison(False, f"{tag}returned {type(c).__name__}, expected Tensor")
        if tuple(c.shape) != tuple(r.shape):
            return Comparison(False, f"{tag}shape {tuple(c.shape)} != reference {tuple(r.shape)}")
        if c.dtype != r.dtype:
            return Comparison(False, f"{tag}dtype {c.dtype} != reference {r.dtype}")

        c, r = c.detach().cpu(), r.detach().cpu()
        if not r.dtype.is_floating_point:
            if not torch.equal(c, r):
                n = (c != r).sum().item()
                return Comparison(False, f"{tag}{n} elements differ (exact match required for {r.dtype})")
            continue

        c64, r64, g64 = c.double(), r.double(), g.detach().cpu().double()
        gf, rf, cf = torch.isfinite(g64), torch.isfinite(r64), torch.isfinite(c64)

        # Non-finite where the true answer is finite, and the reference managed to stay finite.
        bad = gf & rf & ~cf
        if bad.any():
            n = bad.sum().item()
            return Comparison(False, f"{tag}{n} NaN/inf outputs where the correct result is finite (overflow or bad masking?)")

        # True answer is NaN/inf: candidate must match either the golden or the reference behaviour.
        special = ~gf
        if special.any():
            same_as_gold = (torch.isnan(c64) & torch.isnan(g64)) | (c64 == g64)
            same_as_ref = (torch.isnan(c64) & torch.isnan(r64)) | (c64 == r64)
            miss = special & ~(same_as_gold | same_as_ref)
            if miss.any():
                return Comparison(False, f"{tag}{miss.sum().item()} outputs fail to propagate NaN/inf from the inputs")

        mask = gf & rf & cf
        ce = _normalized_error(c64, g64, mask, r.dtype)
        re = _normalized_error(r64, g64, mask, r.dtype)
        thr = max(slack * re, ERROR_FLOOR.get(r.dtype, 1e-5))
        if ce > thr:
            return Comparison(False, f"{tag}error {ce:.3g} > allowed {thr:.3g} (reference's own error {re:.3g})", ce, re, thr)
        if ce >= worst.cand_error:
            worst = Comparison(True, "", ce, re, thr)
    return worst
