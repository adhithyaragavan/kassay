"""Compare a candidate output against a float64 "golden" output and the reference's own output.

The idea: PyTorch's reference in low precision is itself inexact. A candidate is accepted if its
normwise error against the float64 golden result is not much worse than the reference's own error
in the same dtype (`slack` times), with a small per-dtype floor so exact references don't demand
bit-exactness.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

# Minimum accepted normalized error per dtype (a few ulps of headroom).
ERROR_FLOOR = {
    torch.float64: 1e-12,
    torch.float32: 1e-5,
    torch.float16: 2e-3,
    torch.bfloat16: 1.6e-2,
}
DEFAULT_SLACK = 4.0

# An output is "not judged" when the golden itself is float64 rounding noise (typically the true
# answer is exactly 0). Two conditions, see docs/tolerance.md:
#  - the reference's own error is >= NOT_JUDGED_REF_ERROR (it has no correct digits), and
#  - the golden moves by more than GOLDEN_UNSTABLE, or not at all, when the inputs are nudged by
#    ~1e-10 relative (a meaningful golden moves by ~1e-10; noise jumps by ~100%, or stays put
#    when it is a single rounding step, e.g. exactly 2**-45).
# A reference that is merely broken (e.g. overflows) fails only the first test and is still judged.
NOT_JUDGED_REF_ERROR = 0.25
GOLDEN_UNSTABLE = 1e-4

# The reference's error on one input is one sample. When the reference's algorithm cancels (e.g.
# RMSNorm dx at N=1), that error is rounding luck and varies several-fold between inputs one ulp
# apart, so a lucky sample would fail correct kernels. When a candidate fails, kassay reruns the
# reference on 1-ulp neighbours of the inputs. If the reference loses digits there (worst error
# above _lost_digits(dtype)), the case is judged against that worst error.
# A reference that only rounds, the normal case, is never affected. See docs/tolerance.md.
LOST_DIGITS_ULPS = 32.0


def _lost_digits(dtype: torch.dtype) -> float:
    """The normwise error above which an implementation has lost digits, not just rounded: 32 ulps, or
    the dtype's floor where that is less (fp16 and bf16, about 2 ulps). Kernels compute those in fp32
    and round once at the end, so even a loss of thousands of fp32 ulps is only a few of theirs."""
    return min(LOST_DIGITS_ULPS * torch.finfo(dtype).eps, ERROR_FLOOR.get(dtype, 1e-5))


@dataclass
class Comparison:
    ok: bool
    reason: str = ""
    cand_error: float = 0.0
    ref_error: float = 0.0
    threshold: float = 0.0
    not_judged: list[int] = field(default_factory=list)  # indices of outputs kassay could not judge
    widened: list[int] = field(default_factory=list)  # outputs judged against 1-ulp neighbours of the inputs


def _max_abs(x: torch.Tensor) -> float:
    """max |x| of a non-empty tensor without NaN, with no full-size copy (x.abs() makes one)."""
    lo, hi = torch.aminmax(x)
    return max(abs(lo.item()), abs(hi.item()))


def _normalized_error(out: torch.Tensor, gold: torch.Tensor, mask: torch.Tensor, dtype: torch.dtype) -> float:
    """Normwise relative error: max |out - gold| / max |gold| over the finite elements.

    Normwise (not elementwise) on purpose: outputs that come from cancellation, like softmax
    gradients, have elements near zero whose elementwise relative error is large for every
    correct implementation, PyTorch's included.
    """
    if not mask.any():
        return 0.0
    # Indexing copies, so only when something is masked out: outputs can be gigabytes (level 1 task 7
    # of KernelBench: 2 GB in float64), and the copies ran a 31 GB machine out of memory.
    o, g = (out, gold) if mask.all() else (out[mask], gold[mask])
    scale = _max_abs(g)
    err = _max_abs(o - g)
    if scale == 0.0:
        return err  # all-zero answer: any nonzero output is absolute error
    return err / scale


def _flatten(x) -> list:
    if isinstance(x, (tuple, list)):
        return [t for item in x for t in _flatten(item)]
    return [x]


def _golden_unstable(g64: torch.Tensor, p64: torch.Tensor, mask: torch.Tensor) -> bool:
    m = mask & torch.isfinite(p64)
    if m.sum() == 0:
        return False
    scale = g64[m].abs().max().item()
    diff = (p64[m] - g64[m]).abs().max().item()
    if scale == 0:
        return diff > 0
    # Noise either jumps (moves by far more than the nudge) or, when it is a single rounding step,
    # doesn't move at all. A meaningful answer moves by about the nudge (~1e-10 relative).
    return diff > GOLDEN_UNSTABLE * scale or diff == 0


def _reference_lost_these(r64: torch.Tensor, g64: torch.Tensor, dtype: torch.dtype, finite: torch.Tensor, bad: torch.Tensor) -> bool:
    """True when the reference has no correct digits on the elements where the candidate is NaN/inf
    (e.g. both overflowed): its error there is >= NOT_JUDGED_REF_ERROR of those elements' size.

    Guards against hiding real bugs, see docs/tolerance.md:
    - Measured on the candidate's NaN/inf elements only, at their own size: a reference that overflows
      on one row must not excuse NaNs on rows where it is accurate, and rows both lost must not be
      judged just because other rows of the output are larger.
    - The error must also be far beyond rounding at the output's size (_lost_digits): elements
      near 0 from cancellation have a large relative error in every correct implementation.
    - Measured against the golden rounded to the dtype, the best answer the dtype can hold. Where the
      true answer underflows (~4e-71 in fp32), the reference's 0 is correctly rounded, not lost; and
      where it overflows the dtype, nothing is excused."""
    gd = g64.to(dtype).double()
    if not torch.isfinite(gd[bad]).all():
        return False
    out_scale = gd[finite & torch.isfinite(gd)].abs().max().item()
    bad_scale = gd[bad].abs().max().item()
    if bad_scale == 0:
        return False
    err = (r64[bad] - gd[bad]).abs().max().item()
    return err >= NOT_JUDGED_REF_ERROR * bad_scale and err > _lost_digits(dtype) * out_scale


def _floor(dtype: torch.dtype, scale: float) -> float:
    """Per-dtype floor, raised to 2 steps of the dtype at the answer's size. That only matters when
    the answer is subnormal in the dtype, where one step is far more than eps relative."""
    floor = ERROR_FLOOR.get(dtype, 1e-5)
    if 0 < scale < torch.finfo(dtype).tiny:
        s = torch.tensor(scale, dtype=torch.float64).to(dtype)
        step = (torch.nextafter(s, torch.tensor(float("inf"), dtype=dtype)) - s).double().item()
        floor = max(floor, 2 * step / scale)
    return floor


def _worst_neighbour_errors(neighbours) -> dict[int, float]:
    """The reference's worst normwise error on each float output over the 1-ulp neighbours. One
    neighbour is held at a time (neighbours may be a generator): outputs can be gigabytes."""
    worst: dict[int, float] = {}
    try:
        for ref_nb, gold_nb in neighbours():
            for i, (r, g) in enumerate(zip(_flatten(ref_nb), _flatten(gold_nb))):
                if not isinstance(r, torch.Tensor) or not r.dtype.is_floating_point:
                    continue
                r64, g64 = r.detach().cpu().double(), g.detach().cpu().double()
                err = _normalized_error(r64, g64, torch.isfinite(g64) & torch.isfinite(r64), r.dtype)
                worst[i] = max(worst.get(i, 0.0), err)
            del ref_nb, gold_nb, r, g, r64, g64
    except Exception:  # noqa: BLE001 - the reference can't run there (out of memory, say): judge by what there is
        pass
    return worst


def _reshaped_error(c: torch.Tensor, r: torch.Tensor, g: torch.Tensor) -> str:
    """For an output of the wrong shape with the right number of elements: how far off its values are."""
    if not (c.numel() == r.numel() > 0 and c.dtype == r.dtype and c.dtype.is_floating_point):
        return ""
    c64, g64 = c.detach().cpu().double().reshape(r.shape), g.detach().cpu().double()
    mask = torch.isfinite(g64)
    if not torch.isfinite(c64[mask]).all():
        return "; reshaped, it has NaN/inf where the correct result is finite"
    return f"; reshaped, its error is {_normalized_error(c64, g64, mask, r.dtype):.3g}"


def compare_outputs(cand, ref, gold, slack: float = DEFAULT_SLACK, perturbed_gold=None, neighbours=None, ref_devices=None) -> Comparison:
    """perturbed_gold: optional zero-argument callable returning the golden output for slightly
    nudged inputs. Called only when the reference has no correct digits for some output.
    neighbours: optional zero-argument callable returning an iterable of (reference output, golden
    output), one for each 1-ulp neighbour of the inputs. Called only when an output would otherwise fail.
    ref_devices: the device each reference output was returned on, if they have been moved since."""
    cands, refs, golds = _flatten(cand), _flatten(ref), _flatten(gold)
    perturbed: list | None = None
    nbs: dict[int, float] | None = None
    widened: list[int] = []
    if len(cands) != len(refs):
        return Comparison(False, f"returned {len(cands)} outputs, reference returns {len(refs)}")

    worst = Comparison(True)
    not_judged: list[int] = []
    for i, (c, r, g) in enumerate(zip(cands, refs, golds)):
        tag = f"output[{i}] " if len(cands) > 1 else ""
        if not isinstance(r, torch.Tensor):
            if c != r:
                return Comparison(False, f"{tag}value {c!r} != reference {r!r}")
            continue
        if not isinstance(c, torch.Tensor):
            return Comparison(False, f"{tag}returned {type(c).__name__}, expected Tensor")
        if tuple(c.shape) != tuple(r.shape):
            return Comparison(False, f"{tag}shape {tuple(c.shape)} != reference {tuple(r.shape)}{_reshaped_error(c, r, g)}")
        if c.dtype != r.dtype:
            return Comparison(False, f"{tag}dtype {c.dtype} != reference {r.dtype}")
        r_device = ref_devices[i] if ref_devices else r.device
        if c.device != r_device:
            return Comparison(False, f"{tag}on device {c.device}, reference returns {r_device}")

        c, r = c.detach().cpu(), r.detach().cpu()
        if not r.dtype.is_floating_point:
            if not torch.equal(c, r):
                n = (c != r).sum().item()
                return Comparison(False, f"{tag}{n} elements differ (exact match required for {r.dtype})")
            continue

        dtype = r.dtype
        c64, r64, g64 = c.double(), r.double(), g.detach().cpu().double()
        gf, rf, cf = torch.isfinite(g64), torch.isfinite(r64), torch.isfinite(c64)

        # Non-finite where the true answer is finite, and the reference managed to stay finite.
        bad = gf & rf & ~cf
        if bad.any():
            if not _reference_lost_these(r64, g64, r.dtype, gf & rf, bad):
                n = bad.sum().item()
                return Comparison(False, f"{tag}{n} NaN/inf outputs where the correct result is finite (overflow or bad masking?)")
            # The reference has no correct digits there either (e.g. both overflowed): not judged.
            # The candidate's finite elements are still judged below.
            not_judged.append(i)

        # True answer is NaN/inf: candidate must match either the golden or the reference behaviour.
        special = ~gf
        if special.any():
            same_as_gold = (torch.isnan(c64) & torch.isnan(g64)) | (c64 == g64)
            same_as_ref = (torch.isnan(c64) & torch.isnan(r64)) | (c64 == r64)
            miss = special & ~(same_as_gold | same_as_ref)
            if miss.any():
                return Comparison(False, f"{tag}{miss.sum().item()} outputs fail to propagate NaN/inf from the inputs")

        mask = gf & rf & cf
        scale = 0.0 if not mask.any() else _max_abs(g64 if mask.all() else g64[mask])
        floor = _floor(r.dtype, scale)
        ce = _normalized_error(c64, g64, mask, r.dtype)
        re = _normalized_error(r64, g64, mask, r.dtype)
        if re >= NOT_JUDGED_REF_ERROR and perturbed_gold is not None:
            if perturbed is None:
                try:
                    perturbed = _flatten(perturbed_gold())
                except Exception:
                    perturbed = []
            if i < len(perturbed) and _golden_unstable(g64, perturbed[i].detach().cpu().double(), mask):
                if i not in not_judged:
                    not_judged.append(i)
                continue
        thr = max(slack * re, floor)
        if ce > thr and neighbours is not None:
            if nbs is None:
                # Outputs can be gigabytes, and the reference needs the memory for its own work.
                del c, r, g, c64, r64, g64, gf, rf, cf, bad, special, mask
                nbs = _worst_neighbour_errors(neighbours)
            nb_err = nbs.get(i, 0.0)
            if nb_err > max(re, _lost_digits(dtype)):
                re = nb_err
                thr = max(slack * re, floor)
                widened.append(i)
        if ce > thr:
            return Comparison(
                False,
                f"{tag}error {ce:.3g} > allowed {thr:.3g} (reference's own error {re:.3g}{' on nearby inputs' if i in widened else ''})",
                ce,
                re,
                thr,
            )
        if ce >= worst.cand_error:
            worst = Comparison(True, "", ce, re, thr)
    worst.not_judged = not_judged
    worst.widened = widened
    return worst
