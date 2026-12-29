# How kassay decides "correct"

Low-precision kernels are never exact, so "correct" has to mean "about as accurate as a trusted implementation." This page explains how kassay measures that, and why.

## The three runs

For every test case kassay runs:

1. **Golden:** the reference in float64 on CPU. This is the answer we treat as true.
2. **Reference:** the same reference in the case dtype (fp32, fp16, bf16) on the device under test. This shows how accurate a trusted implementation can be in that dtype on that hardware.
3. **Candidate:** the kernel under test, same inputs, same device.

## The error metric: normwise relative error

```
error(out) = max |out - gold| / max |gold|      (over elements that are finite in all three)
```

Both maxima are taken over the whole output tensor, not per element. If `gold` is all zeros, the error is the absolute `max |out|`.

## The pass rule

```
pass  iff  error(candidate) <= max(slack * error(reference), floor[dtype])
```

- `slack` defaults to **4**. A candidate may be up to 4x less accurate than PyTorch's own result in the same dtype. That leaves room for a different accumulation order, fused ops and approximate intrinsics. It is still small enough to catch accumulating in the wrong dtype, a dropped term, or a wrong epsilon.
- `floor` keeps the rule from demanding bit-exactness when the reference happens to be exact (for example, the output is just a copy of the input):

  | dtype    | floor   | machine eps | floor in ulps |
  |----------|---------|-------------|---------------|
  | float32  | 1e-5    | 1.19e-7     | ~84           |
  | float16  | 2e-3    | 9.77e-4     | ~2            |
  | bfloat16 | 1.6e-2  | 7.81e-3     | ~2            |
  | float64  | 1e-12   | 2.22e-16    | ~4500         |

  The fp32 floor is generous on purpose. Fast fp32 kernels often use TF32 or fused approximate math, which is not a bug, and a normwise error of 1e-5 is still far below what a real fp32 bug produces.

Separate from the error check:

- **Non-finite outputs** fail when the golden answer and the reference are both finite there (overflow or bad masking), unless the reference has no correct digits there either (see "Non-finite outputs where the reference lost the answer too" below).
- **Expected NaN/inf** (the inputs contained NaN/inf) must match either the golden or the reference behaviour.
- **Integer and bool outputs** must match exactly.
- **Shape and dtype** must match the reference exactly.

## Why normwise and not elementwise

Elementwise relative error (`|out - gold| / |gold|` per element, which is what `torch.allclose` tests in spirit) gives false failures on any output computed by cancellation: elements that are the difference of two nearly equal numbers end up near zero. Those elements have huge relative error in every correct low-precision implementation, PyTorch's included.

### Example: the softmax gradient

`dx = y * (g - sum(g * y))` subtracts two nearly equal quantities for most elements. Measured with PyTorch's own `torch.softmax` backward, input `(64, 1000)`, seed 0, CPU (script below):

| dtype    | max elementwise rel. error | median elementwise | normwise | `torch.allclose` vs float64 |
|----------|----------------------------|--------------------|----------|-----------------------------|
| float32  | 3.1e-4                     | 1.2e-7             | 1.5e-7   | True                        |
| float16  | 1.0                        | 2.7e-4             | 7.1e-4   | **False**                   |
| bfloat16 | 17.4                       | 2.1e-3             | 4.2e-3   | **False**                   |

PyTorch's own fp16 gradient has an element that is 100% wrong, and its bf16 one has an element 1740% wrong, yet both are correct implementations. An elementwise rule would reject PyTorch itself. The normwise error stays at a small multiple of machine epsilon, so it separates "correct but inexact" from "wrong."

The trade-off: a normwise metric can miss a bug confined to small-magnitude elements. kassay offsets this with the `tiny_magnitude` and `zeros` cases, where the small elements are the whole output.

<details><summary>Script</summary>

```python
import torch
torch.manual_seed(0)
x64 = torch.randn(64, 1000, dtype=torch.float64)
g64 = torch.randn(64, 1000, dtype=torch.float64)

def grad(x, g):
    x = x.detach().requires_grad_(True)
    y = torch.softmax(x if x.dtype == torch.float64 else x.float(), -1).to(x.dtype)
    (dx,) = torch.autograd.grad(y, x, g)
    return dx.double()

gold = grad(x64, g64)
for dt in (torch.float32, torch.float16, torch.bfloat16):
    r = grad(x64.to(dt), g64.to(dt))
    nz = gold.abs() > 0
    elem = ((r - gold).abs() / gold.abs())[nz]
    norm = (r - gold).abs().max() / gold.abs().max()
    print(dt, elem.max().item(), elem.median().item(), norm.item())
```

</details>

## Outputs kassay can't judge

Sometimes the true answer is exactly 0, but a finite-precision computation can't land on 0. Then the float64 golden is just float64 rounding noise, and dividing by `max |gold|` divides by that noise.

### Example: LayerNorm gradient with a normalized dim of 1

With N = 1, `x - mean(x)` is identically 0, so the output is `b` and dx is exactly 0. Measured with `F.layer_norm`, eps = 1e-6:

| B    | float64 golden max \|dx\| | PyTorch fp32 (CPU) max \|dx\| |
|------|---------------------------|-------------------------------|
| 64   | 4.5e-13                   | 2.4e-4                        |
| 4097 | 2.3e-13                   | 1.2e-4                        |

On a T4, PyTorch's CUDA kernel returned exactly 0 (reference error 1). Liger-Kernel returned ordinary fp32 noise, about 1e-4. kassay reported "error 2e8" and failed a correct kernel (`findings/liger-layer_norm-grad-n1.md`).

### The rule

An output is **not judged** (neither passes nor fails; the report counts such cases on a `not judged:` line) only when both are true:

1. **The reference has no correct digits:** its own normwise error is ≥ 0.25.
2. **The golden is noise:** rerunning the float64 reference with every float input nudged by about 1e-10 (relative) moves the golden by more than 1e-4 of its size, **or doesn't move it at all**. A meaningful golden moves by about 1e-10. Noise jumps by about 100%, or, when it is a single rounding step, stays exactly where it was. Measured: LayerNorm dx at N=1 moved by 1 or more at B = 64 and 4097. At B = 3 on seed 0 the golden was `[0, -2**-45, 0]`, unchanged by the nudge (the T4 rerun caught this). Softmax and RMSNorm, including the large-input cases, moved by 2e-10 to 5e-10.

The nudged run happens only when (1) is true, so it costs almost nothing.

Both conditions are needed. A first version used only (1). That hid real failures: with large inputs, the RMSNorm reference overflows (x² is inf in fp32), so its own error is 1. The golden is still meaningful there, and the planted `rmsnorm_eps_outside_sqrt` bug returns 3.7e13 where the answer is about 1. Condition (2) keeps such cases judged. Across seeds 0-2 with `--grad`, every verdict on `examples/` is identical before and after this change.

Other outputs of the same case (here dw and db) are still checked. Shape, dtype, NaN/inf and in-place checks apply to every output.

What it gives up: a kernel returning garbage where the true answer is exactly 0 *and* the trusted reference has no correct digits either.

Known gap: when the golden is exactly 0 everywhere (not noise) and the reference is also exactly 0, the error is absolute, so a correct kernel with rounding noise above the floor would fail. This hasn't been seen in practice: Liger's LayerNorm passed those cases on the T4.

## Non-finite outputs where the reference lost the answer too

On `large_magnitude` cases (x, w ≈ 3.7e19 in fp32) LayerNorm's variance overflows in every straightforward fp32 implementation. PyTorch's then returns `b` (rstd = 1/√inf = 0): finite, but with no correct digits. A Welford implementation, like Inductor's, returns NaN instead (`inf * 0` in its first combine). Measured at shape (1, 3), seed 0:

| | output | normwise error |
|---|---|---|
| float64 golden | `[4.04e19, 3.05e19, 3.69e19]` | |
| PyTorch fp32 reference | `[1.49e19, 3.09e19, -2.65e19]` (= b) | 1.57 |
| `torch.compile` / Welford | `[nan, nan, nan]` | |

Both lost the answer. kassay used to fail the candidate that says so, and would have accepted one that returned the same silent garbage as PyTorch.

### The rule

A NaN/inf candidate element, where the golden and the reference are both finite, is **not judged** (counted on the `not judged:` line) only when the reference has no correct digits **on those same elements**:

```
err = max |ref - gold_d| over the candidate's NaN/inf elements

err >= 0.25 * max |gold_d| over those same elements          (no correct digits there)
err >  lost_digits[dtype] * max |gold_d| over the output      (far beyond rounding)
```

where `gold_d` is the golden rounded to the case dtype, and `lost_digits` is 32 ulps in fp32 and the floor in fp16 and bf16 (see "When the reference was lucky"). The candidate's finite elements in the same output are still judged as usual.

These details keep it from hiding bugs. Each one is backed by a test, and two were caught by one:

- **Only the candidate's NaN/inf elements count**, not the whole output. A reference that overflows on one row must not excuse NaNs on rows where it is accurate (`test_nan_where_reference_is_accurate_still_fails`).
- **Measured at those elements' own size, but far beyond rounding.** A first version compared the loss with the whole output's size. Rows that both implementations lost then still failed whenever other rows were larger: compiled RMSNorm dx at (1025, 3), seeds 6-7, where PyTorch's dx is 0 on rows worth 0.11 of the output's size and the compiled one is NaN (`test_nan_on_rows_both_lost_next_to_larger_rows_is_not_judged`). Measuring at the elements' own size alone would excuse NaNs on elements near 0 from cancellation, where every correct implementation has a large relative error. So the error must also exceed `lost_digits` of the output's size, the same line as in "When the reference was lucky" (`test_nan_on_cancellation_element_still_fails`).
- **The golden is rounded to the dtype first.** On `tiny_magnitude`, RMSNorm's true output (~4e-71) underflows fp32, so the reference's 0 is the correctly rounded answer, even though its error against the float64 golden is 1. The planted `rmsnorm_eps_outside_sqrt` returns inf there. A first version of this rule measured against the unrounded golden and excused that inf (4 cases per seed). Where the true answer overflows the dtype, nothing is excused.

Across seeds 0-2 with `--grad`, all 4,950 per-case verdicts on `examples/` are identical before and after this rule (both versions).

What it gives up: a kernel that returns NaN only where PyTorch's own result in that dtype is already garbage. Also, because the worst error over the NaN elements decides, NaNs spread over several rows are excused together when the reference lost at least one of those rows outright, even if it was accurate on the others.

Until 2026-12-29 the guard was 32 ulps in every dtype. In bf16 that is 25% of the output's size, so NaNs on smaller rows that both kernels had lost still failed.

Measured on the `torch.compile` variants of the known-good suite, CPU, 10 seeds: compiled LayerNorm passes 7 of 10 seeds and each compiled RMSNorm 9 of 10. Every remaining failure has at least one row where eager PyTorch is accurate and the compiled kernel returns NaN, reproduced without kassay (`findings/pytorch-inductor-layer_norm-large-input.md`). kassay flags those on purpose, see "Known accuracy losses kassay flags".

## When the reference was lucky

The reference's error on one input is a single sample. When the reference's own algorithm cancels, that error is rounding luck. Example: RMSNorm's dx at N = 1 is computed as a difference of nearly equal terms, even though dx itself is a smooth function of x. The luck varies several-fold between inputs one ulp apart.

Measured on the known-good suite (RMSNorm, hand-written `x / sqrt(...)` vs the reference's `x * rsqrt(...)`, fp32, shape (7, 1), seed 8):

| | reference error | candidate error |
|---|---|---|
| this input | 0.00133 | 0.0056 (4.2x, fails the plain rule) |
| worst of 8 inputs one ulp away | 0.00906 | |

### The rule

Only when an output would fail:

1. Rerun the reference on 8 copies of the inputs, with every float element moved by -1, 0 or +1 ulp in its own dtype (seeded).
2. If the reference's worst error there exceeds **`lost_digits`** (it loses digits nearby), judge the case against that worst error instead of the error on this input.

The report counts such cases on a `badly conditioned:` line, and a failing reason says "on nearby inputs". A reference that only rounds, the normal case, is never affected.

`lost_digits` is `min(32 ulps, floor)` of the dtype:

| dtype | `lost_digits` | ulps |
|---|---|---|
| float32 | 3.8e-6 | 32 |
| float16 | 2e-3 | ~2 |
| bfloat16 | 1.6e-2 | ~2 |

It was 32 ulps in every dtype until 2026-12-29. But kernels compute fp16 and bf16 in fp32 and round once at the end, so digits lost inside show up as only a few ulps of the output. RMSNorm written as `x / sqrt(...)`, dx in fp16, shape (7, 1), seed 2: the candidate's error is 0.0052 and the reference's 0.0010, both already there before the cast to fp16. One ulp away the reference reaches 0.0026: 2.7 fp16 ulps, but about 22,000 fp32 ulps. The old line was 0.031, so the rule never fired. A reference that only rounds is off by about half an ulp, and 4x that is the floor, so the new line can't widen a case because of ordinary rounding.

Measured on CPU on 96,000 fp16 and bf16 gradient cases with N = 1 to 3 (16 correct RMSNorm and LayerNorm kernels) and on 42,000 from 7 planted bugs:

| line | correct cases failed | planted cases still failed |
|---|---|---|
| 32 ulps | 257 | 23,871 |
| **floor (~2 ulps)** | **15** | **23,849** |
| 1 ulp | 6 | 23,780 |

Of the 15 left, 6 fail whatever the line is, because the reference's worst over 8 neighbours is still less than a quarter of the candidate's error. In the other 9 it is between 1 and 2 ulps. On MPS, with a third of the cases, correct kernels went from 65 failures to 5 in 32,000, and planted ones from 7,900 to 7,896.

Still open: hand-written LayerNorm dx on MPS, fp16, (17, 2), seed 15, fails with 0.00223 against 0.002. PyTorch's own CPU LayerNorm has the same 0.00223; on MPS it has 0.00045, and 0.0008 at worst nearby. It is the only false alarm left in 40 seeds of the known-good suite (eager and hand-written, CPU and MPS).

For a problem with its own input distribution (a KernelBench task), every case is another draw of the same inputs, and each rerun is 8 float64 runs on the CPU. There, once 2 cases have failed, later ones are judged by the plain rule alone. The verdict is settled by then; only the count of failing cases can come out higher.

What it gives up: across seeds 0-2 with `--grad`, 3 individual planted-bug cases flipped from fail to pass. Every planted kernel still fails overall. In all three the reference itself was 10% to 63% off, and the old failures were 1.1x to 1.5x over the threshold. That's the same coin flip that produced the false alarms, landing the other way:

- `rmsnorm_eps_outside_sqrt` grad fp32 (3, 1)
- `rmsnorm_low_precision_accumulate` grad bf16 (1, 1)
- `rmsnorm_eps_outside_sqrt` grad fp16 (1, 1)

The lower line for fp16 and bf16 costs 3 more of about 40,300 planted cases over 40 seeds (19 kernels, `--grad`), all in bf16 with the reference itself 2% to 12% off nearby: `rmsnorm_eps_outside_sqrt` (1, 1), `rmsnorm_low_precision_accumulate` (127, 3), and RMSNorm cast to bf16 before the multiply by `w` (1, 1). The first two still fail on every seed. The third is how Llama's RMSNorm casts, and that case was its only failure on seed 39, so it now passes there.

Two earlier triggers were tried and rejected. A 4x spread between the worst neighbour and the case missed a case at 3.9x and is itself noisy. A condition-number estimate didn't fire at all: these outputs are well conditioned, and only the algorithm cancels.

## Subnormal outputs

When the answer is smaller than the dtype's smallest normal number, the dtype's steps are much coarser than eps relative to it. Example: RMSNorm's dx at N = 1 in fp16 is about 3.2e-6, and fp16 steps there are 5.96e-8, about 2% of the value. Measured: the reference rounded to -3.159e-6, a correct candidate to -3.099e-6, exactly one step apart. That was an "error" of 0.0198 against an allowed 0.0039.

The floor is therefore at least **2 steps of the dtype at the size of the answer** (`max |gold|`). For normal numbers that's about 2 eps, below every existing floor, so nothing changes there.

## Known accuracy losses kassay flags

These are correct in exact math but measurably less accurate than PyTorch. kassay reports them as failures on purpose (decision 2026-11-30).

- **Softmax with the max subtracted under autograd** (`x - x.amax(-1, keepdim=True)` without `.detach()`). Softmax doesn't depend on the max, so its true gradient through the max is 0. Autograd sends `-sum(dz)` (0 plus rounding) to the argmax element instead. On fp32 rows of 4097 that's an error of 1.7e-5, 150x PyTorch's. A planted bug produces errors of the same size (1.35e-5), so no tolerance can accept one without the other. Fix: `.detach()` the max, which is exact.
- **RMSNorm with `h + h * w` for `h * (1 + w)`, fp32, w near -1**: the two terms cancel. At w = -0.998 and N = 1 the error is 1.6e-5, against 1.4e-7 for `h * (1 + w)`. Seen on the known-good suite's own `rms_norm_gemma` (hand-written) at seed 35, outside the 10 seeds it is run on (2026-12-29).
- **ReLU² written as `r * r`, dx on MPS for inputs around 1e-37**: MPS flushes subnormals to 0. Autograd adds `r * dy` twice, and each half can be subnormal where PyTorch's `2 * r * dy` isn't, so elements worth 1% to 3% of the output become 0. On CPU the same kernel is right. Hand-written LayerNorm's dx fails the same way once (seed 31, 1% error, right on CPU), though that one hasn't been traced to a product. 6 of 40 seeds, none among the 10 the suite runs (2026-12-29).
- **`torch.compile`d DyT, d(alpha)**: a 256k-term sum where the compiled reduction order gives 1.8e-5, against 5.7e-7 for eager.
- **Matmul with a plain running sum over a very long inner dimension** (Sakana's level 1 task 6, K = 131,072, seen 2026-12-19): 1.1-1.6e-5 in fp32 where PyTorch on a T4 is at 2-3e-6. Correct code, with five correct digits. PyTorch's own CPU matmul on a Mac is at 1.0-1.3e-5 on such inputs, so this verdict depends on how good the reference is on the device. It is the same size as the planted softmax bug above, so the floor stays. The Sakana study counts these apart from wrong answers.
- **`torch.compile`d LayerNorm on CPU, inputs above ~1.8e19**: Inductor's Welford loses the answer once x² overflows fp32 (NaN or 0), where eager is still accurate. Compiled RMSNorm's dx does the same on a row with Σx² just under the fp32 max (`findings/pytorch-inductor-layer_norm-large-input.md`).
- **`torch.compile`d DyT on CUDA, d(gamma) on inputs around 1e-37**: Triton-generated `tanh` returns 0 for subnormal inputs, so terms of the d(gamma) sum vanish (2-7% error). Liger's DyT kernel has the identical error (`findings/liger-dyt-grad-tiny.md`).

## Why compare against the reference's own error

A fixed tolerance per dtype is either too loose for easy ops (elementwise ops are accurate to ~1 ulp) or too tight for hard ones (long reductions, cancellation). The reference's own error adapts to the op, the shape and the input values automatically. The float64 golden keeps the comparison honest: the candidate is measured against the true answer, not against a reference that might share its rounding.

This is also why references must use `kassay.upcast` and not `.float()`. `.float()` would silently turn the float64 golden run into a float32 one.

## Changing a tolerance

Don't, unless you can explain here why the current value rejects a correct implementation. Loosening a tolerance hides bugs. Any change to `slack`, `ERROR_FLOOR` or the metric must:

1. come with the correct implementation it was rejecting (added to `tests/known_good/`), and
2. come with a planted-bug kernel that is still caught afterwards, and
3. be recorded in this file with the reason.

### Change log

- Elementwise to normwise metric: fixed false failures on softmax gradients (example above).
- Outputs where the reference's own error is ≥ 0.25 and the golden is unstable under a 1e-10 input nudge are not judged: fixed a false failure on Liger's LayerNorm gradient at N = 1, found on a T4 on 2026-11-29 (example above). Regression tests: `test_exact_zero_output_with_noisy_golden_is_not_a_failure`, `test_broken_reference_with_meaningful_golden_is_still_judged`, `test_eps_outside_sqrt_large_magnitude_still_caught`, `test_not_judged_does_not_hide_well_conditioned_outputs` and `test_layer_norm_grad_n1_noise_vs_lucky_reference_passes` in `tests/test_check.py`.
- 2026-11-30, from the known-good suite (`tests/known_good/`): judge against the reference's worst error on 1-ulp neighbours when it loses more than 32 ulps there; floor of at least 2 dtype steps at the answer's size (subnormal outputs); `examples/softmax.py` detaches the max. Regression tests: `test_lucky_reference_is_judged_against_neighbours`, `test_neighbours_do_not_widen_well_conditioned_cases`, `test_subnormal_output_one_step_apart_passes`, `test_subnormal_output_several_steps_off_fails` in `tests/test_check.py`, and `test_former_false_positive_stays_fixed` (11 cases) in `tests/known_good/`.
- 2026-11-30, T4 rerun: a golden that doesn't move at all under the nudge also counts as noise (Liger LayerNorm (3, 1), golden `[0, -2**-45, 0]`). Regression test: `test_golden_noise_that_ignores_the_nudge_is_not_judged`. Planted-bug verdicts on seeds 0-2 are unchanged by this.
- 2026-12-03, from the known-good suite: a NaN/inf candidate element is not judged when the reference has no correct digits on those elements either, measured against the golden rounded to the dtype (compiled LayerNorm on large inputs). Regression tests: `test_nan_where_reference_has_no_correct_digits_is_not_judged`, `test_nan_where_reference_is_accurate_still_fails`, `test_finite_elements_next_to_excused_nan_are_still_judged`, `test_layer_norm_nan_on_overflow_passes`, `test_inf_where_answer_underflows_still_fails`, `test_eps_outside_sqrt_tiny_magnitude_forward_still_caught` in `tests/test_check.py`. Planted-bug verdicts on seeds 0-2 are unchanged.
- 2026-12-05, `torch.compile` variants on CPU over 10 seeds: the loss on the NaN elements is measured against their own size (it was the whole output's), and must exceed 32 ulps of the output's size. Fixed compiled RMSNorm dx at (1025, 3), seed 7 (all four RMSNorm variants) and compiled LayerNorm seed 7. Regression tests: `test_nan_on_rows_both_lost_next_to_larger_rows_is_not_judged`, `test_nan_on_cancellation_element_still_fails`. Planted-bug verdicts on seeds 0-2 are unchanged.
- 2026-12-18, Sakana pilot on a T4: no tolerance changed, but outputs that differ between identical runs are no longer a failure by themselves. Correct kernels do that on a GPU: one in the pilot sums with `atomicAdd` (level 2 task 18), another calls the same `conv_transpose3d` as the reference (task 50). Each distinct output is now judged by the pass rule above: all accurate is a warning (`determinism: WARN`), any wrong one a failure. So a kernel no longer fails only for not being repeatable bit for bit. Regression tests: `test_outputs_varying_in_their_last_bits_are_a_warning` and `test_a_run_that_is_wrong_fails_determinism` in `tests/test_check.py`, `test_kernel_wrong_on_some_runs_fails_determinism` in `tests/cheats/`.
- 2026-12-29, RMSNorm gradients at N = 1 in fp16 and bf16: "loses digits" means more than the dtype's floor there (about 2 ulps), not 32 ulps, for the neighbour rule and for NaN/inf where the reference lost the answer too. fp32 is unchanged. Numbers and what it costs are in "When the reference was lucky". The NaN half excuses 18 of 24 overflow failures of correct RMSNorm kernels over 40 seeds, and none of 3,372 planted ones. Regression tests: `test_rmsnorm_division_form_gradient_at_n1`, `test_lucky_reference_in_half_precision`, `test_nan_on_a_row_both_lost_in_bf16_is_not_judged` and, still failing as they should, `test_rmsnorm_casting_twice_still_loses_the_gradient_at_n1` in `tests/test_check.py`; `liger.rms_norm_llama` seed 20 in `tests/known_good/`. Measured on CPU and MPS, not on CUDA.
