# liger: layer_norm dx "error 1e8" when the normalized dim is 1

- **Status:** kassay-bug
- **Library / version:** liger-kernel 0.8.5
- **Environment:** Colab T4 (sm 7.5), torch 2.14.1+cu130, triton 3.8.0, liger-kernel 0.8.5
- **kassay command:** `kassay run audit/liger.py --grad --dtypes float32,float16`
- **Failure kind:** grad/edge_size, grad/random

## What kassay reported

```
x grad/edge_size: 2 failing
    edge_size float32 [(4097, 1), (1,), (1,)]: grad output[0] error 2.34e+08 > allowed 4 (reference's own error 1)
    edge_size float32 [(3, 1), (1,), (1,)]: grad output[0] error 1.79e+09 > allowed 4 (reference's own error 1)
x grad/random: 1 failing
    random float32 [(64, 1), (1,), (1,)]: grad output[0] error 2.5e+08 > allowed 4 (reference's own error 1)
```

## Why this is kassay's fault

With N = 1, `x - mean(x)` is identically 0, so the output is `b` and **dx is exactly 0**. Any finite-precision implementation returns rounding noise instead:

| B    | float64 "golden" max \|dx\| | PyTorch fp32 CPU max \|dx\| |
|------|-------------------------|---------------------------|
| 64   | 4.5e-13                 | 2.4e-4                    |
| 4097 | 2.3e-13                 | 1.2e-4                    |

(`F.layer_norm`, eps=1e-6, so rstd = 1000 and fp32 noise is about eps_fp32 * rstd * |dy| ≈ 1e-4.)

kassay's error is `max|cand - gold| / max|gold|`. Here `max|gold|` is float64 rounding noise, so dividing by it turns Liger's ~1e-4 of fp32 noise into "2e8". PyTorch on CUDA happened to return 0 (reference error exactly 1), so the 4x slack gave no room. PyTorch's own CPU fp32 gradient would fail the same check. This is a false positive.

Note: when the reference's own normwise error is ≥ 0.25, the pass threshold is already ≥ 100% error, so kassay can't judge this output in this dtype either way.

## Triage

1. Reproduces without kassay: n/a. The candidate output is plain rounding noise around an exact zero.
2. Reference: correct (`F.layer_norm`).
3-5. n/a.

## Fix

Fixed in kassay: outputs whose golden is rounding noise are "not judged" (docs/tolerance.md, "Outputs kassay can't judge").

- T4 rerun on 2026-11-30: 5 such cases were not judged as intended. One, (3, 1) on seed 0, still failed. Its golden was `[0, -2**-45, 0]`, a single rounding step that the 1e-10 nudge left unchanged, so it looked stable.
- Now a golden that doesn't move at all also counts as noise (`test_golden_noise_that_ignores_the_nudge_is_not_judged`, built from that case's exact values).
- Needs one more T4 run of the Liger audit to confirm.
