# Sakana archive: level 2 task 21 kernels lose accuracy when the group variance is small

- **Status:** reproduced
- **Library / version:** SakanaAI/AI-CUDA-Engineer-Archive, revision `4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b`, `level_2.parquet` rows 3533 (`shared_memory_coalesced_access_kernel_base`, the fastest "correct" one) and 3512 (`fused_elem_groupnorm_min_sync_base_base`, the random control). Both have `Correct = True`, `Max_Diff` 0.005 and 0.008
- **Environment:** Kaggle T4, torch 2.11.0+cu130, CUDA 13.0
- **kassay command:** `study/sakana/sakana.py run` on `study/sakana/pilot_sample.json`
- **Failure kind:** random, timed

## What kassay reported

```
L2:3533 random float32 [(128, 3, 32, 32)]: error 0.0012 > allowed 3.46e-05 (reference's own error 8.64e-06 on nearby inputs)
L2:3512 random float32 [(128, 3, 32, 32)]: error 0.00123 > allowed 3.55e-05 (reference's own error 8.88e-06 on nearby inputs)
```

## Standalone repro (torch + the archive only)

`findings/repro/sakana_level2.py`, against PyTorch in float64 (T4, 2026-12-19). The two kernels give the same numbers:

| seed | PyTorch float32, relative error | kernel, relative error | kernel, max abs error | ratio |
|---|---|---|---|---|
| 0 | 1.56e-05 | 6.20e-04 | 8.67e-03 | 40x |
| 1 | 1.88e-05 | 7.75e-04 | 7.40e-03 | 41x |
| 2 | 1.88e-05 | 8.20e-04 | 6.88e-03 | 44x |

## Root cause

Both compute the group's variance as `E[v^2] - E[v]^2` in float32. `v` is a sigmoid output near 0.5 that barely varies, because Sakana's task draws `scale` as `randn * 0.02`: two nearly equal numbers are subtracted and few correct digits are left. The same formula in PyTorch float32 gives the same size of error (6.5e-04 to 8.7e-04); in float64 it is right to 1e-12, so the formula is right and the precision isn't.

## Triage

1. Reproduces without kassay: **yes** (T4, above).
2. The reference is what was promised: **yes**, the row's own `PyTorch_Code_Functional`, KernelBench's task given the same weights.
3. Documented: **no**.
4. Does it matter: **a little**. It is an accuracy loss, not a wrong function, and it passes KernelBench's 1e-2 tolerance. At KernelBench's own weights (`scale = randn`, 50 times larger) the formula is fine: 1x to 2x PyTorch's error over 3 seeds (the formula in PyTorch on a CPU, not the kernel). It shows up when a group is nearly constant.
5. Already reported: **none found** (the dataset's discussions, web search, 2026-12-19).

Don't count it with the wrong kernels: report it as "less accurate than PyTorch", apart from failures like task 84.
