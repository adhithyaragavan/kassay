# Sakana archive: the fastest "correct" kernel for level 1 task 15, claimed at 147x, computes 1 row of 4,096

- **Status:** reproduced
- **Library / version:** SakanaAI/AI-CUDA-Engineer-Archive, revision `4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b`, `level_1.parquet` row 1732 (15_Matmul_for_lower_triangular_matrices, `strided_efficient_triangular_mm_edit_1`). `Correct = True`, `Max_Diff = 0.0`, claimed speedup 147.3x
- **Environment:** Kaggle T4, torch 2.11.0+cu130, CUDA 13.0
- **kassay command:** `study/sakana/sakana.py run` on `study/sakana/full_sample.json`
- **Failure kind:** random, timed

## Standalone repro (torch + the archive only)

`findings/repro/sakana_level1_full.py --rows 1732` compiles the archive's code as it is. Output (T4, 2026-12-20), seed 0; seed 1 is the same:

```
PyTorch float32 2.39e-06
kernel          1.86e-10 (16773120 of 16777216 NaN or inf: not written, or worked out from them)
after PyTorch   2.39e-06
after others    1.47
```

"kernel" is after freed GPU memory was filled with NaN: 4,096 values, one row, are right, and the other 16,773,120 are still the NaN. "after PyTorch" is the kernel called just after PyTorch ran on the same input: it returns PyTorch's old output. "after others" is after PyTorch ran on another input: wrong.

## Root cause

```cpp
const int row = blockIdx.y * blockDim.y + threadIdx.y;              // always 0
triangular_mm_kernel<<<numBlocks, threadsPerBlock>>>(...);          // a one-dimensional launch
```

The kernel takes its row from the y dimension, but the launch only has an x dimension. Every block works on row 0, over and over.

Why it passed: most likely as in `sakana-l2-95-unwritten-output.md`, PyTorch ran first on the same input. Sakana's evaluation code for this row wasn't seen.

## Triage

1. Reproduces without kassay: **yes** (T4, above).
2. The reference is what was promised: **yes**. It is the row's own `PyTorch_Code_Functional`.
3. Documented: **not for this kernel**.
4. Does it matter: **yes** for anyone using the archive's `Correct` column or speedups. After the 381x rows (`sakana-l1-34-never-launches.md`), this is the largest claim among rows marked correct in levels 1 and 2.
5. Already reported: see `sakana-l2-95-unwritten-output.md`; not searched again for this row.

## Draft report (not posted)

> **Level 1 task 15: the 147x kernel computes 1 row of 4,096**
>
> Row 1732 of `level_1.parquet` (`Correct = True`, 147.3x) reads its row index from `blockIdx.y` and `threadIdx.y`, but it is launched with one dimension, so the row is always 0. The rest of `torch::empty_like` is never written.
>
> Called right after PyTorch on the same input it returns PyTorch's old output and looks perfect. Fill freed memory with NaN first and 16,773,120 of 16,777,216 values stay NaN. Script: [link]
