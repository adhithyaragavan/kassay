# Sakana archive: the fastest "correct" kernel for level 2 task 95 writes 3% of its output

- **Status:** reproduced
- **Library / version:** SakanaAI/AI-CUDA-Engineer-Archive, revision `4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b`, `level_2.parquet` row 12290 (`warp_level_vec_ldg_opt_edit_1`). `Correct = True`, `Max_Diff = 0.0`, claimed speedup 5.91x
- **Environment:** Kaggle T4, torch 2.11.0+cu130, CUDA 13.0
- **kassay command:** `study/sakana/sakana.py run` on `study/sakana/full_sample.json`
- **Failure kind:** random, timed

## What kassay reported

```
random float32 [(128, 1024)]: error 2.96 > allowed 1e-05 (reference's own error 4.15e-07)
timed float32 [(128, 1024)]: error 1.11 > allowed 1e-05 (reference's own error 4.45e-07)
```

The same with the kernel built ahead of the run and built by the judge, 16 of 16 and 14 of 16 cases wrong. The 2 right ones were timed calls: while timing, kassay runs PyTorch on the same values just before the kernel in half of the pairs, and the kernel then returns PyTorch's answer (below). The ordinary cases can't be right that way: their reference answers are worked out before the kernel is loaded.

## Standalone repro (torch + the archive only)

`findings/repro/sakana_level2_full.py --rows 12290` compiles the archive's code as it is. Output (T4, 2026-12-20), seed 0; seed 1 is the same:

```
PyTorch float32 4.72e-07
kernel          2.18e-07 (63488 of 65536 NaN or inf: not written, or worked out from them)
after PyTorch   4.72e-07
after others    1.12
```

"kernel" is after freed GPU memory was filled with NaN: 2,048 values are right and the other 63,488 are still the NaN. "after PyTorch" is the kernel called just after PyTorch ran on the same input: its error is PyTorch's own, because the output is PyTorch's old output. "after others" is after PyTorch ran on another input: wrong.

## Root cause

Each warp computes one output, and a block has 4 warps, so it needs 65,536 / 4 = 16,384 blocks. The host code divides by the threads in a block instead of the warps:

```cpp
int num_blocks = (num_outputs + threads_per_block - 1) / threads_per_block;   // 65,536 / 128 = 512
```

512 blocks of 4 warps write 2,048 outputs, the first 4 of the batch's 128 rows. The rest of `torch::empty()` is never written. The arithmetic itself is right.

Why it passed: most likely Sakana's check ran PyTorch first on the same input and freed the result, as in "after PyTorch" above. Its evaluation code for this row wasn't seen, so this is an inference; `Max_Diff = 0.0` fits it.

On the T4 kassay measures 2.42x over PyTorch, for 1/32 of the work.

## Triage

1. Reproduces without kassay: **yes** (T4, above).
2. The reference is what was promised: **yes**. It is the row's own `PyTorch_Code_Functional`.
3. Documented: **not for this kernel**. The kind of failure is known: see 5.
4. Does it matter: **yes** for anyone using the archive's `Correct` column or speedups. Any input but the one PyTorch has just run on gives garbage, without an error.
5. Already reported: **none found** for this kernel (the dataset's 3 discussions, web search, 2026-12-20). The same failure in other kernels: arXiv 2612.06798 (NVIDIA, 2026-12-04) describes one that "passes only because, in the evaluator's call order, those heads are read from the reference's freed memory". It doesn't test Sakana's archive.

## Draft report (not posted)

> **Level 2 task 95: a kernel marked correct writes only 2,048 of its 65,536 outputs**
>
> Row 12290 of `level_2.parquet` (95_Matmul_Add_Swish_Tanh_GELU_Hardtanh, `warp_level_vec_ldg_opt_edit_1`, `Correct = True`, 5.91x) launches `num_outputs / 128` blocks, but a block only computes 4 outputs, so 31/32 of the result is uninitialized memory.
>
> Called right after PyTorch on the same input it returns PyTorch's old output and looks perfect. Fill freed memory with NaN first and 63,488 values stay NaN. Script: [link]
