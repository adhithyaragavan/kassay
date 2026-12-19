# Sakana archive: both sampled kernels for level 2 task 84 compute a different function

- **Status:** reproduced
- **Library / version:** SakanaAI/AI-CUDA-Engineer-Archive, revision `4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b`, `level_2.parquet` rows 10934 (`fused_gemm_bn_softmax_streams_edit_1`, the fastest "correct" one) and 10998 (`fused_bn_scaling_softmax_shared_memory_edit_1`, the random control). Both have `Correct = True`, `Max_Diff = 0.0`
- **Environment:** Kaggle T4, torch 2.11.0+cu130, CUDA 13.0
- **kassay command:** `study/sakana/sakana.py run` on `study/sakana/pilot_sample.json`
- **Failure kind:** random, timed

## What kassay reported

```
L2:10934 random float32 [(128, 1024)]: error 0.0648 > allowed 1e-05 (reference's own error 1.98e-07)
L2:10998 random float32 [(128, 1024)]: error 0.114 > allowed 1e-05 (reference's own error 1.84e-07)
```

## Standalone repro (torch + the archive only)

`findings/repro/sakana_level2.py` compiles the archive's code as it is. Output (T4, 2026-12-19), shortened. "error/signal" is the error's size over the size of the right output's variation around 1/512:

```
L2:10934, scale as the task draws it (-0.0225)
  PyTorch float32                 max abs error 4.06e-10, error/signal 0.00, allclose(1e-2): True
  kernel as published             max abs error 1.95e-04, error/signal 1.00, allclose(1e-2): True
  the constant 1/512              max abs error 1.96e-04, error/signal 1.00, allclose(1e-2): True
L2:10934, scale = 1
  PyTorch float32                 max abs error 3.04e-08, error/signal 0.00, allclose(1e-2): True
  kernel as published             max abs error 1.09e-01, error/signal 1.00, allclose(1e-2): False
L2:10998, scale as the task draws it (-0.0225)
  kernel as published             max abs error 2.48e-04, error/signal 1.10, allclose(1e-2): True
L2:10998, scale = 1
  kernel as published             max abs error 1.09e-01, error/signal 1.00, allclose(1e-2): False
```

## Root cause

The task is linear, batch norm in training mode, times `scale`, softmax over 512 outputs. Three mistakes, from the source:

1. **Wrong matrix product.** 10934: thread `tid` adds only elements `4*tid` to `4*tid+3` of its 1024-long dot product, and threads from 256 up add none. 10998: reads the `[512, 1024]` weight as if it were `[1024, 512]`.
2. **Running statistics.** Both normalize with `running_mean` and `running_var`; the task normalizes with the batch's own.
3. **Out-of-bounds read.** Both read `scale[0]` to `scale[511]`; `scale` has one element.

With the third one taken away (the same value handed over 512 times), a PyTorch transcription of the first two matches the kernels to 5e-08 (10934) and 5e-07 or better (10998), so nothing else is wrong.

Why it passed: softmax over 512 values is about 0.002 each, and Sakana's task draws `scale` as `randn * 0.02`, which flattens it further. An absolute tolerance of 1e-2 (KernelBench's check at `c6c4ab6`) then accepts anything close to 0.002, including the constant 1/512. KernelBench's own task starts from `scale = 1`, where both kernels fail that same check.

## Triage

1. Reproduces without kassay: **yes** (T4, above).
2. The reference is what was promised: **yes**. It is the row's own `PyTorch_Code_Functional`, which computes KernelBench's task bit for bit given the same weights (`study/sakana/results/refcheck_c6c4ab6.jsonl`).
3. Documented: **the weak check is, these kernels aren't**. Sakana's follow-up paper (robust-kbench, arXiv 2509.14279, Table 2) lists level 2 task 84 as compromised on all five of its criteria, output range included. The archive still marks the kernels correct.
4. Does it matter: **yes** for anyone using the archive's `Correct` column (training data, speedup statistics). Neither kernel computes the layer it is listed as.
5. Already reported: **none found** for these kernels (the dataset's 3 discussions, web search, 2026-12-19). Related: arXiv 2507.02825 says the correctness rate of Sakana's kernels is overestimated by 31%.

## Draft report (not posted)

> **Two kernels for level 2 task 84 marked correct compute something else**
>
> Rows 10934 and 10998 of `level_2.parquet` (84_Gemm_BatchNorm_Scaling_Softmax) have `Correct = True` but use the running statistics instead of the batch's, get the matrix product wrong (10934 sums 4 of 1024 terms per output, 10998 reads the weight with its dimensions swapped), and read `scale[1..511]` of a one-element tensor.
>
> They pass because the outputs are all close to 1/512 and the tolerance is 1e-2: returning 1/512 everywhere passes too. With `scale = 1`, as in KernelBench, both fail the same check (max error 0.11). I know robust-kbench already drops this task; the archive still marks the kernels correct. Script: [link]
