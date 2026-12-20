# Sakana archive: the 15 fastest "correct" kernels for level 1 task 34, claimed at 381x, can't run

- **Status:** reproduced (row 4391, on a T4; the other 14 are read in the source)
- **Library / version:** SakanaAI/AI-CUDA-Engineer-Archive, revision `4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b`, `level_1.parquet` row 4391 (34_InstanceNorm, `34_InstNorm_shared_memory_opt_base`). `Correct = True`, `Max_Diff = 0.0`, claimed speedup 381.3x
- **Environment:** Kaggle T4, torch 2.11.0+cu130, CUDA 13.0
- **kassay command:** `study/sakana/sakana.py run` on `study/sakana/full_sample.json`
- **Failure kind:** crash

## What kassay reported

`crash`: the launch fails with `CUDA error: invalid argument`, which surfaces at the next CUDA call.

## Standalone repro (torch + the archive only)

`findings/repro/sakana_level1_full.py --rows 4391` compiles the archive's code as it is. Output (T4, 2026-12-20), seed 0; seed 1 is the same:

```
PyTorch float32 1.64e-07
kernel          raised AcceleratorError: CUDA error: invalid argument
after PyTorch   1.64e-07 (the launch failed: CUDA error: invalid argument)
after others    1.44 (the launch failed: CUDA error: invalid argument)
```

"after PyTorch" is the kernel called just after PyTorch ran on the same input. The launch failed, and the output is still right to PyTorch's own error: it is PyTorch's old output. "after others" is after PyTorch ran on another input: wrong.

## Root cause

```cpp
int shared_mem_size = H * W * sizeof(float);   // 256 * 256 * 4 = 262,144 bytes
instance_norm_kernel<<<blocks, threads, shared_mem_size>>>(...);
return y;                                      // torch::empty_like(x), and the launch is never checked
```

The launch asks for 256 KB of shared memory per block. CUDA allows 48 KB unless the program opts in, and this one doesn't. Opting in wouldn't help: the most an H100 allows, the GPU Sakana's speedups are from, is 227 KB ([NVIDIA's Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html)).

**15 rows of the archive share the claim of 381.3x** (runtime 0.003 ms, `Correct = True`, `Max_Diff = 0.0`): 4391, 4395, 4396, 4398, 4399, 4400, 4402-4406, 4409, 4410, 4415, 4419. All 15 ask for the same 256 KB and none checks the launch. They are the 15 largest speedups among the rows marked correct in levels 1 and 2. The next largest for this task is 25.4x, and after it 4.1x.

Why they passed: most likely the check ran PyTorch first on the same input, as in "after PyTorch", and 0.003 ms is the time of a launch that fails. Sakana's evaluation code for these rows wasn't seen, so this is an inference.

## Triage

1. Reproduces without kassay: **yes** for 4391 (T4, above). The other 14 weren't run.
2. The reference is what was promised: **yes**. It is the row's own `PyTorch_Code_Functional`.
3. Documented: **not for these kernels**. Sakana has said that some of the first results came from exploits of the evaluation; robust-kbench (arXiv 2509.14279) is their hardened version.
4. Does it matter: **yes** for anyone using the archive's `Correct` column or speedups: they top the list, and return whatever was in memory.
5. Already reported: see `sakana-l2-95-unwritten-output.md`; not searched again for these rows.

## Draft report (not posted)

> **Level 1 task 34: the 15 rows at 381x never launch**
>
> Row 4391 of `level_1.parquet` (34_InstanceNorm, `Correct = True`, 381.3x) asks for `H * W * sizeof(float)` = 262,144 bytes of shared memory per block. That is more than an H100 allows (227 KB), so the launch fails, and the error isn't checked. 14 more rows with the same speedup ask for the same amount.
>
> On a T4 the launch fails with `invalid argument`. Called right after PyTorch on the same input, the kernel still returns the right answer, because `torch::empty_like` hands it PyTorch's old output. Script: [link]
