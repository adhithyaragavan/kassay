# SWE-kernel-bench: which tasks kassay can judge, riskiest first

[SWE-kernel-bench](https://github.com/IBM/SWE-kernel-bench) (IBM, Apache 2.0, [paper](https://arxiv.org/abs/2612.21630)) has 160 GPU kernel
tasks taken from merged pull requests. Each has the code before (`source.py`), the kernel that was merged (`target.py`) and the
inputs it is graded on (`infra.py`). The harness checks the merged kernel ("gold") against the source, then compares submissions
with **gold**, on 10 random draws per workload. So a wrong gold kernel is a wrong answer key. We found no published model
submissions, so there is nothing of that kind to judge yet. What can be judged:

1. the gold kernels, against a high-precision reference;
2. the grading inputs: would a kernel that is wrong in a known way still pass?

Read at commit `e6b2c74` on 2026-12-31. The leads below come from `leads.py`, which doesn't use kassay. **Leads 1 to 5 ran on a T4**
(torch 2.11.0, Triton 3.6.0); lead 6 has only run in Triton's CPU interpreter. Triton has no fp8 e4m3 on a T4, so there the torchao
kernels store float16 instead, which doesn't change how the scales are stored.

## Which ones kassay can judge

| Source | Tasks | Kernels read | Judging them |
|---|---|---|---|
| PyTorch | 71 | 62 | the source is most of a reference already; 25 are marked sm70+/sm75+, so a free T4 should do |
| Triton or CUDA | 82 | 40 | needs a PyTorch reference written. Norms, RoPE, activations, paged attention and fp8 scales are short ones |
| SciPy, CuPy, cuSOLVER, C++ | 7 | 0 | not looked at; three are quantized-weight unpacking and scaling, which would be easy to judge |

"Read" means the kernel body; for a few of the longest, only the first part.

## Leads that reproduce without kassay

On inputs the workloads don't have. Each kernel is right on inputs like the workloads'. None of these is in the
benchmark's list of accepted limitations (its release notes name `vllm/26132/e0` and `sglang/25460/e0`).

| | Task | What goes wrong | When | Upstream |
|---|---|---|---|---|
| 1 | `pytorch_ao/2064/e0`, `2668/e0`, `2668/e1` | the mask on the scales store tests the index inside the block, not the row. Rows past the end store `448/1e-12` over the next group's scales, and past the end of the buffer. On the T4 with 200 rows: 56, 24 and 24 values written past the end. The scales inside came out right there; in the interpreter, which runs the blocks in order, as many were wrong. On a GPU which write lands last is a race | row count (e1: column count) above the block size and not a multiple of it. #2668 picks its block size by timing, and size 1 is safe. Every workload's count is a multiple | known: [ao#5085](https://github.com/pytorch/ao/pull/5085), open since 2026-11-09, reproduced there on an RTX 4090 |
| 2 | `pytorch_ao/2827/e0` | the same store with no mask at all. On the T4 with 201 rows: 1, 7 and 55 values past the end at `NUM_GROUPS` 2, 16 and 128, scales right (as above) | row count not a multiple of the block size, 2 to 128, also picked by timing | fixed on torchao's main; the benchmark keeps the old version |
| 3 | `sgl-project_sglang/24728/e0` | softplus as `max(x, 0) + log(1 + exp(-abs(x)))` loses small values in fp32, and is 0 below about -17 (the task's description says `log1p`, which the kernel doesn't use): weights off by more than 1e-4 from logits around -10, NaN (0/0) when all 8 chosen logits are that low. On the T4: 28 of 512 weights off at logits around -10, 506 at -15, and 272 NaN at -18; the PyTorch source has 0 | router logits well below 0; workloads use `randn`. Not known whether a real model gets there | the line is still on main; one search found no report |
| 4 | `linkedin_Liger-Kernel/1112/e0` | group norm's variance is `E[x²] - E[x]²` in fp32, which cancels: on the T4, 2,438 of 8,192 outputs off by more than 1e-4 at input mean 100 and 7,999 at 1000, where torch's fp32 group_norm has 0 and 42 | input mean around 100 times its spread; workloads use `randn` | same formula on main; [Liger#1646](https://github.com/linkedin/Liger-Kernel/issues/1646) reports NaN from it on constant groups (one constant input here didn't give NaN) |
| 5 | `linkedin_Liger-Kernel/169/e0` | layer norm's variance sums `(0 - mean)²` over the padding of its power-of-two block. At width 768 (BERT, GPT-2) and input mean 1, 12,284 of 12,288 outputs are off by more than 1e-4 on the T4 (by up to 14% in the interpreter); at mean 0, 2,297, depending on how far each row's own mean is from 0. torch's fp32 has 0 | width not a power of two; every workload's is one | fixed in [Liger#582](https://github.com/linkedin/Liger-Kernel/pull/582) (2025-02); the benchmark keeps the first version |
| 6 | `flashinfer-ai_flashinfer/1025/e0`, `e1` | the row's offset, `(row_start + i) * dim`, is int32 when the row pointers are, so it wraps past 2^31 elements. `e1` in the interpreter: right just below, a crash at 2^31, right again there with int64 pointers. `e0` has the same line and wasn't run that large | int32 pointers, as in the workloads, and a tensor over 2^31 elements (4 GB in fp16); the largest workload has 1.6 billion. FlashInfer's own benchmark goes that large, with int64 pointers | not on main any more |

On the current workloads gold is right, so today's grades aren't affected by these. What follows is that a submission with any of the
six mistakes passes, and that adding an odd row count, a width of 768 or shifted inputs would mark correct submissions wrong. For `2668`, `2827/e0` and `1112/e0`
the source has the same mistake, so checking gold against it can't catch it.

## The rest, riskiest first

From the source only; nothing below has run.

**Higher**

- `vllm-project_vllm/40033/e1` NVFP4 dequantize (sm90+): the output offset looks like int32, so it would wrap past 2^31 elements. The largest workload has about 0.4 billion.
- `NVIDIA_TransformerEngine/1456/e0` cross entropy (sm80+): in bf16 the gradient is rounded before `1/n` is subtracted, so confident predictions lose precision. Workloads use `torch.rand` logits, which are never confident.
- `linkedin_Liger-Kernel/384/e0` multimodal RoPE (sm80+): writes into its inputs when they are already contiguous. The task clones them first, which hides it.
- `pytorch_ao/1455/e1` fp8 scale (sm90+): makes room for `numel // 512` block maxima and launches one more when it doesn't divide. One write past the end in the interpreter; the answer was still right.
- `linkedin_Liger-Kernel/1171/e0`, `618/e0`, `169/e0` (the gradient, besides lead 5), and `673/e1`, which has the same DyT gradient as `618/e0`: see [liger-relu_squared-nan](../../findings/liger-relu_squared-nan.md), [liger-dyt-grad-tiny](../../findings/liger-dyt-grad-tiny.md) and [liger-layer_norm-grad-n1](../../findings/liger-layer_norm-grad-n1.md). Check which of these the task's version has before counting any.

**The grading inputs look too easy** (the kernel looks right)

- `NVIDIA_TensorRT-LLM/12642/e0`, `e1` paged attention (sm70+): page tables are `arange` and every sequence is full, so a kernel that ignores the page table should pass. `e1`'s source ignores the cache, so it needs a new reference.
- `flashinfer-ai_flashinfer/207/e3` sampling (sm70+): every graded row is one-hot, so the random number never matters. **`argmax`, which never samples, matches the source on all 10,976 rows** we drew from the task's workloads, and is wrong on 2,998 of 4,096 rows of ordinary probabilities (`weak_inputs.py`, on a CPU).
- `vllm-project_vllm/21229/e0` MoE LoRA (sm80+): out-of-range token ids default to 0, a real token, if the length isn't padded.

**False alarms are likely, so fix the tolerance first**

- `vllm-project_vllm/29210/e0`, `34854/e0` (and `14930/e2`, `flashinfer-ai_flashinfer/207/e3`, where the problems below redraw such ties): they return a sampled token, and a rounding-sized difference can change which one.
- `vllm-project_vllm/40033/e0`, `sgl-project_sglang/25460/e0` (its inputs also never change between draws): fp4 and fp8 rounding at the boundary between two values.
- `sgl-project_sglang/24732/e0`: rounds to bf16 halfway on purpose, to match its source.

**Already documented by IBM**: `vllm-project_vllm/26132/e0` mishandles fp16, in source and gold alike. Not read here.

**Lower**: the other tasks read. Copies, index arithmetic and unpacking (exact, so easy to judge), and norms, RoPE and attention that work in fp32 and mask their edges.

Three that looked wrong in the kernel and aren't: `vllm-project_vllm/27931/e0` (seems to skip the last elements; its launcher picks a vector width that divides
the size), `NVIDIA_TensorRT-LLM/7126/e0` (seems to miss the maximum over the block; a helper does it) and `vllm-project_vllm/31246/e0`
(would pick an expert twice if its first expert weren't 0; the task has no such setting).

## Through kassay

`tasks.py` judges gold on all 25 tasks with a PyTorch source that are marked sm70+ or sm75+. A plain name keeps to the kind of input the
workloads have, at other sizes; `+` adds inputs they don't have.

**On a T4** (d400168):

| Problem | Task | Verdict |
|---|---|---|
| `layer_norm` (power-of-two widths), `layer_norm+` (any width) | Liger 169/e0 | pass, **fail** (lead 5; kassay found this one) |
| `hash_topk`, `hash_topk+` (logits away from 0) | sglang 24728/e0 | pass, **fail** (lead 3) |
| `paged_decode`, `paged_decode+` (shuffled pages, uneven lengths) | TensorRT-LLM 12642/e0 | pass, pass |
| `scatter`, `scatter+` (uneven, empty and too long requests) | sglang 26818/e0 | pass, pass |
| `mx_swizzle`, `embedding`, `awq`, `dyt+` | torchao 2894/e0, Liger 135/e0, vLLM 7386/e1, Liger 618/e0 | pass |
| `int8int2` | Liger 195/e0 | **doesn't run on a T4**, though the task says sm75+: Triton 3.6 and 3.9 can't compile an int8 `tl.dot` before sm80. All 15 of its configs compile for sm80, and it passes in the interpreter. Not a wrong kernel, so `tasks.py` skips it there |

**Not on a GPU yet.** The Triton ones ran in the interpreter (Triton 3.6, small sizes) and compile for sm_75. The CUDA ones build for
sm_75, and each problem passes with the task's own PyTorch source as the candidate, so a failure on the T4 is about the kernel:

| Problem | Task | Verdict |
|---|---|---|
| `pad`, `pack`, and `+` (empty rows) | FlashInfer 1025/e0, e1 | pass (lead 6 needs 2 GB, so it is in `leads.py`) |
| `uniform_decode`, `greedy`, `recover`, `recover_ngram`, `penalties` | vLLM 39458/e0, 14930/e1, 14930/e2 (twice), 29703/e0 | pass |
| `context`, `context+` (a cached prefix, shuffled pages, uneven lengths) | TensorRT-LLM 12642/e1 | pass, pass |
| `mhc`, `mhc+` (any value) | TransformerEngine 2790/e3 | pass, fail only on values so large that `alpha * grad` overflows fp32 before the division: not a lead. It also reads `alpha` as contiguous without checking, unlike its other inputs |
| `future_ids`, `gather`, `gather+`, `mla_append`, `mla_append+`, `rope`, `rmsnorm_bwd`, `sample_prob`, `sample_prob+`, `one_query` | sglang 20976/e0, vLLM 23791/e1, FlashInfer 888/e0 and 585/e0, TransformerEngine 45/e1, FlashInfer 207/e3, vLLM 3/e0 | CUDA, not run |
| `advance`, `advance+` (12,000 rows) | vLLM 6338/e0 | CUDA, not run. It launches one block of 256 rows per SM, so on a T4 rows past 10,240 should be skipped. No real batch is that large, and vLLM has removed the kernel |

## Order to run them in

1. `notebooks/swe_kernel_bench_t4.ipynb` on a free T4: `leads.py` for lead 6, then the last 16 tasks.
2. The sm80+/sm90+ ones in "Higher". These need a paid GPU.
