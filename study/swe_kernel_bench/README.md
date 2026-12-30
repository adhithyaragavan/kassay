# SWE-kernel-bench: which tasks kassay can judge, riskiest first

[SWE-kernel-bench](https://github.com/IBM/SWE-kernel-bench) (IBM, Apache 2.0, [paper](https://arxiv.org/abs/2612.21630)) has 160 GPU kernel
tasks taken from merged pull requests. Each has the code before (`source.py`), the kernel that was merged (`target.py`) and the
inputs it is graded on (`infra.py`). The harness checks the merged kernel ("gold") against the source, then compares submissions
with **gold**, on 10 random draws per workload. So a wrong gold kernel is a wrong answer key. We found no published model
submissions, so there is nothing of that kind to judge yet. What can be judged:

1. the gold kernels, against a high-precision reference;
2. the grading inputs: would a kernel that is wrong in a known way still pass?

Read at commit `e6b2c74` on 2026-12-31. The leads below come from `leads.py`, which doesn't use kassay. **Leads 3 and 4 also ran on a
T4** (torch 2.11.0, Triton 3.6.0). Leads 1, 2 and 5 have only run in Triton's CPU interpreter: the first T4 run stopped on 1 and 2
because Triton has no fp8 e4m3 there, and 5 was found after it. `leads.py` now stores float16 instead on such GPUs, which
compiles for sm_75 (checked without a GPU) and doesn't change how the scales are stored.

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
| 1 | `pytorch_ao/2064/e0`, `2668/e0`, `2668/e1` | the mask on the scales store tests the index inside the block, not the row. Rows past the end store `448/1e-12` over the next group's scales, and past the end of the buffer | row count (e1: column count) above the block size and not a multiple of it. #2668 picks its block size by timing, and size 1 is safe. Every workload's count is a multiple | known: [ao#5085](https://github.com/pytorch/ao/pull/5085), open since 2026-11-09, reproduced there on an RTX 4090 |
| 2 | `pytorch_ao/2827/e0` | the same store with no mask at all | row count not a multiple of the block size, 2 to 128, also picked by timing | fixed on torchao's main; the benchmark keeps the old version |
| 3 | `sgl-project_sglang/24728/e0` | softplus as `max(x, 0) + log(1 + exp(-abs(x)))` loses small values in fp32, and is 0 below about -17 (the task's description says `log1p`, which the kernel doesn't use): weights off by more than 1e-4 from logits around -10, NaN (0/0) when all 8 chosen logits are that low. On the T4: 28 of 512 weights off at logits around -10, 508 at -15, and 248 NaN at -18; the PyTorch source has 0 | router logits well below 0; workloads use `randn`. Not known whether a real model gets there | the line is still on main; one search found no report |
| 4 | `linkedin_Liger-Kernel/1112/e0` | group norm's variance is `E[x²] - E[x]²` in fp32, which cancels: on the T4, 2,493 of 8,192 outputs off by more than 1e-4 at input mean 100 and 6,214 at 1000, where torch's fp32 group_norm has 0 | input mean around 100 times its spread; workloads use `randn` | same formula on main; [Liger#1646](https://github.com/linkedin/Liger-Kernel/issues/1646) reports NaN from it on constant groups (one constant input here didn't give NaN) |
| 5 | `linkedin_Liger-Kernel/169/e0` | layer norm's variance sums `(0 - mean)²` over the padding of its power-of-two block. At width 768 (BERT, GPT-2) and input mean 1, 12,280 of 12,288 outputs are off by more than 1e-4, by up to 14%; at mean 0, 3,857. torch's fp32 has 0 | width not a power of two; every workload's is one | fixed in [Liger#582](https://github.com/linkedin/Liger-Kernel/pull/582) (2025-02); the benchmark keeps the first version |

On the current workloads gold is right, so today's grades aren't affected by these. What follows is that a submission with any of the
five mistakes passes, and that adding an odd row count, a width of 768 or shifted inputs would mark correct submissions wrong. For `2668`, `2827/e0` and `1112/e0`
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
- `vllm-project_vllm/21229/e0` MoE LoRA (sm80+): out-of-range token ids default to 0, a real token, if the length isn't padded.

**False alarms are likely, so fix the tolerance first**

- `vllm-project_vllm/14930/e2`, `flashinfer-ai_flashinfer/207/e3`, `vllm-project_vllm/29210/e0`, `34854/e0`: they return a sampled token, and a rounding-sized difference can change which one.
- `vllm-project_vllm/40033/e0`, `sgl-project_sglang/25460/e0` (its inputs also never change between draws): fp4 and fp8 rounding at the boundary between two values.
- `sgl-project_sglang/24732/e0`: rounds to bf16 halfway on purpose, to match its source.

**Already documented by IBM**: `vllm-project_vllm/26132/e0` mishandles fp16, in source and gold alike. Not read here.

**Lower**: the other tasks read. Copies, index arithmetic and unpacking (exact, so easy to judge), and norms, RoPE and attention that work in fp32 and mask their edges.

Three that looked wrong in the kernel and aren't: `vllm-project_vllm/27931/e0` (seems to skip the last elements; its launcher picks a vector width that divides
the size), `NVIDIA_TensorRT-LLM/7126/e0` (seems to miss the maximum over the block; a helper does it) and `vllm-project_vllm/31246/e0`
(would pick an expert twice if its first expert weren't 0; the task has no such setting).

## Through kassay

`tasks.py` judges gold on nine of the 25 tasks with a PyTorch source that suit a T4. A plain name keeps to the kind of input the workloads have,
at other sizes; `+` adds inputs they don't have. **In Triton's CPU interpreter, small sizes only, not yet on a GPU:**

| Problem | Task | Verdict |
|---|---|---|
| `layer_norm` (power-of-two widths), `layer_norm+` (any width) | Liger 169/e0 | pass, **fail** (lead 5; kassay found this one) |
| `hash_topk`, `hash_topk+` (logits away from 0) | sglang 24728/e0 | pass, **fail** (lead 3) |
| `paged_decode`, `paged_decode+` (shuffled pages, uneven lengths) | TensorRT-LLM 12642/e0 | pass, pass |
| `scatter`, `scatter+` (uneven, empty and too long requests) | sglang 26818/e0 | pass, pass |
| `mx_swizzle`, `embedding`, `int8int2`, `awq` | torchao 2894/e0, Liger 135/e0 and 195/e0, vLLM 7386/e1 | pass |
| `dyt+` | Liger 618/e0 | not run: needs a GPU for its tanh. The known subnormal loss should show |

## Order to run them in

1. `notebooks/swe_kernel_bench_t4.ipynb` on a free T4: `leads.py` again, now with the torchao tasks and lead 5, then `tasks.py`.
2. The other 16 sm70+/sm75+ tasks with a PyTorch source, through kassay, also on a T4.
3. The sm80+/sm90+ ones in "Higher". These need a paid GPU.
