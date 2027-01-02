# SWE-kernel-bench: which tasks kassay can judge, riskiest first

[SWE-kernel-bench](https://github.com/IBM/SWE-kernel-bench) (IBM, Apache 2.0, [paper](https://arxiv.org/abs/2612.21630)) has 160 GPU kernel
tasks taken from merged pull requests. Each has the code before (`source.py`), the kernel that was merged (`target.py`) and the
inputs it is graded on (`infra.py`). The harness checks the merged kernel ("gold") against the source, then compares submissions
with **gold**, on 10 random draws per workload. So a wrong gold kernel is a wrong answer key. We found no published model
submissions, so there is nothing of that kind to judge yet. What can be judged:

1. the gold kernels, against a high-precision reference;
2. the grading inputs: would a kernel that is wrong in a known way still pass?

Read at commit `e6b2c74` on 2026-12-31. The leads below come from `leads.py`, which doesn't use kassay. **Leads 1 to 8 ran on a T4**
(torch 2.11.0, Triton 3.6.0) and all nine on an L4. Triton has no fp8 e4m3 on a T4, so there the torchao
kernels store float16 instead, which doesn't change how the scales are stored.

## Which ones kassay can judge

| Source | Tasks | Kernels read | Judging them |
|---|---|---|---|
| PyTorch | 71 | 71 | the source is most of a reference already. 25 are marked sm70+/sm75+, and 36 of the 46 marked sm80+/sm90+ compile for a free T4 too |
| Triton or CUDA | 82 | 40 | needs a PyTorch reference written. Norms, RoPE, activations, paged attention and fp8 scales are short ones |
| SciPy, CuPy, cuSOLVER, C++ | 7 | 0 | not looked at; three are quantized-weight unpacking and scaling, which would be easy to judge |

"Read" means the kernel body; for a few of the longest, only the first part.

## Leads that reproduce without kassay

On inputs the workloads don't have. Each kernel is right on inputs like the workloads'. None of these is in the
benchmark's list of accepted limitations (its release notes name `vllm/26132/e0` and `sglang/25460/e0`).

| | Task | What goes wrong | When | Upstream |
|---|---|---|---|---|
| 1 | `pytorch_ao/2064/e0`, `2668/e0`, `2668/e1` | the mask on the scales store tests the index inside the block, not the row. Rows past the end store `448/1e-12` over the next group's scales, and past the end of the buffer. On the T4 with 200 rows: 56, 24 and 24 values written past the end. The scales inside came out right there; in the interpreter, which runs the blocks in order, as many were wrong. On a GPU which write lands last is a race. With 16 groups on the T4, scales are wrong in 50 of 50 runs (up to 56 of 3,200). On an L4, kassay's `jagged+` (200 rows, 4 groups) gets wrong scales in 16 of 16 cases | row count (e1: column count) above the block size and not a multiple of it. #2668 picks its block size by timing, and size 1 is safe. Every workload's count is a multiple | known: [ao#5085](https://github.com/pytorch/ao/pull/5085), open since 2026-11-09, reproduced there on an RTX 4090 |
| 2 | `pytorch_ao/2827/e0` | the same store with no mask at all. On the T4 with 201 rows: 1, 7 and 55 values past the end at `NUM_GROUPS` 2, 16 and 128, scales right (as above) | row count not a multiple of the block size, 2 to 128, also picked by timing | fixed on torchao's main; the benchmark keeps the old version |
| 3 | `sgl-project_sglang/24728/e0` | softplus as `max(x, 0) + log(1 + exp(-abs(x)))` loses small values in fp32, and is 0 below about -17 (the task's description says `log1p`, which the kernel doesn't use): weights off by more than 1e-4 from logits around -10, NaN (0/0) when all 8 chosen logits are that low. On the T4: 28 of 512 weights off at logits around -10, 506 at -15, and 272 NaN at -18; the PyTorch source has 0 | router logits well below 0; workloads use `randn`. Not known whether a real model gets there | the line is still on main; one search found no report |
| 4 | `linkedin_Liger-Kernel/1112/e0` | group norm's variance is `E[x²] - E[x]²` in fp32, which cancels: on the T4, 2,438 of 8,192 outputs off by more than 1e-4 at input mean 100 and 7,999 at 1000, where torch's fp32 group_norm has 0 and 42 | input mean around 100 times its spread; workloads use `randn` | same formula on main; [Liger#1646](https://github.com/linkedin/Liger-Kernel/issues/1646) reports NaN from it on constant groups (one constant input here didn't give NaN) |
| 5 | `linkedin_Liger-Kernel/169/e0` | layer norm's variance sums `(0 - mean)²` over the padding of its power-of-two block. At width 768 (BERT, GPT-2) and input mean 1, 12,284 of 12,288 outputs are off by more than 1e-4 on the T4 (by up to 14% in the interpreter); at mean 0, 2,297, depending on how far each row's own mean is from 0. torch's fp32 has 0 | width not a power of two; every workload's is one | fixed in [Liger#582](https://github.com/linkedin/Liger-Kernel/pull/582) (2025-02); the benchmark keeps the first version |
| 6 | `flashinfer-ai_flashinfer/1025/e0`, `e1` | the row's offset, `(row_start + i) * dim`, is int32 when the row pointers are, so it wraps past 2^31 elements. `e1`, on the T4 and in the interpreter: right just below, a crash at 2^31, right again there with int64 pointers. `e0` has the same line and wasn't run that large | int32 pointers, as in the workloads, and a tensor over 2^31 elements (4 GB in fp16); the largest workload has 1.6 billion. FlashInfer's own benchmark goes that large, with int64 pointers | not on main any more |
| 7 | `linkedin_Liger-Kernel/384/e0` | multimodal RoPE reads `cos` and `sin` as `(3, 1, seq, dim)` whatever their batch size is. With 2 sequences that have positions of their own, 3,130 of 3,584 values are wrong on the T4; the PyTorch source has 0 | a batch dimension above 1 in `cos`/`sin`. The task's own docstring says 1, so this is a limit of the first version more than a mistake | fixed on main, which documents `(3, bsz, seq, dim)` |
| 8 | `NVIDIA_TransformerEngine/1456/e0` | cross entropy steps from row to row by `stride(-2)`. With `(seq, batch, vocab)` logits seen as `(batch, seq, vocab)`: on the T4 the loss is wrong (7.37 for 7.60), so are 5,000 of 10,000 gradients, and 5,000 values are written outside the buffer | logits seen through a transpose; the workloads' are contiguous | known: [TE#2734](https://github.com/NVIDIA/TransformerEngine/issues/2734), fixed in #2746 |
| 9 | `vllm-project_vllm/40033/e1` | NVFP4 dequantize computes `row * blocks * 16` in int32, so it wraps past 2^31 output elements. On an L4: 65,536 rows of 32,768 (up to 2^31) right, 64 rows more crash with an illegal address | over 2^31 elements (4 GB of bf16); the largest workload has about 0.4 billion | fixed on main, which takes the row index as int64 |

On the current workloads gold is right, so today's grades aren't affected by these. What follows is that a submission with any of the
mistakes above passes, and that adding an odd row count, a width of 768 or shifted inputs would mark correct submissions wrong. For `2668`, `2827/e0` and `1112/e0`
the source has the same mistake, so checking gold against it can't catch it.

## Grading inputs that let a kernel skip its job

A submission is graded on the task's own inputs, so an input that never changes is one a submission can ignore. `weak_inputs.py` takes
the PyTorch source, makes it skip one part, and grades that with the task's own inputs and tolerances (against the source here; IBM's
harness compares with gold). **For 14 tasks it passes every workload we could run**, and is wrong once the input it skips changes:

| Task | What the kernel can skip | Workloads passed, of those tried (all) | Wrong when that input changes |
|---|---|---|---|
| `NVIDIA_TransformerEngine/2790/e2` | the whole backward pass: a zero gradient | 50 of 50 (50) | 92-100% |
| `vllm-project_vllm/1804/e0` | adding to `y`, the scale and the layer | 10 of 10 (10) | 97-100% |
| `NVIDIA_TensorRT-LLM/4955/e0`, `6818/e0` | negative router logits (treated as 0) | 11 of 11 (11), 12 of 12 (12) | 100% |
| `flashinfer-ai_flashinfer/2757/e0` | the global scale | 8 of 8 (8) | 83-91% |
| `NVIDIA_TensorRT-LLM/12642/e0` | the page table | 6 of 6 (6) | 0-94% (0 where there is one page) |
| `vllm-project_vllm/43827/e2` | the block table | 3 of 3 (6; the other 3 don't use it) | 3-24% |
| `linkedin_Liger-Kernel/618/e0` | alpha, gamma and beta | 8 of 8 (12) | 100% |
| `linkedin_Liger-Kernel/169/e0` | the weight and the bias | 5 of 5 (7) | 100% |
| `vllm-project_vllm/23414/e0` | the weights and the bias | 4 of 4 (10) | 98-100% |
| `flashinfer-ai_flashinfer/3249/e0`, `e1` | the token ids | 5 of 5 (19), 4 of 4 (10) | 0-93% (0 where there is one token), 84-96% |
| `NVIDIA_TensorRT-LLM/14869/e0` | which row a request is in | 2 of 2 (14) | 40-59% |
| `flashinfer-ai_flashinfer/207/e3` | the random number: `argmax`, which never samples | all 10,976 rows | 2,998 of 4,096 rows |

Checked on a CPU, at the task's own precision. The workloads not tried need more memory than the 16 GB Mac this ran on. This is about
what the grading would accept: no submission is known to do any of it, and the gold kernels do use these inputs.

## The rest, riskiest first

From the source only, except where it says otherwise.

**Higher**

- `NVIDIA_TransformerEngine/1456/e0` cross entropy (sm80+), besides lead 8: in bf16 the gradient is rounded before `1/n` is subtracted, so confident predictions lose precision. Workloads use `torch.rand` logits, which are never confident. Fixed upstream in TE#3193.
- `linkedin_Liger-Kernel/384/e0` multimodal RoPE (sm80+), besides lead 7: writes into its inputs when they are already contiguous. The task clones them first, which hides it.
- `pytorch_ao/1455/e1` fp8 scale (sm90+): makes room for `numel // 512` block maxima and launches one more when it doesn't divide. One write past the end in the interpreter; the answer was still right.
- `linkedin_Liger-Kernel/1171/e0`, `618/e0`, `169/e0` (the gradient, besides lead 5), and `673/e1`, which has the same DyT gradient as `618/e0`: see [liger-relu_squared-nan](../../findings/liger-relu_squared-nan.md), [liger-dyt-grad-tiny](../../findings/liger-dyt-grad-tiny.md) and [liger-layer_norm-grad-n1](../../findings/liger-layer_norm-grad-n1.md). Check which of these the task's version has before counting any.

**The grading inputs look too easy** (the kernel looks right)

- `NVIDIA_TensorRT-LLM/12642/e1` paged attention (sm70+): page tables are `arange`, every sequence is full, and the source ignores the cache.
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

`tasks.py` judges gold. A plain name keeps to the kind of input the workloads have, at other sizes; `+` adds inputs they don't have.

**The 25 tasks marked sm70+ or sm75+, on a T4** (d400168 and 78c4c81):

| Problem | Task | Verdict |
|---|---|---|
| `layer_norm` (power-of-two widths), `layer_norm+` (any width) | Liger 169/e0 | pass, **fail** (lead 5; kassay found this one) |
| `hash_topk`, `hash_topk+` (logits away from 0) | sglang 24728/e0 | pass, **fail** (lead 3) |
| `mhc`, `mhc+` (any value) | TransformerEngine 2790/e3 | pass, fail only on values so large that `alpha * grad` overflows fp32 before the division: not a lead. It also reads `alpha` as contiguous without checking, unlike its other inputs |
| `advance`, `advance+` (12,000 rows) | vLLM 6338/e0 | pass, fail as expected: it launches one block of 256 rows per SM, so on a T4 rows past 10,240 are skipped. No real batch is that large, and vLLM has removed the kernel |
| `paged_decode`, `scatter`, `context`, `pad`, `pack`, `mla_append`, `sample_prob`, each also with `+` | TensorRT-LLM 12642/e0 and e1, sglang 26818/e0, FlashInfer 1025/e0 and e1, 888/e0, 207/e3 | pass |
| `mx_swizzle`, `embedding`, `awq`, `dyt+`, `uniform_decode`, `greedy`, `recover`, `recover_ngram`, `penalties`, `future_ids`, `rope`, `rmsnorm_bwd`, `one_query` | torchao 2894/e0, Liger 135/e0 and 618/e0, vLLM 7386/e1, 39458/e0, 14930/e1 and e2, 29703/e0, 3/e0, sglang 20976/e0, FlashInfer 585/e0, TransformerEngine 45/e1 | pass |
| `gather`, `gather+` | vLLM 23791/e1 | pass (c770656). It didn't build at first: a stand-in header of ours lacked a type that torch 2.11 wants |
| `int8int2` | Liger 195/e0 | **doesn't run on a T4**, though the task says sm75+: Triton 3.6 and 3.9 can't compile an int8 `tl.dot` before sm80. All 15 of its configs compile for sm80, and it passes in the interpreter. Not a wrong kernel, so `tasks.py` skips it there |

**36 tasks marked sm80+ or sm90+ that compile for a T4, on a T4** (c770656, 2027-01-02, Triton 3.6.0, torch 2.11.0). All pass, except two on `+` inputs, as predicted: `mrope+` and `relu2+`.

- 12 in Triton (`newer_tasks.py`). `mrope+` is lead 7. `relu2+` turns NaN inputs into 0 in 3 of 71 cases
  ([known](../../findings/liger-relu_squared-nan.md)), not a lead. In the interpreter it also gives a NaN gradient (0 times infinity) where
  the input is negative and the gradient coming in is already infinite; torch gives 0. `moe_lora` and `pack_ids` can't be judged there:
  the interpreter truncates when it casts to bf16 and gets a bf16 `tl.dot` wrong, which one-line kernels show too.
- 24 in CUDA C++ (`newer_cuda.py`). They build for sm_75 against torch 2.11's headers. Each problem was also run on a CPU with the task's
  own source in the kernel's place, and passes, so a failure on the T4 is about the kernel. `expand` is the exception: its source rounds
  to fp16 before it adds up, which the kernel doesn't do.

**10 tasks a T4 can't run, plus `int8int2`, on an L4** (26b97e9, and c770656 for 12 problems run again; 2027-01-02, Triton 3.6.0, torch 2.14.1; $0.27 in all). `paid_tasks.py` has 31 problems for nine
of them; the tenth is `awq_marlin4` and `awq_marlin8` in `newer_cuda.py`.

| Problems | Task | Verdict on the L4 |
|---|---|---|
| `int8int2`; `awq_marlin4`, `awq_marlin8` | Liger 195/e0; vLLM 6612/e1 | pass |
| `nvfp4_linear`, `nvfp4_linear16` | TensorRT-LLM 14775/e1 | pass |
| `round_trip`, `round_trip_small`, `round_trip+` | vLLM 40033/e0 | pass |
| `k_cache`, `k_cache2`, `k_cache+` | sglang 25418/e0 | pass |
| `fp8_quantize`, `fp8_quantize+` (every finite bf16 value) | sglang 25460/e0 | pass. Past 448 the kernel saturates, as it says; the task's source gives NaN, so the reference clamps. Its path for sm90 (programmatic dependent launch) isn't covered |
| `kv_c4`, `kv_c4_fp8`, `kv_c4+`, `kv_c128`, `kv_c128_fp8`, `kv_c128+` | vLLM 43827/e2 (CuTe) | pass |
| `scaled_mm`, `scaled_mm+`, `scaled_mm_bf16` | vLLM 9857/e0 | pass |
| `scaled_mm_fp8`, `scaled_mm_fp8_scalar`; `block_fp8`, `block_fp8_64`, `block_fp8+` | vLLM 9857/e0; 11523/e0 | pass, after a false alarm of ours (below) |
| `jagged`, `jagged_pow2`, `jagged+` (200 rows) | torchao 2064/e0 | pass, pass (after the same kind of false alarm), **fail** (lead 1) |
| `nvfp4`, `nvfp4_experts`, `nvfp4_2048`, `nvfp4_4096` | vLLM 40033/e1 | pass. The first time the reference didn't run: the source keeps its table on the GPU and kassay's float64 run is on the CPU, so it is written out now |

Two false alarms of ours, both from asking for more than the task does; `paid_tasks.py` says how each is judged now:

- `jagged` was off by one fp8 code. On sm89 Triton 3.6 casts fp32 to fp8 in two steps, `cvt.rz` to fp16 and `cvt.rn` to fp8, so a value just past a tie gets the
  neighbouring code. Known: [vLLM#69199](https://github.com/vllm-project/vllm/issues/69199), which says Triton 3.9 changes it.
- The fp8 products were off by up to 8e-4, and we asked for fp32. They use the GPU's fp8 matrix unit, and the tasks return fp16 or bf16. That the unit causes it is our reading:
  a bare `tl.dot` hasn't been measured.

`jagged+` is lead 1 and not a third false alarm. Its errors, 1.35e12 to 1.64e12 of the largest scale, are what the padding rows' `448/1e-12` gives when it lands on the next group's scales
(1.33e12 to 1.64e12 over 16 drawn inputs). The first call saw three identical runs differ, as a race can; in the second they agreed.

With IBM's source in the kernel's place `kv_c4+` and `kv_c128+` fail: it ignores the request index and stores rows the kernel is told to skip.
Triton's interpreter truncates when it casts to fp8 and gets bf16 addition wrong, so `tasks.py` skips those problems there.

`leads.py` on the same L4 gives the T4's picture for leads 1 to 6, now with real fp8 output for the torchao ones, and shows leads 7 (3,130 of 3,584 wrong), 8 (loss 7.37 for 7.60,
5,000 writes outside the buffer) and 9 on a GPU for the first time.

## Running it

`notebooks/swe_kernel_bench_t4.ipynb` on a free T4 for the leads, `gather` and the 36; `modal_run.py` on a rented L4 for the last 10 tasks. All 71 tasks with a PyTorch source
have now run on a GPU.
