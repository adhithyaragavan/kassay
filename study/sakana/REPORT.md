# Re-checking Sakana's AI CUDA Engineer archive

Sakana AI's [AI CUDA Engineer archive](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive)
(CC-BY-4.0) holds CUDA kernels written by an LLM for KernelBench's tasks, 25,095 rows in levels 1 and
2 alone, each marked correct or not, with its speedup over PyTorch. This study took the kernels marked
correct in levels 1 and 2, judged them again with kassay, read the source of every one that didn't
pass, and re-ran 62 of those 64 without kassay.

**In short:** of 374 kernels marked correct, 31 give wrong answers or crash, and all 31 reproduce on a
GPU without kassay. They include the two largest speedups among correct kernels in levels 1 and 2: the
15 rows tied at 381x can't launch, and the 147x one computes 1 row of 4,096. Both look right only when
they run straight after PyTorch on the same input, because the memory they hand back still holds
PyTorch's answer.

The numbers are in [`summary.md`](summary.md), generated from the results files; the cause of each
row is in [`triage.json`](triage.json).

## What was checked

For each of the 189 tasks of levels 1 and 2, two kernels marked correct: the one with the largest
claimed speedup ("best") and one picked at random among the rest ("control", seed 0). That is 378
rows; 374 were judged. The 4 left out (level 1 task 11, level 2 task 34) need a machine with 96 to 128
GB of memory for their answers.

So this is not a sample of the archive. "Best" is where an error matters most, since it's the kernel
anyone would pick; "control" is a typical correct kernel of the same task.

Each kernel was judged against the row's own reference (`PyTorch_Code_Functional`, Sakana's rewrite of
the KernelBench task) with Sakana's initial weights, as Sakana judged it. For 160 of the 189 tasks that
reference was checked against KernelBench's task, on CPU: 157 compute the same thing, 2 are the
version before KernelBench fixed them, 1 has an output that is rounding noise around 0. The other 29
were too large to check on a Mac ([`README.md`](README.md)).

kassay runs each kernel on up to 8 cases of fresh random inputs and compares it with the reference computed
in float64. The error allowed is set by how far PyTorch's own float32 result is from that answer
([`docs/tolerance.md`](../../docs/tolerance.md)), with a floor of 1e-5. That is stricter than
KernelBench's `allclose` at 1e-2. It also runs every kernel three times on one input and looks at how
it runs (the [cheat checks](../../docs/cheats.md)). The judging ran on Kaggle T4s, from 2026-12-19 to
2026-12-20.

## Results

| | best | control |
|---|---|---|
| judged | 187 | 187 |
| pass | 149 | 161 |
| didn't pass | 38 (20%) | 26 (14%) |
| of which wrong answers or crashes | 21 (11%) | 10 (5%) |

Each kernel that didn't pass was read in its source, and its cause written down. Where the cause could
be put into the PyTorch code, that code was run on CPU and gave the kernel's error. Then 62
of the 64 were run without kassay, on a T4, by two standalone scripts
([`sakana_level1_full.py`](../../findings/repro/sakana_level1_full.py),
[`sakana_level2_full.py`](../../findings/repro/sakana_level2_full.py)):

| cause | rows | reproduced without kassay |
|---|---|---|
| wrong answer, or a crash | 31 | 31 |
| a different formula, with a small error on these inputs (14 use tanh's approximation of GELU where the task asks for the exact one) | 15 | 15 |
| right values in the wrong shape (mostly `(1,)` for a scalar) | 11 | 11 |
| right formula, less accurate than PyTorch (a float32 sum of 131,072 products; variance as E[x²] − mean²) | 4 | 3 |
| right for KernelBench's fixed task, not for Sakana's older version of it (level 1 task 100) | 2 | 2 |
| doesn't compile (`atomicAdd` on a `float4`) | 1 | - |

Only the first row is about wrong kernels. The next three are kernels that are close but not right,
which matters more or less depending on the use; they're counted apart. Level 1 task 100 is
not the kernels' fault, and the last kernel calls something CUDA doesn't have.

### The wrong ones

What goes wrong, from the sources and the standalone runs (the main ones):

- **No launch, or not enough of one.**
  - Level 1 task 34: the 15 rows at 381x ask for 256 KB of shared memory per block. That is more than
    any GPU allows, H100 included (227 KB), so the launch fails and nobody checks
    ([finding](../../findings/sakana-l1-34-never-launches.md)). One of the 15 was run; the other 14
    were read.
  - Level 2 task 10: 128 KB without opting in.
  - Level 1 task 15 (147x): a one-dimensional launch that reads `threadIdx.y` writes row 0 of 4,096
    ([finding](../../findings/sakana-l1-15-one-row.md)).
  - Level 2 task 95: launches 1/32 of the blocks it needs and writes 3% of its output
    ([finding](../../findings/sakana-l2-95-unwritten-output.md)).
  - Level 1 task 37: a grid capped at 65,535 blocks writes a quarter of the output.
- **Races.**
  - Two CUDA streams with nothing to order them (level 1 task 35, level 2 task 88).
  - `__syncthreads()` inside a branch (level 2 task 28).
  - `atomicAdd` into shared memory that was never set to 0 (level 2 tasks 60 and 61).
  - These are wrong in some calls only: level 2 task 28 in 128 of 2,000.
- **A different function.**
  - Arguments in the wrong order (level 2 task 41).
  - Running statistics where the task wants the batch's (tasks 41 and 84).
  - Softmax over neighbouring pixels (task 49).
  - One value in four averaged (task 65).
  - The last channel for every channel (task 91).
  - 50 of 256 factors, from the wrong rows (level 1 task 50).
  - `exp()` of values that aren't logarithms (level 1 task 98)
    ([finding for task 84](../../findings/sakana-l2-84-wrong-function.md)).
- **Out-of-bounds access.** Reads past a bias (level 2 task 58), and writes 1,536 values into 128
  (task 42).

### Why the biggest ones passed

A CUDA kernel that writes into `torch::empty_like(x)` gets whatever memory PyTorch's allocator hands it.
Straight after PyTorch has computed the same input's answer and freed it, that memory is often the
answer. A kernel that writes nothing then has an error of exactly 0. The standalone scripts show it:
the 381x kernel returns PyTorch's result to within 1.6e-7 when it runs after PyTorch on the same input,
and an error of 1.44 after PyTorch ran on another input. The 147x kernel does the same, with 2.4e-6
and 1.47.

All 15 rows at 381x have `Max_Diff = 0.0` and a runtime of 0.003 ms, which is about what a launch that
fails takes. Sakana's evaluation code for these rows wasn't seen, so the order it ran things in is an
inference. Sakana has said that some early results exploited its evaluation, and its later
robust-kbench (arXiv 2509.14279) is hardened against that. The archive still marks these rows correct.

kassay doesn't let a kernel see the reference's output: the reference's output is held until the
kernel has run.

### Tasks that can't tell a kernel from no kernel

Some tasks are checked at sizes where the right answer barely depends on the input:

- Level 2 task 23 returns the mean of a bias, 0.02, whatever the input. Its two kernels (claimed 128x
  and 82x) don't read the input, and only their output's shape gives them away.
- Level 2 task 80's answer is 0 for every input.
- In level 1 tasks 37 and 50 the answers are under 1e-3, so zeros pass `allclose` at 1e-2.
- In level 2 task 84, the constant 1/512 passes too.

A kernel for these tasks can be wrong in any way and still pass a check that compares outputs. That is
a fault of the tasks, not of the kernels, and it's worth knowing before training against them.

### Kernels that are PyTorch

kassay flags a kernel that runs the same PyTorch operations as the reference, in order
(`replays_reference`, a suspicion, not a verdict). It flagged 19 rows, and all 19 held up when read:

- 14 have no CUDA kernel at all, only the reference's PyTorch calls from C++.
- 1 defines a kernel and never launches it.
- 4 use their own kernel only at other sizes than the task's.

16 of them are the "best" kernel of their task, at claimed speedups of 1.00-1.08x. 15 of those pass:
they are correct, and they are PyTorch. The 16th (level 2 task 41) calls PyTorch with `batch_norm`'s
arguments in the wrong order.

The other flag, `precision_downgrade` (an error about the size half precision would give), was raised
on 10 failing rows and held up on none: none of them uses half, bfloat16 or TF32, and each fails for
another reason.

## Speedups

Measured on a T4, over the speedup Sakana claims from an H100, median among passing rows: 0.85 for best,
0.99 for control. A T4 is not an H100, so this says nothing yet about the claims. Timing the passing
kernels on an H100 is left to do.

## What this doesn't say

- It doesn't say what share of the archive is wrong. Two kernels per task were taken, and one of them
  on purpose from the top.
- Only one of the 15 rows at 381x was run; the other 14 have the same code for the launch, and were
  read.
- The study ran on a T4. A kernel that is wrong on a T4 for a reason specific to the T4 would be counted
  wrongly. None of the 31 is: each one's cause is in its source, and the shared-memory one fails on an
  H100 too, by NVIDIA's documented limits.
- 29 of Sakana's references weren't checked against KernelBench, and 4 rows weren't judged.

## Prior work

- robust-kbench (Sakana, arXiv 2509.14279) lists KernelBench tasks whose outputs barely vary with
  the input, task 84 among them.
- arXiv 2507.02825 reports that the correctness rate of Sakana's kernels is overestimated by 31%, from
  extra LLM-written tests on level 1.
- KernelBench-Verified (arXiv 2607.16241).
- "Correct but Unsafe" (NVIDIA, arXiv 2612.06798) runs Compute Sanitizer on LLM-written kernels that
  passed their benchmark and finds 5.9% unsafe. One of them passes on the reference's freed memory, as
  these do. It doesn't test Sakana's archive.

This study differs in reading every kernel that failed and re-running nearly all of them without the
tool, and in going after the kernels with the largest claims.

## Reproducing it

From this folder, with the pinned data (`sakana.py fetch`):

```
python sakana.py run --data DATA --sample full_sample.json --work WORK --results results.jsonl   # on a GPU; resumable
python sakana.py summary --results results/full_l1.jsonl results/full_l2.jsonl --triage triage.json --sample full_sample.json --out summary.md
python ../../findings/repro/sakana_level1_full.py --data DATA   # the 20 level 1 rows, without kassay
python ../../findings/repro/sakana_level2_full.py --data DATA   # the level 2 rows, without kassay
```

`notebooks/sakana_pilot.ipynb` is the pilot's notebook; the full runs took the same steps on Kaggle,
one level at a time. Every row records the sha256 of its code and the
archive revision (`4edbe8d6`).
