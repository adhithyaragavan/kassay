# Re-checking Sakana's AI CUDA Engineer archive (ROADMAP G4)

`sakana.py` samples kernels from the archive, writes each one out as a KernelBench task (the row's
`PyTorch_Code_Functional`) and a torch extension source (its `CUDA_Code`), judges them with
`kassay.judge()` on a GPU, and summarises the verdicts. See the module docstring for the commands.

- `pilot_sample.json`: 20 tasks (10 from each of levels 1 and 2, seed 0), the best "correct" kernel
  of each by Sakana's claimed speedup and a random correct control. Run it with
  `notebooks/sakana_pilot.ipynb` on a T4.
- `sakana.py build` compiles the sampled kernels ahead of the run, several at a time, on any machine
  with nvcc (no GPU needed: `--arch 7.5` for a T4, `9.0` for an H100). The machine needs the same
  Python, torch and CUDA versions as the one that runs the study. `run --build-cache DIR` then loads
  them; each row's `repro.kernelbench.build` says whether its kernel was `prebuilt` or built from
  `source`.
- `full_sample.json`: every task of levels 1-2, 189 tasks, 378 rows, from the same command without
  `--tasks-per-level`.

- `results/full_l1.jsonl`, `full_l2.jsonl`: the rows of `full_sample.json` judged so far. `run
  --results` on a copy carries on from there, and judges again the rows the machine failed, and the
  timeouts if `--timeout` is longer.

A few tasks have outputs of gigabytes, and kassay holds each case's float64 answer in memory: those
get 2 to 7 cases instead of 8 (4 GB of answers at most, but at least 2 cases). Level 1 task 11 and level 2 task 34 (answers of 13 and 9 GB) are left
out on a machine with less than 128 and 96 GB (`NEEDS_GB`). Level 2 task 3 gets 2 cases (`CASES`): its answer is 1 GB, but
its reference needs 16 GB on the way. A judge that leaves the machine less than 1.5 GB is stopped, and its row is judged again
by the next `run`.

- `summary.md` is generated:
  `sakana.py summary --results results/full_l1.jsonl results/full_l2.jsonl --triage triage.json --sample full_sample.json --out summary.md`
  (from this folder). `triage.json` has the cause of every row that didn't pass, read in its source, and whether it was
  `confirmed` on a GPU without kassay (`findings/repro/sakana_level1_full.py`, `sakana_level2_full.py`).

Without `--triage`, `summary` splits failing kernels in three: wrong answers, right values in the wrong shape, and kernels less accurate than PyTorch with
every listed error under 1e-2, the loosest check Sakana used. The second kind is usually rounding
(a plain float32 sum over 131,072 terms, say), so read the source before calling one a bug.

Kernels that pass `x.type()` to an `AT_DISPATCH_*` macro (666 of the 14,210 archive-"correct" ones)
don't compile with current torch, which wants a `ScalarType`. `sakana.py` changes that argument to
`x.scalar_type()`, which means the same, and marks the row `ported`; `code_sha256` stays the
archive's.

Rows are re-derived from the pinned revision, and every sampled row carries its code's sha256, so the
sample, the files and a resumed run are the same everywhere.

## Is Sakana's reference KernelBench's task? (`refcheck.py`)

Sakana checked its kernels against `PyTorch_Code_Functional`, its own rewrite of each KernelBench task.
`refcheck.py` copies KernelBench's parameters into that rewrite and runs both on KernelBench's inputs
(on CPU, float64, float32 if a task needs more than 3 GB). Against KernelBench `c6c4ab6` (2025-01-10,
the last change to levels 1-2 before the archive), 2026-12-16, on a Mac
(`results/refcheck_c6c4ab6.jsonl`):

| | tasks |
|---|---|
| same computation (154 bit-identical, 3 up to rounding) | 157 |
| both outputs rounding noise around 0 (level 2 task 41: at KernelBench's weights its output is the mean of group-normed values, which is 0, so a kernel returning zeros matches it) | 1 |
| the version before KernelBench's 2025-01-10 fixes (level 1 task 100, HingeLoss: targets of shape `[128]` against predictions `[128, 1]`, so the loss is over a 128 x 128 broadcast; level 2 task 44: an extra `torch.mean` makes the output a scalar). Both bit-identical to KernelBench at `b866d6a^` (`results/refcheck_b866d6a-parent.jsonl`) | 2 |
| computes something else | 0 |
| not checked: over 3 GB even in float32 (rerun with a larger `--max-gb`) | 29 |

So for 160 of 189 tasks, a kernel correct for Sakana's reference is correct for KernelBench's task
(for the two older versions, KernelBench's task as it was before the fixes). What does differ is the
weights: in 53 of the 158 matching tasks Sakana's `Model` starts from other parameter values than
KernelBench's (weights scaled by 0.02, noise added to normalization statistics; the archive's own
`PyTorch_Code_Module` carries the change too: "Add noise to match functional implementation"). The study judges each kernel against
Sakana's reference with Sakana's initial weights, as Sakana did.

## Data and licence

[SakanaAI/AI-CUDA-Engineer-Archive](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive),
by Sakana AI, released under CC-BY-4.0, revision `4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b`. The
data isn't stored in this repository: `sakana.py fetch` downloads it and checks its sha256.
