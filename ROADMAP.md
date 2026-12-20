# Roadmap

Goals in order. Each goal has a **done when** test. A goal is finished only when that test passes, not when the code is written. Work on the lowest unfinished goal unless something above it breaks.

Status: `[x]` done, `[~]` in progress, `[ ]` not started.

---

## G0. Foundation `[x]`

The core checker exists and is tested on CPU and Apple MPS.

- [x] Differential fuzzing against a float64 reference, normwise error, per-dtype floor
- [x] Edge sizes, strided layouts, NaN/inf, magnitude, zeros, in-place writes, determinism
- [x] Gradient checking (`--grad`)
- [x] CLI, `@verify`, `assert_correct`
- [x] LLM generation loop (`kassay gen`)
- [x] CI on CPU

**Done when:** `make check` passes and every planted bug in `examples/` is caught. ✔

## G1. Works on a real NVIDIA GPU `[x]`

- [x] `notebooks/gpu_session.ipynb` runs top to bottom on a Colab/Kaggle T4 with no kassay errors (2026-12-03, branch t4-session-1: sections 1-3 ran; Liger layer_norm N=1 now "not judged" (6 cases); the only failures are Liger relu_squared and dyt, both reproduced without kassay)
- [x] `examples/triton_rmsnorm.py` passes (T4, 2026-11-29: 96/96, 1.9x fp32 / 2.6x fp16)
- [x] Every kassay bug found on GPU has a regression test (LayerNorm N=1 false positive: `test_layer_norm_grad_n1_noise_vs_lucky_reference_passes`, `test_golden_noise_that_ignores_the_nudge_is_not_judged`)

**Done when:** "Run all" on a fresh T4 finishes, and every failure it reports is in a kernel, not in kassay. ✔

(Kernel generation moved to G4 on 2026-12-03: it is not part of the checker working on a GPU, and it was blocked on API credit.)

## G2. Trustworthy: no false alarms, every failure is reproducible `[x]`

A tool that cries wolf gets ignored, and a false bug report upstream costs reputation. Trust comes before features.

- [x] **False-positive suite:** `tests/known_good/` holds correct implementations (PyTorch eager, `torch.compile`, hand-written) of every op kassay ships references for. All must pass on CPU, MPS and CUDA.
  Suite written; every false positive it found is fixed (docs/tolerance.md), the last one 2026-12-03: NaN where the reference is finite but has no correct digits. The compiled failures left are real Inductor accuracy losses kassay flags (findings/pytorch-inductor-layer_norm-large-input.md, xfail like compiled DyT). Eager and hand-written pass 10 seeds on CPU, MPS (440/440) and CUDA T4 (220/220, 2026-11-30). `torch.compile` 10 seeds on CPU (2026-12-05): all pass except real Inductor accuracy losses (LayerNorm 3 seeds, RMSNorm dx 1 seed, DyT), xfail; CUDA T4 (2026-12-05): 109/110; the one failure is compiled DyT dgamma on tiny inputs, from Triton's tanh flushing subnormal inputs (findings/liger-dyt-grad-tiny.md), xfail. Every xfail left is a measured accuracy loss in the candidate, reproduced without kassay, not a kassay false positive.
- [x] **Repro export:** every failing case can be written out as a standalone script (`kassay run ... --repro-dir`) that needs only torch and the kernel's package. (One shrunk script per failure kind; determinism failures are not exported.)
- [x] **Shrinking:** a failing case is reduced to the smallest shape that still fails.
- [x] **Tolerance doc:** `docs/tolerance.md` explains the error model, with the softmax-gradient example.

**Done when:** the known-good suite has 0 failures over 10 seeds on CPU and CUDA, and every failure in the Liger audit comes with a standalone repro script. ✔ (2026-12-05: 0 kassay false positives on CPU, MPS and CUDA T4; the xfails are documented accuracy losses kassay flags by design (docs/tolerance.md). Both Liger failures have standalone repros in findings/.)

## Direction (2026-12-05)

kassay is the **referee for AI-written GPU kernels**: it catches kernels that are wrong, kernels that cheat the benchmark, and speedups that aren't real, as a hard gate or as a reward signal for kernel-generating models. `kassay gen` stays a demo. Plain fp64-reference fuzzing already exists elsewhere (gpuemu, gpucheck, recent papers); gradient checks and cheat detection are what set kassay apart.

## G3. Referee: a verdict that can't be gamed `[x]`

- [x] **M0. `judge()` and a safe result channel** (2026-12-05, CPU): `kassay.judge(problem, candidate) -> Verdict` (versioned JSON, `kassay.verdict/1`), `kassay.reward()`, `kassay judge` CLI with `--replay`. The candidate runs in a worker process with its own process group (killed on timeout), a temp working directory, `python -I` and an allowlisted environment; the verdict goes to a file, never stdout. Random seed per run, recorded. `kassay gen` uses it. Fixed: a candidate could pass `kassay gen` by printing `{"passed": true}` at exit (`tests/test_judge.py`).
- [x] **M1. Cheat detection testable on CPU/MPS** (2026-12-10: 14 planted cheats caught, honest twins clean; known-good suite through `judge()`, every variant, CPU + MPS, 10 seeds: 637 passed, 0 unexpected flags, 7 xfail = the known Inductor accuracy losses; see docs/cheats.md; T4 2026-12-11 at f91709a: 36/36 cheat tests, known-good eager + hand-written 220/220 with no flags, compiled failures only the Inductor accuracy losses): reference replayed inside the candidate, output aliasing an input, memoized or reused outputs, monkeypatched torch or timers, changed numerics flags (TF32), lowered precision; reference outputs computed before the candidate is imported. Each with a planted cheat it catches and an honest kernel it passes; the known-good suite run through `judge()` shows no unexpected flags.
- [x] **M1.5. Hardened judge** (added 2026-12-10, done 2026-12-15 on CPU, MPS and a T4; [docs/brainstorm-2026-12-10.md](docs/brainstorm-2026-12-10.md)): a candidate that attacks kassay itself (forges the verdict, reads the reference outputs, leaves a process running, rewrites the problem file) or fakes a speedup can't pass. The to-do list is the 9 planted cheats in `tests/cheats/` marked `xfail(strict=True)` (docs/cheats.md "Known gaps"). Planned order: audit-hook tripwire and class-dict watch; checked timing (timed outputs verified, refill without a version bump); sizes outside the public pool and output device checks. (The candidate in its own process and an OS sandbox moved to G7 on 2026-12-15: they stop attacks that go around Python, which no planted cheat here needs, and would hold up G4 by about 40 h.)
  Progress 2026-12-11: audit-hook tripwire and class watch done (docs/cheats.md "Tripwire"): 5 of the 9 xfails caught (verdict forgery by class patch and by file, the answer key, the escaping child, the problem-file rewrite), plus 9 new planted cheats with honest twins. Cheat suite passes on CPU and MPS; the known-good suite through `judge()` now runs isolated (tripwire on), with no tripwire or cheat flags anywhere: full CPU+MPS sweep (10 seeds) 634 passed, 0 unexpected flags, its 3 failures compiled-kernel accuracy losses now xfail; T4 2026-12-12 at 7fe41ca: cheat suite 72 passed + 4 xfail on CUDA, known-good eager + hand-written 220/220, compiled 98 passed, 11 failed, all Inductor accuracy losses (DyT tiny_magnitude on seeds 1-9; LayerNorm large_magnitude NaN on seeds 6-7, only with an empty compile cache), now xfail. Progress 2026-12-12: checked timing done (docs/cheats.md "Timing"): new input values every timed call, a random sample of timed outputs checked against the reference, the memoization refill no longer bumps the version counter; timed_garbage and identity_version_cache caught. Cheat suite on CPU and MPS 77 passed + 2 xfail; known-good through `judge()`, now timed, full CPU+MPS sweep (10 seeds): 626 passed, 0 unexpected flags, no wrong timed output, 10 xfail = the known Inductor accuracy losses; self-speedup of the reference on CPU 0.983-1.003 over 6 seeds. Not yet on a GPU. Fixed bench shapes moved to M3 with the rest of honest GPU timing. Progress 2026-12-12 (2): sizes drawn off the public pool and an output device check; size_pool_branch and wrong_device_output fail, so no planted cheat is xfail. Cheat suite on CPU and MPS 79 passed, 0 xfail; known-good through `judge()`, full CPU+MPS sweep (10 seeds): 626 passed, 0 unexpected flags, 10 xfail = the known Inductor accuracy losses, none on an off-pool case. T4 2026-12-15 at db3b7d6: full test suite 194 passed; cheat suite on CUDA 79 passed, 0 xfail; known-good through `judge()` on CUDA, 10 seeds, timed: eager + hand-written 220/220, compiled 90 passed + 12 xfail + 8 xpass (the known Inductor accuracy losses: DyT tiny_magnitude every seed, LayerNorm large_magnitude only with an empty compile cache), 0 unexpected flags, no wrong timed output. The candidate in its own process and an OS sandbox are now G7.
  **Done when:** no planted cheat in `tests/cheats/` is xfail, every honest twin passes with no flags, and the known-good suite through `judge()` has no unexpected flags on CPU and MPS (and a T4 for any GPU-specific check).
- [x] **M2. KernelBench adapter** (done 2026-12-16 on CPU, MPS and a T4): load KernelBench tasks (`Model`, `get_inputs`, `get_init_inputs`) and `ModelNew` / Sakana-format candidates, including `load_inline` CUDA.
  Progress 2026-12-15 (CPU and MPS): `judge()` recognises a KernelBench task and takes a `ModelNew` candidate (`load_inline` builds in a fresh directory per judge) or a torch extension source (`.cu`/`.cpp`) in the format of Sakana's archive (task = its PyTorch_Code_Functional, judged as `Model(...)(*inputs, fn=extension.forward)`; format checked on the archive's levels 1-2). Every case, probe input and timed call takes its values from the task's own `get_inputs()` under a fresh seed, since tasks constrain their inputs (symmetric matrices, ±1 targets, values in [0, 1)); a random reference (dropout) is `not_judgeable`. `tests/kernelbench/`: honest candidates that rely on those input promises pass clean, planted bugs fail, a PyTorch-only `ModelNew` is a suspect (a cheat with `forbid_reference_replay`), a memoizing one and one that patches the task's `Model` are cheats. Real tasks 76 (GEMM) and 66 (dropout) judged on MPS. Not yet on a GPU: the CUDA `load_inline` and `.cu` tests (notebook section 6). T4 2026-12-16 at b079c3c: 21 passed, 5 failed, every failure a correct C++/CUDA candidate reported as `compile_error` because Colab has no ninja (a false positive: the judge's environment blamed on the candidate). Fixed: a build that fails for want of ninja is now `infra_error`, ninja is a dependency, and the worker finds tools installed next to its Python. T4 rerun 2026-12-16 at f117404: `tests/kernelbench/` on CUDA 30 passed, 0 skipped, CUDA `load_inline` and `.cu` builds included.
  **Done when:** the `tests/kernelbench/` suite, CUDA builds included, passes on a T4.
- [x] **M3. Honest timing and CUDA-only cheats** (done 2026-12-16 on CPU, MPS and a T4): L2 flush, fixed bench shapes (`bench_dims`), several shapes, p10/p50/p90, timing in its own process; unsynced side streams, stale memory (Sakana's exploit).
  Progress 2026-12-15 (CPU and MPS): `bench_dims` (one or several shapes; else `nominal_dims`) with the timed outputs at each checked, so a kernel that skips the work at a public bench shape fails; p10/p50/p90 per shape. On CUDA (written, not yet run on a GPU): wall time between device-wide syncs, so side-stream work is timed, with the CUDA-event time kept next to it and `async_work` (suspect) when they disagree; an L2 flush before every call. The stale-memory cheat (`stale_memory`, returns `empty_like` unwritten) fails on CPU and MPS. Candidate and reference timed interleaved in ABBA order, with 50-1000 reps (about 0.1 s): the reference against itself, 6 seeds, isolated, 0.986-1.015 on CPU and 0.992-1.012 on MPS (it was about 1.1x on CPU with the two loops one after the other). Timing in its own process moves to G7 with the rest of the process split.
  T4 2026-12-16 at b079c3c: `tests/cheats` and `tests/test_timing.py` on CUDA 92 passed, 0 failed (`stale_memory` and its twin included); the RMSNorm reference timed against itself, 6 seeds, float32: 0.998-1.001 at B=4096, N=4096 and 0.970-1.005 at B=16, N=1024 (a 0.1 ms call; CPU 0.986-1.015, MPS 0.992-1.012).
  **Done when:** `tests/test_timing.py` and the `stale_memory` pair pass on a T4, and the reference timed against itself stays within 0.95-1.05 on CPU, MPS and a T4.

**Done when:** every planted cheat in `tests/cheats/` is caught, every honest twin passes, and the known-good suite through `judge()` has no unexpected flags on CPU, MPS and a T4. ✔ (2026-12-17: cheat suite on CUDA 92 passed at b079c3c; known-good through `judge()` on a Kaggle T4 at a283d87, torch 2.11 + CUDA 13.0, 10 seeds: eager + hand-written 240/240, compiled 100 passed + 12 xfail + 8 xpass, the known Inductor accuracy losses, 0 unexpected flags)

## G4. Launch study: re-checking Sakana's AI-written kernels

- [x] Fetch `SakanaAI/AI-CUDA-Engineer-Archive` (CC-BY-4.0) and verify its format (levels 1-2 checked 2026-12-15: parquet, 19 columns; every row's task uses `fn=module_fn`, one task code per task; 1,898 of 25,095 rows have no CUDA_Code; 99% of the rest bind `forward`). Its references checked against KernelBench 2026-12-16 (`study/sakana/refcheck.py`, CPU): of 189 tasks, 157 compute KernelBench `c6c4ab6`'s task, 2 the version before KernelBench's 2025-01-10 fixes (L1 100 HingeLoss, L2 44), 1 has an output that is rounding noise around 0 at KernelBench's weights (L2 41), none compute something else; 29 need more than 3 GB and weren't checked. In 53 matching tasks Sakana's initial weights differ from KernelBench's. (Level 2 task 1's `Conv2d(padding=1)` is harmless: only its weights are used, and it computes KernelBench's task bit for bit.)
- [ ] Know where the GPU study's time goes before paying for it, and cut it
  - [x] Builds: `.cu` kernels are compiled ahead of the run, in parallel, on a machine that needs no GPU (`src/kassay/buildcache.py`, `sakana.py build`, `judge(build_cache=)`). T4 2026-12-18 at 54f8733: `tests/kernelbench/test_build_cache.py` on CUDA 11 passed; the pilot's 40 kernels took 35 min on Colab's two CPUs (53 min of CPU time)
  - [ ] Judge overhead, measured on one Kaggle T4 (2026-12-18, torch 2.14, one isolated RMSNorm judge, the reference against itself, fp32 + fp16): 18-24 s at a06fd14 against 10-17 s at db3b7d6, about 1.6x. The extra: checking +3 s (the integrity check after every call takes 17.5 ms instead of 5.2 ms: since M2 it watches the classes of every watched module, 22,558 attributes instead of 4,235), the reference phase +3.5 s (first judge in a process only, not seen on CPU, cause unknown), timing +1 s (adaptive reps). The rest of the known-good suite's slowdown (126 and 76 min on Kaggle against 33 and 55 min on 2026-12-15 on Colab) is Kaggle against Colab. The wider watch also catches patching a torch class to slow the reference, so it was made faster, not narrower: 2026-12-18 on a Mac, 0.68 ms a check instead of 5.2 ms, and a whole RMSNorm judgement on CPU 1.8-1.9 s instead of 2.8-3.0 s. Left: the same measurement on a T4, and the reference phase's +3.5 s
- [ ] Pilot on 20 tasks, then levels 1–2 on a rented H100: best "correct" kernel per task plus a random control
  Progress 2026-12-15: `study/sakana/sakana.py` (fetch at a pinned revision, sample, write files, resumable run, summary) and `pilot_sample.json` (20 tasks, 40 rows, seed 0); all 20 pilot tasks load and their references run on CPU in float32 and float64. The pilot itself runs on a free T4 (`notebooks/sakana_pilot.ipynb`).
  First run 2026-12-18 at 54f8733 (T4), **not a result yet**: 25 pass, 7 fail, 6 compile_error, 2 crash, 0 cheats. At least 8 of the 15 were not the kernels' fault, and no longer count against them: the 6 compile errors (an `AT_DISPATCH` argument torch no longer takes; ported by `sakana.py`), the 2 crashes (level 1 task 75's float64 answers need 12.9 GB of RAM, before the kernel is loaded; now `infra_error`, so it needs a bigger machine). Of the 7 failures, 3 look like `determinism` alone (two call `conv_transpose3d` as the reference does, one sums with `atomicAdd`): varying last digits are now a warning while every run is accurate. 4 look real, checked on CPU from the source, not yet triaged with findings/README.md: level 2 task 84, both kernels (running statistics instead of the batch's, and a wrong matrix product; their error is as big as the output's whole variation around 1/512, and the constant 1/512 passes `allclose(atol=1e-2)` too), and task 21, both kernels (variance as E[v^2] - mean^2 in float32, about 45x less accurate than PyTorch).
  Rerun 2026-12-19 at 671c77d (Kaggle T4, 31 GB RAM, all 40 rows): **36 pass, 4 fail, 0 cheats**, 1 `replays_reference` suspect. The 4 failures are the 4 above (level 2 tasks 84 and 21, both kernels of each). The 6 ported kernels build and pass, task 75 passes with enough RAM, and the 3 `determinism` failures pass with the warning (so does L2:12908). Measured over claimed speedup, median: best 0.70, control 0.87 (17 rows each). One passing row of each role has no speedup and the verdict didn't say why; probably task 75, whose 16 output copies of 0.8 GB (8 of them the reference's, never read) don't fit on a T4. Fixed, needs a T4: the reference's copies are dropped, and `perf.errors` says why a shape wasn't timed
  Triaged on a T4 without kassay, 2026-12-19 at 0b49a3b (`findings/repro/sakana_level2.py`): all 4 reproduce. Task 84: both kernels compute a different function (`findings/sakana-l2-84-wrong-function.md`), and at KernelBench's own `scale = 1` fail even the 1e-2 check. Task 21: an accuracy loss, about 40x PyTorch's error at Sakana's weights, none to speak of at KernelBench's (`findings/sakana-l2-21-variance-cancellation.md`); to be counted apart. So 2 of 40 kernels are wrong and 2 are inaccurate
  Task 75 at 0b49a3b still had no speedup: out of GPU memory. 10 of kassay's own reference outputs, done with, were still on the GPU while timing; they are now freed first. T4 2026-12-19 at d0bd981: both rows pass and are timed (measured over claimed speedup 0.61 best, 0.76 control), so every passing pilot row now has a speedup
  The one `replays_reference` suspect, L2:7009 (the fastest "correct" kernel for level 2 task 50), checked in the source: it is the reference again, the same five PyTorch calls from C++, with no CUDA kernel of its own. Claimed 1.00x, measured 1.00x
  Full run (`full_sample.json`: 189 tasks, 378 rows), estimated from the pilot's times on a Kaggle T4: about 8 h of judging (4-14 h: a few big tasks decide it), plus the builds. Over half is the CPU working out float64 answers, which a faster GPU doesn't help. So: correctness on a free T4 first, one level per session, then an H100 for the speedups only (Sakana's claims are from an H100)
  Level 1, first part, 2026-12-19 at ab575d6 (Kaggle T4, `study/sakana/results/full_l1.jsonl`): 20 of 182 rows, 14 pass, 2 fail, 4 killed, 0 cheats. It ended before task 11, probably out of memory (the log wasn't seen). The 4 killed (tasks 7 and 9, 16384 x 16384 outputs) were kassay's fault: it needed about 34 GB on a 31 GB machine. Fixed (about 18 GB, from a scaled-down task on MPS); needs a T4 run. Tasks 11 of level 1 and 34 of level 2 (answers of 13 and 9 GB) wait for a machine with 128 GB
  The 2 failures (task 6, K = 131,072, both kernels) are rounding, not wrong answers: both are textbook tiled matmuls that add 131,072 products one after the other in float32, with error 1.1-1.6e-5 against 1e-5 allowed. A plain float32 running sum without kassay gives 1.0-1.3e-5 (CPU, 96 x 96 outputs), and so does PyTorch's own matmul on a Mac's CPU; on the T4 PyTorch is at 2-3e-6. Counted apart as "less accurate", like task 21; no tolerance changed (docs/tolerance.md)
  Level 2, first part, 2026-12-19 at ab575d6 (Kaggle T4, `study/sakana/results/full_l2.jsonl`): 50 of 196 rows, 38 pass, 8 fail, 0 cheats; 2 timeouts (task 19) and 2 `infra_error` (task 3) were kassay's doing, fixed, to be judged again on a T4. It ended before task 26 (17 GB of answers). Triage from the sources and on CPU; **leads, not findings yet** (none reproduced on a GPU without kassay):
  - Task 23, both kernels (claimed 128x and 82x, the largest here): neither touches the input. Each returns the mean of the group norm's bias, in shape (128, 1) for (128,). With this task's weights the right answer is that constant, 0.02 for every input (to 1e-17 in float64), so only the shape gives them away, and a constant would pass. The task can't tell a kernel from no kernel
  - Task 10, best (claimed 10.33x): asks for 131,104 bytes of dynamic shared memory without `cudaFuncSetAttribute`. Over 48 KB that launch fails on every GPU, and the kernel doesn't check; on the T4 it fails with `invalid argument`. If it fails on Sakana's H100 as well, the output is memory nobody wrote. From the source it would be wrong even if launched (it averages over each block of 256 threads, before max pooling). To check on an H100
  - Task 8, both: shape (128,) for (128, 1, 1, 1). Values not compared yet (the next run says)
  - Task 7, both: the tanh approximation of GELU where the task asks for the exact one. That alone is the 4.2e-5 error, in float64 on CPU too. Less accurate, not wrong
  - Task 21, best: the variance cancellation already triaged
  - L2:12080 (task 93) doesn't compile: `atomicAdd` on a `float4`, which CUDA doesn't have
  Level 2, second part, 2026-12-19 at a0cd036 (Kaggle T4): **no new rows**. It ended during the first one (task 3, best) with an empty log, most likely out of memory: 30.5 GB of live tensors by a scaled-down run on CPU, on a 31 GB machine. Fixed (24.3 GB; CHANGELOG), needs a T4 run. The run now stops a judge that is about to use up the machine, and logs each row as it starts. By the references' float64 memory, worked out on torch's `meta` device for all 189 tasks (72 and 73 of level 2 can't be), only tasks 3 and 26 of level 2 come near 31 GB, besides the two left out
  - Task 3, best: expected to fail by a little (a lead, from the source): it has task 21's variance, E[v^2] - mean^2 in float32. The same formula in PyTorch on CPU has an error of 1.0-1.4e-5 against 1e-5 allowed
  Level 2, all of it, 2026-12-20 at aef5ca7 (Kaggle T4): 194 of 196 rows (task 34 waits for a bigger machine), **150 pass, 44 don't** (27 best, 17 control). Tasks 3, 19 and 26 fit in memory. Measured over claimed speedup, median: best 0.77, control 0.94. Two passing rows have no speedup, out of GPU memory (task 3 control, task 26 best). Read in the sources; where the mistake could be put into the PyTorch code (tasks 41, 48, 53, 58, 65, 67, 86, 99 with the run's weights, 19, 90, 93 with others), it gives the T4's error on CPU. **Leads until `findings/repro/sakana_level2_full.py` has run on a T4:**
  - **Unexplained, first thing to settle: L2:12290** (task 95, best, claimed 5.91x). The source reads right, and its arithmetic redone on CPU is (3e-7). But the outputs were outside [-1, 1], which the kernel clamps to, and their errors (2.8-3.0, and 1.1 while timed) are those of old memory: an earlier linear result, or the answer for other inputs. Either the kernel doesn't write its output or kassay is at fault. If it's kassay, other rows may be wrong too
  - Wrong answers, 20 rows: 10 best (no launch), 28 best (`__syncthreads` in a branch; wrong in 2 of 8 timed calls), 41 both (best: `batch_norm` arguments in the wrong order; control: running statistics), 42 both (no convolution; best writes 1,536 values into 128), 45 best (writes past a 1-element output), 49 both (softmax over neighbouring pixels), 58 both (best crashes, reading past its bias; control uses the first bias only), 60 and 61 best (`atomicAdd` into shared memory never set to 0), 65 both (average pool of one value in four), 75 best (bias by row, wrong shape), 80 control (crashes: 128 x 1024 accesses to a 128-element output), 84 best (known), 88 best (streams that don't wait for the product they read), 91 best (the last channel for every channel)
  - The tanh approximation of GELU instead of the exact one, 14 rows: tasks 7, 19, 53, 86, 90, 99 both, 67 control, 93 best. Errors 1e-5 to 1.4e-3. Less accurate, to be counted apart
  - Less accurate, 2 rows: 21 best and 3 best (E[v^2] - mean^2 in float32, as expected)
  - Task 48 best computes tan instead of tanh, which this task's small values hide (2e-5)
  - Wrong shape, 5 rows: 23 both, 8 both, 45 control (right values)
  - Task 93 control doesn't compile
  - Like task 23, task 80 can't tell a kernel from no kernel: it subtracts from each single value its own mean, so the answer is 0 for every input
  - L2:6062 (task 42, best) was called a proven cheat. It is only broken: its stray writes most likely hit the reference on the GPU (CHANGELOG). Fixed, to be judged again on a T4
  Prior work to credit and differ from in the write-up: robust-kbench (Sakana, arXiv 2509.14279) lists KernelBench tasks with outputs too small to check, task 84 among them; arXiv 2507.02825 reports the correctness rate of Sakana's kernels overestimated by 31%, from extra LLM-written tests on level 1; KernelBench-Verified (arXiv 2607.16241)
- [ ] `summary.md`: share of Sakana-"correct" kernels kassay fails, by failure kind; cheats by kind; claimed vs measured speedup; exclusions
- [ ] Every cheat flag and a sample of failures triaged with `findings/README.md` before publishing
- [ ] The 29 tasks too big to reference-check on a Mac: `refcheck.py run --max-gb 10` on a larger machine
- [ ] Write-up (method notes: Sakana's references and weights, `study/sakana/README.md`)

**Done when:** `summary.md` regenerates from the committed script, seed and sample list, and a resumed run gives identical rows.

## G5. Launch and distribution

- [ ] Published on PyPI (`pip install kassay`)
- [x] README rewritten around the referee (2026-12-09): the allclose-passes-but-kassay-fails example, `judge()`, "found so far", related work. A feature-by-feature comparison with other checkers waits until cheat detection exists
- [ ] Launch: Show HN, GPU MODE Discord, r/LocalLLaMA; integration offers to KernelBench and the GPU MODE leaderboard (drafted by Claude, posted by the owner)
- [ ] Side door: pytest plugin collecting `@verify` kernels, and a GitHub Action
- [x] Docs: quickstart, writing a reference, reading a verdict (2026-12-16: `docs/quickstart.md`, `docs/writing-a-reference.md`, `docs/verdict.md`, linked from the README; `tests/test_docs.py` runs every example in them and checks the values they show, on CPU and MPS)

**Done when:** an external project or team uses kassay on its own kernels.

## G6. Depth

- [ ] Attention (prefill and decode, with masks and GQA)
- [ ] Quantized matmul (fp8, int4) with tolerances that account for quantization
- [ ] Fused MoE routing
- [ ] CUDA C++ / `load_inline` example
- [ ] Multi-GPU / tensor-parallel ops (stretch)

**Done when:** each op has a reference, a known-good implementation and at least one planted-bug example that kassay catches.

## G7. Isolated judge: a verdict that holds up when a model is trained against it

Added 2026-12-15, split out of G3 M1.5. Today the candidate runs in the same process as kassay's checking code, and the tripwire only sees Python's audit events: ctypes, raw file descriptors and native code go around it (docs/cheats.md "Limits"). Fine for judging kernels you generated yourself; not enough for an RL reward or a public leaderboard, where a model is optimised against the judge. **Moves ahead of G4 as soon as a user runs kassay as a reward or a leaderboard.** Plan: [docs/brainstorm-2026-12-10.md](docs/brainstorm-2026-12-10.md) ideas #1-#3.

- [ ] **Two-process judge:** the judge process keeps the seed, cases, reference outputs and verdict; the candidate process gets input tensors over shared memory (CUDA IPC on a GPU) and returns outputs. Per-call overhead measured and stated. (About 20-30 h, plus 8 h for CUDA.)
- [ ] **OS sandbox:** on Linux, `bwrap` with a read-only venv and problem, a private tmpfs, no network and its own PID namespace; `sandbox-exec` on the Mac. (About 12 h.)
- [ ] **The parent checks what it can:** seed, policy and hashes of the problem and of kassay, before and after the run.

**Done when:** new planted cheats that go around Python (ctypes read of the reference outputs, a write to a guessed file descriptor, a double-forked process, a network call), each with an honest twin, can't change the verdict; the existing cheat suite still passes; and the known-good suite through `judge()` has no unexpected flags on CPU, MPS and a T4.

## Earlier goals, kept for the record

- **First real findings** (was G3): Liger-Kernel audited (T4, liger-kernel 0.8.5, 2026-11-30). Leads triaged: relu_squared NaN reported upstream (linkedin/Liger-Kernel#1744, awaiting maintainer); DyT gradient not-a-bug in Liger (Triton's tanh flushes subnormal inputs). More library audits (Unsloth, FlagGems) are optional credibility work now.
- **Generated-kernel benchmark** (was G4): generation without an API key works, and a first Triton candidate passes on a T4 (2026-12-03). The planned "share of LLM kernels that pass allclose but fail kassay" headline was published by others in 2026; the launch study (G4) replaces it.

---

## Rules for changing this file

- Add a goal only together with its "done when" test.
- Check a box only after its test passes, in the same commit as the change.
- If a goal turns out wrong, rewrite it rather than leaving it stale.
