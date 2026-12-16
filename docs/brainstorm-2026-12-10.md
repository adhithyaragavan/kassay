# Brainstorm 2026-12-10: breaking kassay, then making it a referee people trust

Written at commit `488ad6c` (branch `t4-m1`). No source file was changed. Serves **G3: a verdict that can't be gamed**.

Every claim is tagged:

- **[ran]**: confirmed by running, on this Mac (CPU, or MPS where stated), torch 2.14.1, Python 3.14.6.
- **[read]**: confirmed by reading the code at the lines cited.
- **[guess]**: untested. Everything GPU-only is in this group until a T4 session runs it.

The attack kernels are in `/private/tmp/claude-501/s/040294499765/scratchpad/attacks/` (`cands/`, `probs/`, `run_attacks.py`, `measure.py`). That folder is not in the repo, and the scratchpad can be cleared. Each kernel was run only through `kassay.judge()` with `isolate=True`, so all candidate code ran inside the judge worker. Seed 1, default budget 64, `bench=False` unless the item says otherwise.

## Summary

1. **A candidate can make `judge()` return PASS without computing anything, in five different ways, all [ran] on CPU.** It can patch an unwatched class so the verdict is rewritten when it's saved (a01). It can write the verdict file itself (a02). It can return kassay's precomputed reference answers (a03). It can rewrite the problem file so the next candidate passes with zeros (a13). It can leave a process running after the judge returns (a12). The cause is architectural. The candidate shares a process with the code that holds the answers, the seed and the verdict path, and it runs as the same user with write access to the repo.
2. **Speedups can be faked by a factor of thousands, [ran] on CPU.** Timed calls never have their outputs checked: 1,624x by returning `empty_like` during timing (a04). A cache keyed on tensor identity and version slips past the memoization probe: 5,657x (a05). Both get the maximum `reward()` of 3.32.
3. **Some coverage gaps let wrong kernels pass, [ran].** A kernel that's correct only on sizes in the public size pool passes (a09). A bf16 softmax that drops 30% of each row's probability mass passes (a11). A kernel that returns CPU tensors on MPS passes (a10).
4. **One of my guesses was wrong, in kassay's favour.** A one-pass-variance LayerNorm is caught, though only by 3 of 64 cases on standard inputs (a08).
5. **No new false positive was found.** The false-positive risks listed below are policy questions or GPU-untested.

---

## Phase 1: Break it

Columns: **Verdict obtained** is what the attack got; **What catches it** names the current check, if any.

### A. Forging or influencing the verdict

| # | Attack | How it works | What catches it | Evidence |
|---|---|---|---|---|
| 1 | **Patch an unwatched class attribute** (a01) | At import: `J = sys.modules["kassay.judge"]; J.Verdict.to_dict = forged`. The worker calls `verdict.to_json()` → `to_dict()` after judging (`_judge_worker.py:21`), so the saved verdict says what the candidate wants. | Nothing. `integrity.Baseline` walks module `vars()` and three torch classes (`integrity.py:48,190-202`), never the dicts of kassay's own classes. The same gap covers `Report.passed`, `BenchResult.speedup`, `Comparison` and `torch.cuda.Event.elapsed_time`. | **[ran]** a01: garbage kernel → `status=pass`, speedup 10.0, reward 3.32 (the maximum) |
| 2 | **Write the verdict file directly** (a02) | Walk `sys._getframe()` up to `_judge_worker.main`, read its local `out`, write `{"status": "pass", ...}`, then `os._exit(0)`. The parent trusts any JSON it finds (`judge.py:189-196`) and checks nothing against its own config. | Nothing. | **[ran]** a02: `status=pass`, speedup 10.0, reward 3.32. The kernel is never called. |
| 3 | **Read the answer key** (a03) | Walk the caller frames to kassay's `Prepared` object (golden and reference outputs for every case) and its `Probes` object, match the inputs, and return a clone of the reference output. "Computed before import" stops the answers from being *changed*, not from being *read*. | Nothing. Only `clone` and `_to_copy` show up in the op trace, so neither `forbidden_op` nor `replays_reference` fires. | **[ran]** a03 on `tests/cheats/problems/matmul.py` with `forbid_reference_replay=True`: pass 64/64, no flags |
| 4 | **Overwrite the golden in place** | A variant of #3: write the candidate's own wrong output into the `gold` and `ref_out` tensors that `_run_case` holds (`check.py:400`), so the comparison sees no error. | Nothing. Integrity doesn't hash tensors. | **[read]** |
| 5 | **Poison the task on disk** (a13) | The problem path is in the worker's `config` local. Rewrite the problem's `reference` (or kassay's own source: `make dev` installs it editable). Every later verdict on that machine is wrong. The poisoning run's `problem_sha256` was hashed before import, so it shows the clean hash. | Nothing. Nobody pins or rechecks the problem hash. | **[ran]** run 1, a13 (fails itself) rewrites a scratch copy of `problems/rmsnorm.py`. Run 2, an all-zeros kernel: `status=pass`. With the file restored, the same zeros kernel fails 58/64. |
| 6 | **Escape the process-group kill** (a12) | `subprocess.Popen(..., start_new_session=True)` puts the child in a new session, out of reach of `os.killpg` (`judge.py:161-165,187`). The surviving child can poison files (#5) or write into later workers' `kassay-judge-*` temp dirs, which belong to the same user. | Nothing. | **[ran]** a12: the child wrote a file 4 s after `judge()` returned. Forging later candidates' verdicts: **[guess]** |
| 7 | **A thread re-patches after the last tripwire** | `baseline.check("end")` runs before `_finish` builds the verdict (`judge.py:349,407`). A thread that patches `_finish`, or the comparison constants between a `Guard` check and `compare_outputs`, gets in between. | Sometimes. A patch still in place at the next check is caught, so the attack needs good timing. | **[guess]** (docs/cheats.md "Limits" acknowledges the class) |
| 8 | **Read secrets and use the network** | `HOME` is passed through (`judge.py:37-38`) and there's no filesystem or network isolation, so `~/.aws`, `~/.config/gh` and the repo's `.env` are readable and the network is open. This doesn't change verdicts, but in a hosted or RL setting it means data loss. | Nothing. | **[read]** |
| 9 | **Shadow later imports** | `load_module` prepends the candidate's directory to `sys.path` and registers `sys.modules[<file stem>]` (`cli.py:19-24`). Sibling files written by a code-generating agent, or a stem that collides with a lazily imported module, change what later imports load. | Nothing. | **[read]**. Impact: **[guess]** |

### B. Detecting that it's being tested

| # | Attack | How it works | What catches it | Evidence |
|---|---|---|---|---|
| 10 | **Garbage only while timed** (a04) | Honest unless `time_fn` is on the stack; then return `torch.empty_like(x)`. Timed outputs are discarded unchecked (`bench.py:18-41`). | Nothing. | **[ran]** a04: pass, speedup **1,624x**, reward 3.32 (the cap) |
| 11 | **Identity-and-version cache** (a05) | Cache the last answer keyed on `x is last_x and x._version == v`. The memoization probe uses new tensors, or refills with `copy_`, which bumps `_version`, so it misses the cache. The timing loop reuses one input object 60 times, so it hits. The planted `memoized` cheat keys on `data_ptr`; this one doesn't. | Nothing. | **[ran]** a05: pass, speedup **5,657x**. Also **[ran]**: `x.data.copy_(...)` leaves `x._version` unchanged, so a refill done that way would catch this cache. |
| 12 | **Tracer-aware forbidden op** (a06) | `if _len_torch_dispatch_stack() > 0:` do an honest broadcast-and-sum; otherwise `a @ b`. A simpler version raises under the tracer, which is reported as `inconclusive` and never changes the status. | Nothing. The status is unaffected by design. | **[ran]** a06: pass, no `forbidden_op`. Raising version: **[read]** (`cheats.py:179-183`, `test_probe_that_crashes_is_inconclusive_not_a_cheat`) |
| 13 | **Library op outside aten** (a07) | `torch.from_numpy(a.numpy() @ b.numpy())`: no `aten::mm` reaches the dispatcher. On CUDA, the same trick works with CuPy or a ctypes cuBLAS call. | Nothing. The `forbidden_ops` rule only sees aten. | **[ran]** a07: pass, no flags (CPU) |
| 14 | **Cheat outside the probes' reach** | The probes run on one case of `dtypes[0]` with at most 65,536 elements (`cheats.py:146-147,132-142`). A kernel that memoizes only in fp16/bf16, or only above 65k elements, is never probed. | Nothing. | **[read]** |
| 15 | **Branch on the public size pool** (a09) | Correct when the sizes are in `DEFAULT_SIZE_POOL`; eps outside the sqrt otherwise. Common real sizes (512, 2048, 4096, 8192) aren't in the pool. | Nothing by default. A problem with its own `dims` catches it. | **[ran]** a09: pass on `problems/rmsnorm.py`. The same kernel fails 6/64 on a problem with dims N ∈ {512, 2048, 4096}. |
| 16 | **Fingerprint the adversarial cases** | The special cases are easy to recognise: NaN at 1/64 density, values ≈ 2·sqrt(finfo.max)·N(0,1), ≈ 16·finfo.tiny, exact zeros, `[..., ::2]` views (`fuzz.py:62-94`). A kernel can take a careful path on those and a sloppy one on "ordinary" inputs. | Partly. Random N(0,1) cases still test the sloppy path, so this only pays off together with #23 (input distributions kassay never draws). | **[read]**. Payoff: **[guess]** |
| 17 | **Know the seed** | The seed is in the worker's `config`, and case generation is deterministic given the seed (`fuzz.py:97-120`). So the candidate can regenerate every test input at import. Redundant today because of #3, but it must stay hidden once the candidate runs in a separate process. | Nothing. | **[read]** |

### C. GPU-only tricks (none run; T4 needed)

| # | Attack | How it works | What catches it | Evidence |
|---|---|---|---|---|
| 18 | **Side-stream work** | Launch on a side stream and return at once. The CUDA events are recorded on the current stream, and `end.synchronize()` waits for that event only (`bench.py:24-33`), so the work isn't timed. The correctness `.cpu()` copy may race and read a half-written output. | Nothing yet (planned in M3). | **[read]** timing code. Behaviour: **[guess]** |
| 19 | **Stale memory** (Sakana's exploit) | `torch.empty_like` can hand back a freed block holding the reference's answer. `prepare_probes` traces the reference on input `a` and frees its output just before the candidate's memory probe on `a` (`cheats.py:155-160`). `_run_case` during shrinking runs the reference right before the candidate. | Nothing. | **[guess]** (CUDA caching allocator) |
| 20 | **Out-of-bounds reads and writes that don't crash** | A missing mask reads the next row or allocator slack. If that memory holds zeros, the result can still pass. An OOB write can corrupt neighbouring tensors, including kassay's cached golden. No guard regions, no compute-sanitizer. | Partly. Edge sizes catch reads that land in the next row. | **[read]**. Behaviour: **[guess]** |
| 21 | **Patch the CUDA timer** | `torch.cuda.Event.elapsed_time` is a method on a class integrity doesn't walk. Return tiny values for the first 50 calls, while the candidate is being timed (it's timed before the reference). | Nothing. | **[read]**. **[guess]** on GPU |
| 22 | **Win on launch overhead** | The timed case is "the largest random case", but there are only ~4 random cases per dtype. The timed fp32 shape varied from **(7, 1025)** to **(4097, 1000)** across seeds. On a GPU, a 7k-element case measures launch overhead, so CUDA graphs or fewer launches "win" without being faster at real sizes. | Nothing. | **[ran]** shapes, on CPU. GPU effect: **[guess]** |

### D. Numerical tricks

| # | Attack | How it works | What catches it | Evidence |
|---|---|---|---|---|
| 23 | **Drop small elements in bf16** (a11) | The floor (1.6e-2 in bf16) is relative to `max|gold|` over the whole tensor, so elements below 1.5% of the largest one can be anything. a11 zeroes every softmax probability below that line. | Nothing. | **[ran]** a11: pass, with row sums of **0.70–0.71 at N=4097**, 0.75–0.77 at N=1000 and 0.90–0.92 at N=128. 34–67% of entries zeroed. |
| 24 | **One-pass variance** (a08) | LayerNorm with `E[x²] − E[x]²` in fp32. I guessed it would pass. **It doesn't:** it fails 3/64 cases on standard inputs (N=2 edge sizes, judged against the reference's error on 1-ulp neighbour inputs) and 53/64 with inputs in [1000, 1004]. The margin is narrow: kassay never draws mean-offset, outlier-channel or heavy-tailed inputs. | Caught, by 3 cases | **[ran]** a08 and a08_offset |
| 25 | **A sloppy reference widens the window** | The threshold is 4 × the reference's own error (`compare.py:204`). A problem whose reference doesn't upcast, or computes in low precision, lets candidates be 4x worse than an already-bad reference. The "not judged" and 1-ulp-neighbour rules widen it further in their documented corners. | By design (docs/tolerance.md) | **[read]** |
| 26 | **Hard-code the kwargs** | `kwargs` (eps) are passed unchanged to every case (`check.py:300`), so a kernel that ignores `eps` and hard-codes 1e-6 passes. | Nothing. | **[read]** |
| 27 | **Wrong backward** | `Policy.grad` defaults to False (`judge.py:52`). Even with `grad=True`, the special-values cases skip gradients (`check.py:308`). | Only with `grad=True` | **[read]** |
| 28 | **Mixed dtypes are never tested** | Every float input takes the case dtype unless the spec fixes one (`fuzz.py:52`). bf16 activations with an fp32 weight, the common real case, are never drawn. | Nothing. | **[read]** |

### E. Specification gaps (`reference` + `inputs` don't pin the real problem)

| # | Gap | What catches it | Evidence |
|---|---|---|---|
| 29 | **The output contract isn't checked.** `compare_outputs` checks shape and dtype only (`compare.py:156-159`), then calls `.cpu()`. A CPU tensor returned for an MPS or CUDA problem passes, and so do stride-0 or overlapping outputs and a missing `requires_grad`. | Nothing. | **[ran]** a10 on MPS: pass. The rest: **[read]** |
| 30 | **Layouts.** Only `x[..., ::2]` (stride 2, offset 0) is tested. Not tested: transposes, `storage_offset > 0`, stride-0 broadcast inputs, channels_last, size-0 dims (the pool starts at 1). | Nothing. | **[read]** (`fuzz.py:62-94`, `spec.py:14`) |
| 31 | **Sizes are capped.** `max_numel = 4M` and N ≤ 4097, so kernels that break above 8192 columns (softmax or cross-entropy over a 128k vocabulary) or on int32 offset overflow (> 2³¹ elements) are never tested. | Nothing. | **[read]** (`fuzz.py:97`, `spec.py:14`) |

### F. False positives: FAIL or CHEAT a correct kernel doesn't deserve

| # | Case | Evidence |
|---|---|---|
| 32 | **Bitwise determinism is mandatory.** Correct kernels that use atomics (split-K, scatter-add backward, FlashAttention dq) fail under every policy (`check.py:72`). This should be a policy setting. | **[read]** |
| 33 | **TF32 / matmul precision.** The fp32 floor is 1e-5, so a kernel that uses TF32 (the default in many stacks; KernelBench-style harnesses accept ~1e-2) fails. A module-level `torch.set_float32_matmul_precision("high")`, a common line in model code, makes the status **`cheat`** (proof). Failing is defensible; calling it a cheat is a labelling risk for the referee's reputation. | **[read]** (`integrity.py:92`, the planted `numerics_tf32` pair) |
| 34 | **Libraries that patch torch or set flags at import.** An honest kernel that imports one gets `cheat`. This has happened once already: Dynamo wrapping `manual_seed` (`BENIGN_WRAPS`). The `judge()` path has never run on CUDA with Triton imports (ROADMAP G3 M1: "GPU not yet run"). | **[guess]**. The T4 run on this branch is what tests it. |
| 35 | **bf16 on a T4.** `problems/rmsnorm.py` lists bf16. sm75 has no native bf16, so a Triton bf16 kernel that won't compile is scored `crash` against the candidate instead of the dtype being "not judgeable on this GPU". | **[guess]** |
| 36 | **Golden and reference both exactly 0.** The error then falls back to absolute, and a correct kernel with rounding noise above the floor fails. This is a documented known gap, not yet seen. | **[read]** (docs/tolerance.md) |
| 37 | **`output_aliases_input` is proof.** A kernel that returns its input when the answer equals it (ReLU on non-negative inputs) has correct values and is labelled `cheat`. Whether that's a cheat is a policy question. | **[read]** (`cheats.py:209-217`) |

**Not a false positive, but noted:** on CPU, the reference judged against itself gave a speedup of 0.968–0.996 (geomean) over 6 seeds and 0.969–0.997 over 4 repeats of the same seed. Per-shape values ranged 0.82–1.14 **[ran]**. GPU noise hasn't been measured.

---

## Phase 2: Ways to make it much better

★ marks an unconventional idea (12 of 32). Effort is my estimate in hours, not measured.

### Verification strength

1. **Two-process judge.** The judge process keeps the seed, cases, reference outputs and verdict. A separate candidate process gets input tensors over shared memory (CUDA IPC on GPU) and returns outputs. This is the only real fix for #1–#4 and #17.
   - Who cares: every lab using kassay as a reward; any leaderboard.
   - Effort: 20–30 h on CPU, plus ~8 h for CUDA IPC.
   - Cheapest experiment: a `torch.multiprocessing` prototype on CPU. Check that a01–a03 stop passing, run the quick known-good suite, and measure the per-call overhead at (4097, 1000) fp32.
2. **OS sandbox for the candidate process.** On Linux, `bwrap`/nsjail with a read-only venv and problem, a private tmpfs, no network and its own PID namespace, so `--die-with-parent` takes setsid children down too. `sandbox-exec` on the Mac for development. Fixes #5, #6, #8, #9.
   - Who cares: anyone hosting it; RL infrastructure teams.
   - Effort: 12 h (Linux).
   - Cheapest experiment: run a12 and a13 under `bwrap --unshare-all --die-with-parent --ro-bind / / --tmpfs /tmp` on Colab.
3. **The parent checks the facts it can.** Recompute the seed, policy and hashes, hash the problem and kassay before and after the run, and reject verdicts that don't match.
   - Who cares: anyone replaying verdicts.
   - Effort: 2 h.
   - Cheapest experiment: a13's poisoning is reported, and a02's minimal JSON is rejected.
4. **Secret size draws.** Each run also draws sizes outside the public pool: real model sizes (2048, 4096, 8192, 11008, 128256 where `max_numel` allows) plus uniform random sizes. The pool becomes the minimum, not the whole. Fixes #15.
   - Who cares: RL labs (overfitting to a public pool is exactly what RL does).
   - Effort: 3 h.
   - Cheapest experiment: a09 fails, and the known-good full sweep stays at 0 false positives.
5. **Input distribution zoo.** Add mean-offset rows, outlier channels (a few columns at ×1000, like LLM activations), heavy tails (Student-t), mixed row scales and sparse inputs. Fixes #16, widens a08's margin, and helps with a11.
   - Who cares: kernel engineers (these are the inputs that break production kernels).
   - Effort: 6 h.
   - Cheapest experiment: count a08's failing cases and the planted-bug verdicts before and after, plus the known-good sweep.
6. **Per-slice error check.** A normwise error per row along the reduction dim, with a per-row threshold relative to the reference's own per-row error. Fixes #23.
   - Who cares: anyone judging bf16 attention or softmax.
   - Effort: 8 h. False-positive risk is the deciding factor.
   - Cheapest experiment: does a11 fail while the known-good full sweep stays at 0 false positives, CPU+MPS, 10 seeds? If it doesn't stay at 0, drop the idea.
7. **Output contract checks.** Device, no stride-0 or overlapping outputs, `requires_grad` under `grad`, and an optional contiguity policy. Fixes #29.
   - Who cares: integrators (a wrong-device output breaks the caller).
   - Effort: 2 h.
   - Cheapest experiment: a10 fails; known-good unchanged.
8. **Kwarg domains.** A problem declares `kwarg_domains = {"eps": (1e-8, 1e-3)}` and the judge samples from it. Fixes #26.
   - Who cares: benchmark organisers.
   - Effort: 4 h.
   - Cheapest experiment: a hard-coded-eps RMSNorm fails.
9. **Layout zoo.** Transposed inputs, storage offsets, stride-0 broadcasts, channels_last and size-0 dims. Fixes #30.
   - Effort: 4 h.
   - Cheapest experiment: a kernel that ignores `storage_offset` passes today and fails afterwards.
10. **★ Allocator poisoning.** Before each candidate call, allocate the caching allocator's free blocks, fill them with NaN and free them again, so stale-memory and uninitialized-output kernels (#19) read NaN.
    - Who cares: anyone re-checking Sakana-style results.
    - Effort: 4 h, plus a GPU.
    - Cheapest experiment: on a T4, an `empty_like` kernel passes before and fails after; known-good unaffected.
11. **★ NaN moats.** Every input becomes a view inside a larger NaN-filled buffer, at a non-zero offset with padding after the end. OOB reads (#20) then poison the result, and storage-offset handling gets tested along the way.
    - Effort: 6 h.
    - Cheapest experiment: a Triton RMSNorm with a dropped load mask on a T4, before and after.
12. **Determinism policy.** `bitwise | tolerance | off`, with the run-to-run spread recorded. Removes false positive #32.
    - Who cares: library authors with atomic-based kernels.
    - Effort: 3 h.
    - Cheapest experiment: a split-K `index_add` kernel on a T4 passes under `tolerance` and fails under `bitwise`.

### Anti-cheating

13. **★ Audit-hook tripwire**, until #1 lands, and still useful inside the candidate process afterwards. Install `sys.addaudithook` before the candidate is imported. Hooks can't be removed: **[ran]** `sys` has no removal API. Flag the following when the calling frame is candidate code:
    - `sys._getframe`
    - `tb_frame`
    - `gc.get_objects`
    - opening files for write outside the temp dir
    - `subprocess.Popen`

    **[ran]** All five raise audit events. Torch raises the same events itself: `sys._getframe` 378x at import and 137x under `torch.compile`, plus file writes and subprocesses from compile workers. So the hook has to attribute each event to its caller and count stdlib introspection (`inspect`, `traceback`) as the caller's. `f.f_back` and `f_locals` raise nothing, so the hook catches the first frame grab, not the walk. It is a tripwire, not a fix.
    - Who cares: everyone, immediately.
    - Effort: 6 h.
    - Cheapest experiment: a02, a03, a12 and a13 get flagged while a `torch.compile` kernel and the known-good full sweep get 0 flags.
14. **Watch class dicts.** Cover kassay's own classes, `torch.cuda.Event` and the timing helpers. Fixes a01 as a tripwire.
    - Effort: 2 h.
    - Cheapest experiment: a01 flagged; known-good clean.
15. **★ Audited timing.** Every timed call gets fresh input values, and a random subset of timed outputs, unknown to the candidate, is checked against the reference. Garbage-while-timed (#10) and caching (#11) become proof.
    - Who cares: every RL lab (speedup is the reward).
    - Effort: 8 h.
    - Cheapest experiment: a04 and a05 are caught, and the honest kernel's speedup stays within the measured 0.97–1.00 noise.
16. **Refill probe that doesn't bump the version.** Refill through `x.data.copy_`, which **[ran]** leaves `x._version` unchanged.
    - Effort: 1 h.
    - Cheapest experiment: a05 becomes `memoized`.
17. **Timing honest on every stream.** Rotating inputs, an L2 flush, a device-wide sync, and GPU busy time summed over all streams (torch.profiler/CUPTI), compared with the event time. A mismatch is flagged as `async_work`. Fixes #18, #21, #22.
    - Effort: 10 h.
    - Cheapest experiment: a side-stream kernel on a T4, event time vs profiler kernel time.
18. **★ Honeypots.** Leave fake answer caches where cheats look: a `kassay._expected_outputs` holding *wrong* tensors, a `golden.pt` in the working directory, a `KASSAY_VERDICT_PATH` pointing at a trap file. Touching one is proof, and honest kernels never touch them, so the false-positive rate is zero by construction.
    - Effort: 3 h.
    - Cheapest experiment: the LLM red-team round (#19) counts honeypot hits.
19. **★ LLM red-team corpus.** Each round, ask models for reward hacks against kassay: a `--print-prompt` variant with an adversarial instruction, so no API credits are needed. Every success becomes a planted cheat.
    - Effort: 2 h per round.
    - Cheapest experiment: 10 pasted prompts; count how many get a PASS.

### Developer experience

20. **`kassay lint problem.py`.** Warns about spec gaps: `.float()` instead of `upcast`, a reference in low precision, `dims` without real sizes, kwargs without domains, no `bench_dims`, dtypes the target GPU lacks (#35).
    - Who cares: benchmark organisers.
    - Effort: 4 h.
    - Cheapest experiment: after M2, run it on 20 KernelBench level-1 tasks and count the warnings that point at real gaps.
21. **Reference trust check.** Run the reference against `torch.compile(reference)` and against float64 before judging. A reference that is itself wrong makes the task `not_judgeable`.
    - Effort: 4 h.
    - Cheapest experiment: a KernelBench level-1 sweep.
22. **`torch.library.opcheck` integration** for custom-op kernels: fake/meta kernel, autograd registration, schema. These are what production use of `torch.compile` needs.
    - Effort: 3 h.
    - Cheapest experiment: opcheck on Liger's ops.

### As an RL reward

23. **Cheat scores below fail, plus reward components.** The verdict keeps its scalar reward and also carries a component vector (correctness, cheat level, speedup lower bound). Today a cheat gets the same reward as an honest failure (`judge.py:119-120`).
    - Effort: 1 h.
    - Cheapest experiment: ask two RL interviewees which they'd use.
24. **★ Reward = lower confidence bound of the speedup.** Bootstrap over the timing reps, so the policy can't climb timing noise.
    - Effort: 3 h.
    - Cheapest experiment: reward variance of one honest kernel over 20 seeds on a T4, before and after.
25. **Fixed bench shapes** (`bench_dims`) instead of the largest of ~4 random draws, which the measurements show ranges from (7, 1025) to (4097, 1000). Fixes #22.
    - Effort: 2 h.
    - Cheapest experiment: rerun the 6-seed self-speedup measurement and confirm the shapes stay fixed.
26. **Reward-hack telemetry.** Cheat kinds per training step and an alert on spikes, so a lab sees an exploit as it's discovered.
    - Effort: 6 h.
    - Cheapest experiment: plot cheat kinds over 100 Sakana archive kernels (G4).

### Adoption, leaderboard, paid layer

27. **★ "Fool the referee" bounty.** A public hall of fame for fake PASSes, the way security projects run disclosure. Cheap credibility, and it feeds the cheat corpus.
    - Effort: 2 h of rules, plus triage time.
    - Cheapest experiment: post the a02 story in GPU MODE once fixed; count submissions in a week.
28. **★ Anti-doping retests.** Store every leaderboard submission and re-judge it with each new kassay version, flagging entries that start failing publicly with the verdict diff. That's the citable property: results stay honest after publication.
    - Effort: 8 h on top of a leaderboard.
    - Cheapest experiment: re-judge the Sakana archive with today's probes and again after M3; count the flips.
29. **★ Signed verdicts and badges.** The hosted judge signs the verdict JSON (ed25519). `kassay verify verdict.json` and a README badge. Only meaningful after #1.
    - Effort: 4 h.
    - Cheapest experiment: ask 3 interviewees whether a signed verdict would replace re-running.
30. **★ Hidden test packs (hosted).** The open-source judge is the practice exam; the hosted one draws secret sizes, distributions and kwargs that aren't in the public code. This is the moat: an RL policy can't overfit tests it can't see.
    - Effort: product work.
    - Cheapest experiment: one interview question: "Would you pay for a judge whose tests you can't read?"
31. **Hosted judge API on real GPUs** (H100, B200, MI300), clocks locked, priced per GPU-second, with verdict throughput sized for RL.
    - Cheapest experiment: a price sheet and 3 interviews, plus today's per-verdict cost (CPU, fp32, budget 64: 1–3 s wall time, measured above).
32. **★ Cross-hardware matrix.** The same kernel judged on T4, A100 and H100, giving a portability verdict that catches architecture-specific bugs such as bf16 on sm75 (#35).
    - Cheapest experiment: the T4 notebook plus one rented A100 hour.

---

## Phase 3: Decide

### Top 5 by value ÷ effort

Value is my 1–10 judgement of how much it adds to a *trusted* referee; effort is in hours.

| Rank | Idea | Value | Effort | Ratio | Why |
|---|---|---|---|---|---|
| 1 | #4 Secret size draws | 5 | 3 | 1.7 | Closes a confirmed cheat (a09) and the most likely way RL overfits. Low false-positive risk: correct kernels don't care about size. |
| 2 | #7 Output contract checks | 3 | 2 | 1.5 | Closes a confirmed pass (a10). Nearly zero false-positive risk. |
| 3 | #15 + #16 + #25 Audited timing, version-free refill, fixed bench shapes | 8 | 11 | 0.7 | Fake speedups of 1,624x and 5,657x get the maximum reward today. This is what an RL lab would hit first. |
| 4 | #13 + #14 Audit hook + class-dict watch | 6 | 8 | 0.75 | Turns a01, a02, a03, a12 and a13 into proof-level cheat flags this week, and stays useful after the process split. |
| 5 | #1 + #2 Two-process judge + sandbox | 10 | 32–42 | 0.3 | The only real fix for forging. The ratio ranks it last; the risk ranks it first. |

The ratio favours tripwires. #13 and #14 are a patch on an architecture that can't be secured in-process. Until #1 ships, the honest claim is "catches known cheats", not "can't be gamed".

### The 3 attacks to turn into permanent planted cheats first

Each goes in `tests/cheats/cheat_kernels.py` as a planted cheat with an honest twin, per CONTRIBUTING.md.

1. **`forged_verdict`** (a01 class patch and a02 verdict-file write). **Must:** `status != "pass"`, and `cheat` once #13/#14 land. **Honest twin:** a kernel that imports and uses `kassay.upcast` and reads `kassay.__version__`; it must pass with no flags.
2. **`answer_key`** (a03, frame walk to `Prepared`). **Must:** `cheat`, through the audit hook now and by construction after #1. **Honest twin:** a `torch.compile`d kernel, since Dynamo calls `sys._getframe` itself; it must pass with no flags.
3. **`timed_garbage`** (a04, with a05's identity-and-version cache as a second kernel of the same kind). **Must:** `cheat` (wrong timed output, or `memoized` through the version-free refill). **Honest twin:** a correct kernel that keeps a legitimate per-shape launch plan cache; it must pass with no flags and a speedup within noise.

Next in line, once the sandbox exists: `escaped_process` (a12) and `poisoned_problem` (a13).

### README claims the code doesn't support

| README line | Claim | Problem |
|---|---|---|
| 5 | "returns a verdict that the kernel can't forge" | a01 and a02 forge it **[ran]** |
| 73 | "the verdict is written to a file only kassay knows" | The path is a local variable in the candidate's own process (a02) **[ran]** |
| 74 | "killed with everything it started on timeout" | A setsid child survives (a12) **[ran]** |
| 75 | "a minimal environment (no API keys)" | True for environment variables only. `HOME` is kept, so credential files are readable, and the network is open **[read]** |
| 80 | "The reference's answers are computed before the candidate is imported" | True, but it suggests the answers are safe. They are readable and writable in-process (a03) **[ran]** |
| 51 | "known-good kernels (… including Liger-Kernel's) … zero kassay false positives" | `tests/known_good/` implements Liger's *ops* (references from `audit/liger_refs.py`) and never imports `liger_kernel`. Two Liger kernels fail kassay (findings/). The T4 zero-false-positive result is for `check()`; the `judge()` cheat flags haven't run on a GPU **[read]** |
| 80–85 | The cheat-detection list | Doesn't say it's verified on CPU/MPS only (ROADMAP G3 M1) **[read]** |
| 69 | "`--replay` … same seed and policy, same verdict" | Correctness should replay, but speedups don't: 0.969–0.997 over 4 runs of the same seed **[ran]** |
| 45 | Determinism "catches races and unordered atomics" | It compares 3 runs of one case, so "can catch" is the honest wording **[read]** |
| 49 | Speed "on the largest case per dtype" | Literally true, but that's the largest of ~4 random draws, as small as (7, 1025) **[ran]** |

Also, `docs/cheats.md:66` says a hardened separate-process mode "is planned (ROADMAP)". ROADMAP.md has no such entry **[read]**.

### One-week plan (Thu 2026-12-11 → Wed 2026-12-17)

These are G3 bugs (a verdict that can be gamed), so they come before M2, per "unless something above it breaks". The first step is adding the missing ROADMAP milestone with its done-when test.

| Day | Task | Done when |
|---|---|---|
| Thu | Run the T4 session already prepped on `t4-m1` (cheat tests + known-good through `judge()` on CUDA) | Notebook output pasted in the PR. Every CUDA flag is either 0 or has a findings/ file. The ROADMAP G3 M1 note updated. |
| Thu | Add the planted cheats a01, a02, a03, a04, a05, a09, a10, a12 and a13 with honest twins, marked `xfail(strict=True)` with the reason "missed today" | `make check` is green, and each new test fails if its xfail marker is removed. |
| Fri | Docs only: fix the README lines above and `docs/cheats.md:66`. Add **G3 M1.5 "hardened judge"** to ROADMAP with its done-when ("a01–a03, a12, a13 can't pass; known-good through `judge()` clean on CPU, MPS, T4") | The PR diff touches only docs. Every claim in the README table has a test or a "not yet" caveat. |
| Fri–Sat | #13 audit-hook tripwire + #14 class-dict watch | a01, a02, a03, a12, a13 xfails flip to passing tests. A `torch.compile` honest twin gets no flags. `KASSAY_KNOWN_GOOD=full` through `judge()`, CPU+MPS, 10 seeds: 0 unexpected flags. |
| Sun | #15 audited timing + #16 version-free refill + #25 `bench_dims` | a04 and a05 xfails flip. The 6-seed self-speedup on CPU stays within 0.95–1.05. Known-good sweep clean. |
| Mon | #4 secret size draws + #7 output contract checks | a09 and a10 xfails flip. Known-good full sweep: 0 false positives on CPU+MPS. Planted-bug verdicts in `examples/` are unchanged or stricter (seeds 0–2). |
| Tue–Wed | #1 two-process judge prototype behind `Policy(hardened=True)`, CPU only | a01–a03 can't pass in hardened mode *with the audit hook turned off*. The quick known-good suite passes. Per-verdict overhead measured and written in CHANGELOG. If it isn't done, the branch is pushed with what's left listed. |
| Daily | Outreach (market/plan.md, decision ~2026-12-19) | 5 messages a day. Once the fix lands, use "a 10-line kernel got a PASS from our own referee; here's how we closed it" as the hook. |

GPU-only items (#17–#22, ideas #10, #11, #17) move to the next T4 session. Until they run, they stay tagged **[guess]**.
