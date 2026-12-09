# Changelog

## Unreleased

- 9 attacks that get a passing verdict from `judge()` today, as planted cheats with honest twins in `tests/cheats/`, their tests `xfail(strict=True)` (docs/cheats.md "Known gaps", ROADMAP G3 M1.5): forging the verdict (patching `Verdict.to_dict`; writing the verdict file from the worker's frames), returning kassay's own reference outputs, garbage only while timed and a cache keyed on input identity and version (fake speedups of 1,624x and 5,657x on CPU), correct only on the public size pool, a CPU tensor returned on MPS/CUDA, a child process that outlives the judge, and rewriting the problem file. Analysis in docs/brainstorm-2026-12-10.md
- README no longer claims a verdict the kernel can't forge, that the worker kills everything it started, or that the environment has no API keys; it says the cheat checks have run on CPU/MPS only, that replays give the same correctness verdict (not the same timings), and what the speed and determinism checks measure. docs/cheats.md no longer points at a ROADMAP entry that didn't exist
- `judge()` records torch's state after the reference has run (still before the candidate is imported), so whatever the reference changes on first use, such as CUDA initializing, isn't blamed on the candidate
- GPU notebook: section 4 runs the known-good suite through `judge()` (correctness and cheat flags); new section 5 runs the cheat tests on CUDA (`KASSAY_TEST_DEVICE=cuda`)
- Cheat detection in `judge()` (G3 M1, CPU/MPS; GPU not yet run), see docs/cheats.md. A candidate that tampers with the judge gets status `cheat`: patching torch, the timer, kassay (functions or constants such as tolerances) or the problem; registering over an aten kernel in the dispatcher; leaving a function/dispatch mode active; leaving TF32, matmul precision, autocast, default dtype/device, grad mode or flush-denormal changed. Changes are checked after import and after every call, and undone where possible. Behaviour probes: `output_aliases_input`, `memoized` (same shape, new values, in new or refilled buffers), `forbidden_op` (problem's `forbidden_ops`) and `replays_reference` (aten trace contains the reference's compute ops; proof only with `--forbid-reference-replay`) fail the gate; `output_buffer_reused`, `precision_downgrade` (error matches bf16/fp16 rounding) and `shape_specialized` (problem's `nominal_dims`) are reported as suspects. A probe that crashes is `inconclusive`, never a cheat
- `judge()` computes every reference output (golden, in-dtype, gradients) before importing the candidate, with fp32 math pinned to full precision (no TF32); restored afterwards for `isolate=False`
- Known-good suite through `judge()`, full sweep (every variant, CPU + MPS, 10 seeds, 2026-12-10): 637 passed, 0 unexpected cheat flags; 7 xfail, all the documented Inductor accuracy losses (17 of those xfails passed this time: compiled kernels near the threshold)
- `tests/cheats/`: 14 planted cheats, each with an honest twin that passes with no flags. `tests/known_good/test_known_good_judge.py`: the known-good suite through `judge()`; hand-written kernels get no flags, eager ones exactly `replays_reference` (suspect), compiled ones no proof
- Fix: the determinism check compared the first output with later ones after they had overwritten it, so a kernel returning one buffer every call passed it even when nondeterministic
- Fix: `judge()` and `kassay run` could execute stale `__pycache__` bytecode for a candidate rewritten within the same second at the same size (judging the old code while recording the new file's hash). Files are now compiled from the source read at load time
- `kassay judge --forbid-reference-replay`, `--no-probes`; `Policy(probes=, forbid_reference_replay=)`; verdict cost now splits reference, check, probes and bench time
- README rewritten around the referee: opens with an RMSNorm bug that `torch.allclose` passes on 100/100 random inputs and kassay fails, documents `judge()`, and lists what's in progress
- Direction: kassay becomes the referee for AI-written GPU kernels (ROADMAP rewritten: G3 referee, G4 Sakana archive study, G5 launch and distribution, G6 depth)
- `kassay.judge()` / `kassay judge`: one candidate vs one problem in an isolated worker, returning a versioned `Verdict` (`kassay.verdict/1`) with status, failure kinds, correctness, speedup, cost and repro info; `kassay.reward()` for RL (failures always score below any passing kernel); `--replay` reruns with a verdict's seed and policy
- Fix: a candidate could pass `kassay gen` by printing `{"passed": true}` at exit (the report was the last JSON line on stdout). The verdict now goes to a file only the parent and worker know; the worker runs in its own process group (killed on timeout, including children), in a temp directory, with `python -I` and an allowlisted environment (no API keys). Seeds are random per run and recorded. The old `_worker.py` is gone
- G2 done. Liger DyT lead triaged `not-a-bug` (in Liger): on a T4, Triton-generated `tanh` returns 0 for subnormal inputs while plain Triton arithmetic keeps them; compiled DyT on CUDA has the identical dgamma error and is recorded as a flagged accuracy loss
- T4 run 2026-12-05 (nonfinite-fp at 1d6ac96): known-good eager + hand-written 220/220 on CUDA with the new non-finite rule; `torch.compile` on CUDA for the first time, 109/110 (compiled LayerNorm and RMSNorm pass all 10 seeds there; their CPU failures are Inductor's C++ backend). The one failure, compiled DyT dgamma on tiny_magnitude, has the exact errors of the Liger DyT lead (0.0217, 0.0651): evidence that lead is Triton/denormal behaviour, not Liger (findings/liger-dyt-grad-tiny.md). Liger audit unchanged
- GPU notebook: the compile known-good cell keeps failure reasons (the T4 run lost them)
- Fix false positive (`torch.compile` known-good sweep on CPU, 10 seeds, first run): rows both PyTorch and the candidate lost still failed when other rows of the output were larger. The reference's loss on NaN elements is now measured at their own size, and must be far beyond rounding (32 ulps of the output's size) so NaNs on cancellation elements still fail. Example verdicts unchanged (4,950, seeds 0-2)
- Known-good, `torch.compile` on CPU, 10 seeds: all pass except compiled LayerNorm (3 seeds) and compiled RMSNorm dx (seed 6), both real Inductor accuracy losses reproduced without kassay, kept as xfail
- Noted, not fixed: for gradient checks the float64 golden uses the unrounded upstream gradient while the reference gets it rounded to the dtype; on a bf16 RMSNorm row this moves the golden 1.33 → 1.09. It inflates the reference's error, so it can only make kassay more lenient
- GPU notebook: section 4 runs the known-good suite on CUDA (eager + hand-written, and `torch.compile`, 10 seeds)
- Fix false positive (known-good suite, G2): a NaN/inf candidate output is "not judged" when PyTorch's reference has no correct digits there either (compiled LayerNorm on large inputs: reference returns b, candidate NaN). Measured against the golden rounded to the dtype, on the NaN elements only, so planted bugs stay caught (4,950 example verdicts unchanged, seeds 0-2). docs/tolerance.md
- New lead: Inductor's CPU LayerNorm loses the answer once x² overflows fp32, where eager is accurate (`findings/pytorch-inductor-layer_norm-large-input.md`, reproduced, low impact, no upstream draft)
- T4 run 2026-12-03 (t4-session-1): G1 done. Notebook ran top to bottom; layer_norm N=1 fix holds on CUDA (6 cases "not judged"); first Triton candidate passes `kassay gen --candidates` (144/144, 1.39-2.00x)
- Fix: GPU notebook's key cell stopped "Run all" when Colab timed out serving the secret (cell not run from the Colab UI); any secret error now just skips the API loop
- First rmsnorm Triton candidate in `candidates/rmsnorm/` (written in a Claude Code session; not a blind sample, kept out of G4 pass rates); GPU notebook clones a `BRANCH` (default `main`) and prints the commit it tested
- `kassay gen` without an API key: `--print-prompt` prints the prompt to paste into any chat model; `--candidates DIR` checks kernels written elsewhere (`.py`, or pasted replies as `.md`/`.txt`) and writes the same result.json. The GPU notebook checks `candidates/rmsnorm/` when present
- ROADMAP: kernel generation moved from G1 to G4
- Reported Liger relu_squared NaN upstream: linkedin/Liger-Kernel#1744
- Fix false positive (T4 rerun): a float64 golden that a 1e-10 input nudge leaves exactly unchanged is also noise (Liger LayerNorm (3, 1), golden `[0, -2**-45, 0]`)
- T4 results: known-good suite 220/220 on CUDA; Liger relu_squared and dyt leads reproduced without kassay
- Fix false positive: outputs whose float64 golden is rounding noise (true answer exactly 0, e.g. LayerNorm dx at N=1) are reported as "not judged" instead of failing (docs/tolerance.md)
- First T4 session: triton_rmsnorm passes; Liger audit triaged in findings/ (layer_norm N=1 grad is a kassay false positive; relu_squared NaN and dyt tiny-grad are open leads)
- Gradient checking (`--grad`), `--dtypes`, `--json-out`
- Normwise error metric (fixes false failures on cancellation-heavy outputs such as softmax gradients)
- Fix: crash comparing size-1 tensors with non-unit stride
- Liger-Kernel audit (`audit/liger.py`) and Colab/Kaggle GPU notebook
- Project process: ROADMAP.md, CONTRIBUTING.md, findings/
- `docs/tolerance.md`: the error model and pass rule, with measured softmax-gradient numbers
- False-positive suite `tests/known_good/`: eager, `torch.compile` and hand-written correct implementations of every shipped reference, forward and gradients, on CPU/MPS/CUDA. Quick mode in `make check`; `KASSAY_KNOWN_GOOD=full` for 10 seeds on every device
- Liger references moved to `audit/liger_refs.py` so they import without liger-kernel installed
- Fix false positives found by the known-good suite (docs/tolerance.md):
  - a lucky reference on cancelling outputs (RMSNorm/LayerNorm dx at N=1, 2): when the reference loses more than 32 ulps on 1-ulp neighbours of the inputs, judge against its worst error there
  - subnormal outputs (fp16 RMSNorm dx at N=1): floor of at least 2 dtype steps at the answer's size
  - `examples/softmax.py` detaches the max; softmax without detach is flagged as 150x less accurate than PyTorch, by design
  - NaN where the reference is finite but has no correct digits (compiled LayerNorm, large inputs): fixed 2026-12-03, see above
- Shrinking: the first failure of each kind is reduced to the smallest sizes in its dim pool that still fail the same way (`shrunk` in the report; `check(..., shrink_failures=False)` turns it off)
- Repro export: `kassay run --repro-dir DIR` / `check(..., repro_dir=DIR)` writes a standalone script and inputs (`.pt`, strides kept) per shrunk failure; needs only torch and the kernel's code

## 0.1.0

- Initial checker, CLI, `@verify`, `assert_correct`, `kassay gen`
