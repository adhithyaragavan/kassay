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

## G3. First real findings

- [x] Audit Liger-Kernel (`audit/liger.py`; T4, liger-kernel 0.8.5, 2026-11-30)
- [ ] Audit one more library: Unsloth, FlagGems, or the kernels in vLLM/SGLang
- [~] Every lead triaged with the process in `findings/README.md` (relu_squared: reported, #1744; dyt: not-a-bug in Liger, Triton's tanh returns 0 for subnormal inputs and `torch.compile` has the identical error)
- [~] At least one confirmed bug reported upstream with a minimal repro (drafted by Claude, posted by you) (relu_squared NaN: linkedin/Liger-Kernel#1744, awaiting maintainer)

**Done when:** a maintainer has confirmed at least one bug kassay found, or every lead is triaged and the audit honestly found nothing (that's a valid outcome too, worth a short write-up).

## G4. Generated-kernel benchmark

The headline result: how often are LLM-written kernels fast but silently wrong?

- [x] Generation works without an API key: `kassay gen --print-prompt` gives the exact prompt, `--candidates DIR` checks kernels written anywhere (pasted replies or `.py`), same result.json as the API loop (CPU-tested)
- [x] `kassay gen problems/rmsnorm.py` (API loop or `--candidates`) produces at least one Triton kernel that passes on a T4 (2026-12-03: `candidates/rmsnorm/claude_code_session_1.py`, 144/144, 1.39x fp32 / 2.00x fp16 / 1.88x bf16; written in a Claude Code session, so not a blind sample)
- [ ] `problems/` grows to about 10 ops: RMSNorm, LayerNorm, softmax, SwiGLU, GeGLU, RoPE, cross-entropy, attention decode, int8 matmul, top-k
- [ ] `kassay bench-gen` runs every problem for N attempts per model and writes `results/<date>/results.json`
- [ ] Report: pass rate, the share that pass `torch.allclose` but fail kassay, and speedups of verified kernels, broken down by failure kind
- [ ] Results reproducible from the committed problem files and seeds
- [ ] Blog post / write-up

**Done when:** someone else can rerun the benchmark from the README and get the same table, within run-to-run variation.

## G5. Easy to adopt

- [ ] Published on PyPI (`pip install kassay`)
- [ ] GitHub Action: `uses: adhithyaragavan/kassay-action@v1`
- [ ] pytest plugin: `pytest --kassay` collects `@verify` kernels
- [ ] Docs: quickstart, writing a reference, reading a report

**Done when:** an external project uses kassay in its CI.

## G6. Depth

- [ ] Attention (prefill and decode, with masks and GQA)
- [ ] Quantized matmul (fp8, int4) with tolerances that account for quantization
- [ ] Fused MoE routing
- [ ] CUDA C++ / `load_inline` example
- [ ] Multi-GPU / tensor-parallel ops (stretch)

**Done when:** each op has a reference, a known-good implementation and at least one planted-bug example that kassay catches.

---

## Rules for changing this file

- Add a goal only together with its "done when" test.
- Check a box only after its test passes, in the same commit as the change.
- If a goal turns out wrong, rewrite it rather than leaving it stale.
