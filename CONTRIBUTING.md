# Contributing

## The loop for every change

1. **Pick** the lowest unfinished item in [ROADMAP.md](ROADMAP.md), or an open issue.
2. **Branch:** `git switch -c <short-name>`.
3. **Test first.** Write the test that fails without your change:
   - new check: a planted-bug kernel it must catch **and** a correct kernel it must pass
   - bug fix: a regression test that reproduces the bug
4. **Implement** the smallest change that makes the test pass.
5. **`make check`** (lint + tests). It must pass locally before you push.
6. **GPU-only change?** Run `notebooks/gpu_session.ipynb` on a T4 and paste the relevant output into the PR.
7. **Update** ROADMAP.md checkboxes and CHANGELOG.md in the same PR.
8. **Open a PR** and wait for green CI. One logical change per PR.

## Rules that keep the checker trustworthy

- **Every new check ships with both directions:** a kernel it catches and a correct kernel it passes. A check without a known-good test is not merged.
- **A new cheat probe** goes in `tests/cheats/cheat_kernels.py` as a planted cheat with an honest twin, and must keep `tests/known_good/test_known_good_judge.py` clean (run it with `KASSAY_KNOWN_GOOD=full`).
- **Never loosen a tolerance to make a test pass** without writing down why in `docs/tolerance.md`. Loosening hides bugs.
- **A false positive is a P0 bug.** Fix it before adding features.
- **References must use `kassay.upcast`**, not `.float()`, so the float64 golden run stays float64.

## Layout

```
src/kassay/
  spec.py      TensorSpec / T(): symbolic input descriptions
  fuzz.py      test-case generation (edge sizes, layouts, special values)
  compare.py   error model: normwise error vs float64 golden, slack vs reference
  check.py     check(): runs cases, mutation, determinism, gradients, bench
  bench.py     timing
  registry.py  @verify
  cli.py       kassay run / kassay gen
  judge.py     judge() -> Verdict: one candidate vs one problem in an isolated worker (_judge_worker.py)
  kernelbench.py  KernelBench tasks (Model, get_inputs) and ModelNew / Sakana .cu candidates for judge()
  buildcache.py  extension candidates compiled ahead of judge(), for judge(build_cache=)
  integrity.py tampering checks for judge(): torch/kassay attributes and classes, dispatcher, numerics flags
  tripwire.py  audit-hook tripwire in the judge worker: frame/gc reads, writes, escaping processes
  cheats.py    behaviour probes for judge(): replayed reference, aliasing, memoization, labels
  optrace.py   aten op traces (TorchDispatchMode) for the replay and forbidden-op probes
  gen.py       LLM generation loop, judging each candidate with judge()
examples/      kernels with planted bugs (the demo, and the test suite's targets);
               examples/judge/ holds the candidates the guides judge
problems/      problem files (for kassay judge and kassay gen)
audit/         checks of third-party kernel libraries
findings/      triaged results of audits
tests/         pytest suite (CPU); tests/cheats/ planted cheats with honest twins
```

## Commands

```bash
make dev      # venv + editable install with dev deps
make check    # ruff + pytest
make examples # run the planted-bug examples on the best local device
make package  # build the PyPI package and use it from a clean venv (needs pip install -e '.[release]')
```
