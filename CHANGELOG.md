# Changelog

## Unreleased

- Gradient checking (`--grad`), `--dtypes`, `--json-out`
- Normwise error metric (fixes false failures on cancellation-heavy outputs such as softmax gradients)
- Fix: crash comparing size-1 tensors with non-unit stride
- Liger-Kernel audit (`audit/liger.py`) and Colab/Kaggle GPU notebook
- Project process: ROADMAP.md, CONTRIBUTING.md, findings/
- Shrinking: the first failure of each kind is reduced to the smallest sizes in its dim pool that still fail the same way (`shrunk` in the report; `check(..., shrink_failures=False)` turns it off)
- Repro export: `kassay run --repro-dir DIR` / `check(..., repro_dir=DIR)` writes a standalone script and inputs (`.pt`, strides kept) per shrunk failure; needs only torch and the kernel's code

## 0.1.0

- Initial checker, CLI, `@verify`, `assert_correct`, `kassay gen`
