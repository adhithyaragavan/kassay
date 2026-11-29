# Changelog

## Unreleased

- Gradient checking (`--grad`), `--dtypes`, `--json-out`
- Normwise error metric (fixes false failures on cancellation-heavy outputs such as softmax gradients)
- Fix: crash comparing size-1 tensors with non-unit stride
- Liger-Kernel audit (`audit/liger.py`) and Colab/Kaggle GPU notebook
- Project process: ROADMAP.md, CONTRIBUTING.md, findings/

## 0.1.0

- Initial checker, CLI, `@verify`, `assert_correct`, `kassay gen`
