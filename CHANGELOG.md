# Changelog

## Unreleased

- Fix false positive: outputs whose float64 golden is rounding noise (true answer exactly 0, e.g. LayerNorm dx at N=1) are reported as "not judged" instead of failing (docs/tolerance.md)
- First T4 session: triton_rmsnorm passes; Liger audit triaged in findings/ (layer_norm N=1 grad is a kassay false positive; relu_squared NaN and dyt tiny-grad are open leads)
- Gradient checking (`--grad`), `--dtypes`, `--json-out`
- Normwise error metric (fixes false failures on cancellation-heavy outputs such as softmax gradients)
- Fix: crash comparing size-1 tensors with non-unit stride
- Liger-Kernel audit (`audit/liger.py`) and Colab/Kaggle GPU notebook
- Project process: ROADMAP.md, CONTRIBUTING.md, findings/
- `docs/tolerance.md`: the error model and pass rule, with measured softmax-gradient numbers

## 0.1.0

- Initial checker, CLI, `@verify`, `assert_correct`, `kassay gen`
