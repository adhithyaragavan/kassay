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
- False-positive suite `tests/known_good/`: eager, `torch.compile` and hand-written correct implementations of every shipped reference, forward and gradients, on CPU/MPS/CUDA. Quick mode in `make check`; `KASSAY_KNOWN_GOOD=full` for 10 seeds on every device
- Liger references moved to `audit/liger_refs.py` so they import without liger-kernel installed
- Fix false positives found by the known-good suite (docs/tolerance.md):
  - a lucky reference on cancelling outputs (RMSNorm/LayerNorm dx at N=1, 2): when the reference loses more than 32 ulps on 1-ulp neighbours of the inputs, judge against its worst error there
  - subnormal outputs (fp16 RMSNorm dx at N=1): floor of at least 2 dtype steps at the answer's size
  - `examples/softmax.py` detaches the max; softmax without detach is flagged as 150x less accurate than PyTorch, by design
  - still open: NaN where the reference is finite but has no correct digits (compiled LayerNorm, large inputs)

## 0.1.0

- Initial checker, CLI, `@verify`, `assert_correct`, `kassay gen`
