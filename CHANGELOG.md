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
- Known false positives found by the suite (open, recorded as xfail with the analysis in `KNOWN_FALSE_POSITIVES`; each fix changes what `compare.py` accepts, so they wait for a decision):
  - non-finite rule fails a NaN candidate when the reference is finite but has no correct digits (compiled LayerNorm forward on CPU, reference error 0.94)
  - fp32 floor 1e-5 vs ordinary rounding when the reference is unusually accurate: softmax that subtracts the max under autograd (hits `examples/softmax.py`'s own `softmax_stable`), compiled DyT d_alpha (256k-term sum, condition ~3800)
  - RMSNorm/LayerNorm grads at N=1 (and LayerNorm N=2): cancellation with condition 1e5-3e6, 4x slack over one noise sample of the reference (see findings/liger-layer_norm-grad-n1.md)

## 0.1.0

- Initial checker, CLI, `@verify`, `assert_correct`, `kassay gen`
