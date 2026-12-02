# kassay

*Kernel assay: test GPU kernels the way an assay tests metal.*

**pytest for GPU kernels.** Fuzz-test a custom kernel (Triton, CUDA, or plain PyTorch) against a reference implementation, and generate kernels with an LLM that are only accepted once they pass.

Most kernels are checked with one `torch.allclose` on one random input. That misses the bugs that matter in production: odd sizes, strided inputs, NaN/inf handling, overflow in fp16 accumulators, in-place writes to inputs, and nondeterminism. kassay checks all of those in one call.

```python
from kassay import T, upcast, verify

def reference(x, w, eps=1e-6):
    xf = upcast(x)  # like x.float(), but keeps float64 so the golden run stays exact
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)

@verify(reference=reference, inputs=[T("B", "N"), T("N")], kwargs={"eps": 1e-6})
def my_rmsnorm(x, w, eps=1e-6):
    ...  # your Triton / CUDA / torch kernel
```

```
$ kassay run examples/rmsnorm.py
PASS  rmsnorm.rmsnorm_correct  (132/132 cases passed on mps, 0 skipped)
FAIL  rmsnorm.rmsnorm_low_precision_accumulate  (...)
  x large_magnitude: 4 failing
      large_magnitude float16 [(...)]: 64 NaN/inf outputs where the correct result is finite (overflow or bad masking?)
```

## What it checks

| Check | How |
|---|---|
| **Accuracy** | The reference is run in float64 on CPU (the true answer) and in the test dtype (how accurate a trusted implementation is). The candidate passes if its normwise error (max abs error / max abs value) is within `slack` (default 4x) of the reference's own error, with a small floor per dtype. No hand-tuned `atol`/`rtol`. |
| **Edge sizes** | Every symbolic dim is tried at 1, primes, powers of two and their neighbours (tile boundaries). |
| **Layouts** | Strided (non-contiguous) inputs. |
| **NaN / inf** | Injected into inputs; the candidate must propagate them like the reference does, and must not produce them where the true answer is finite. |
| **Magnitude** | Very large values (overflow in low-precision accumulators) and very small ones (subnormals). |
| **Zeros** | Catches division-by-zero and misplaced epsilons. |
| **In-place writes** | Fails if the candidate modifies its inputs. |
| **Determinism** | Identical inputs must give bitwise-identical outputs across runs (catches races and unordered atomics). |
| **Gradients** (`--grad`) | Backward pass checked the same way, for every floating-point input, with a random upstream gradient. |
| **Shrinking** | The first failure of each kind is reduced to the smallest sizes (from the dim's pool) that still fail the same way. |
| **Repro scripts** (`--repro-dir`) | Each shrunk failure is written out as a standalone script plus its inputs; it needs only torch and your kernel's code, not kassay. |
| **Speed** (`--bench`) | Median time against the reference on the largest case per dtype. |

## Run on a free GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adhithyaragavan/kassay/blob/main/notebooks/gpu_session.ipynb)

`notebooks/gpu_session.ipynb` runs the Triton example, the Liger-Kernel audit (`audit/liger.py`) and kernel generation on a free Colab or Kaggle T4.

## Use

```bash
pip install -e '.[dev]'           # add [triton] on NVIDIA machines, [gen] for generation
kassay run examples/*.py     # exit code 1 if anything fails, so it drops straight into CI
kassay run my_kernels.py --bench --grad --dtypes float32,float16 --json-out report.json
kassay run my_kernels.py --repro-dir repros/   # then: python repros/<kernel>__<kind>_<dtype>.py [device]
```

Inside pytest:

```python
from kassay import assert_correct, T
assert_correct(my_kernel, reference, [T("B", "N"), T("N")], kwargs={"eps": 1e-6})
```

## Generate kernels (verified)

```bash
pip install -e '.[gen]'
export ANTHROPIC_API_KEY=...
kassay gen problems/rmsnorm.py --backend triton --rounds 5
```

Each round the model writes a kernel, kassay checks it in a separate process, and the full failure report goes back to the model. Only kernels that pass every check are eligible, and the fastest one is reported. Every attempt is saved to `kassay_out/`. Generated code runs on your machine with your permissions (process isolation, not a sandbox).

No API key? Generate anywhere and check here:

```bash
kassay gen problems/rmsnorm.py --print-prompt > prompt.txt     # paste into any chat model
# save each reply as candidates/rmsnorm/<name>.md (or just the code as <name>.py)
kassay gen problems/rmsnorm.py --candidates candidates/rmsnorm --model "<who wrote them>"
```

Each candidate is checked the same way and `kassay_out/result.json` has the same format as the API loop. To iterate, paste a candidate's `summary` from `result.json` back into the chat.

## Goals

- [x] Core checker: differential fuzzing against a float64 golden result, dtype-aware tolerance, NaN/inf, layout, mutation and determinism checks
- [x] CLI and pytest integration
- [x] LLM generation loop that rejects incorrect kernels
- [x] Backward-pass (gradient) checking
- [ ] Run it on kernels from popular open-source repos and publish what it finds
- [ ] Public leaderboard: how often generated kernels are fast but silently wrong, per model and op
- [ ] GitHub Action for CI
- [ ] Harder ops: attention decode, quantized (fp8 / int4) matmul, fused MoE routing
- [ ] Shrinking: reduce a failing case to the smallest input that still fails
- [ ] CUDA C++ / inline-extension examples

## License

Apache-2.0
