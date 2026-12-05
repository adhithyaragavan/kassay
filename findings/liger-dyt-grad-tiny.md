# liger: dyt dgamma ~2-7% off for inputs near the fp32 denormal range

- **Status:** reproduced
- **Library / version:** liger-kernel 0.8.5
- **Environment:** Colab T4 (sm 7.5), torch 2.14.1+cu130, triton 3.8.0, liger-kernel 0.8.5
- **kassay command:** `kassay run audit/liger.py --grad --dtypes float32,float16`
- **Failure kind:** grad/tiny_magnitude

## What kassay reported

```
x grad/tiny_magnitude: 2 failing
    tiny_magnitude float32 [(4097, 64), (1,), (64,), (64,)]: grad output[2] error 0.0217 > allowed 1e-05 (reference's own error 1.23e-07)
    tiny_magnitude float32 [(31, 1000), (1,), (1000,), (1000,)]: grad output[2] error 0.0651 > allowed 1e-05 (reference's own error 1.13e-07)
```

output[2] is d/d(gamma) = sum over rows of `dy * tanh(alpha * x)`. kassay's tiny_magnitude inputs are ~16 * finfo(fp32).tiny ≈ 2e-37, so `tanh(alpha*x) * dy` lands in the denormal range. Hypothesis: the Triton kernel flushes denormals to zero (FTZ) while PyTorch's CUDA kernels keep them. The forward pass and dx pass.

## Standalone repro (torch + library only)

```python
import torch
from liger_kernel.transformers.functional import liger_dyt
torch.manual_seed(0)
tiny = torch.finfo(torch.float32).tiny
x = (torch.randn(31, 1000, dtype=torch.float64) * tiny * 16).float().cuda()
alpha = torch.tensor([0.5], device="cuda")
gamma, beta, dy = torch.randn(1000, device="cuda"), torch.randn(1000, device="cuda"), torch.randn(31, 1000, device="cuda")

def grads(f, dt):
    ts = [t.to(dt).clone().requires_grad_() for t in (x, alpha, gamma, beta)]
    return torch.autograd.grad(f(*ts), ts, dy.to(dt))

ref = lambda x, a, g, b: g * torch.tanh(a * x) + b
gold = grads(ref, torch.float64)[2]
for name, f in (("torch fp32", ref), ("liger fp32", liger_dyt)):
    d = grads(f, torch.float32)[2].double()
    print(name, "normwise error", ((d - gold).abs().max() / gold.abs().max()).item())
prod = (dy * torch.tanh(alpha * x)).abs()
print("share of dy*tanh(ax) terms below fp32 tiny:", ((prod < tiny) & (prod > 0)).float().mean().item())
```

Output (T4, 2026-11-30):

```
torch fp32 normwise error 1.1164485513397633e-07
liger fp32 normwise error 0.03484283975111879
share of dy*tanh(ax) terms below fp32 tiny: 0.25509676337242126
```

- 25% of the terms that sum into dgamma are denormal. Liger is 3.5% off, while PyTorch is at fp32 rounding.
- That is consistent with Liger's Triton kernel flushing denormals to zero. Not proven: flushing all denormal terms might not give exactly 3.5%.
- kassay shrank the failure to `(1, 16)` (error 9.6e-4).

## Same error from `torch.compile` (T4, 2026-12-05)

The known-good suite's `torch.compile` DyT (plain `gamma * tanh(alpha * x) + beta`, compiled by Inductor to Triton, no Liger code) fails on exactly the same cases with exactly the same errors:

```
tiny_magnitude float32 [(4097, 64), (1,), (64,), (64,)]: grad output[2] error 0.0217 > allowed 1e-05 (reference's own error 1.23e-07)
tiny_magnitude float32 [(31, 1000), (1,), (1000,), (1000,)]: grad output[2] error 0.0651 > allowed 1e-05 (reference's own error 1.13e-07)
```

(`KASSAY_KNOWN_GOOD=full pytest tests/known_good -k "liger.dyt and compile and cuda and seed0"`, branch nonfinite-fp at 1d6ac96.) On CPU, where Inductor emits C++, compiled DyT has no such error. So the cause is very likely below Liger, in how Triton-generated code handles denormals on NVIDIA, not in Liger's kernel.

## Triage

1. Reproduces without kassay: **yes** (above).
2. Our reference matches what the library promises: yes, DyT is `gamma * tanh(alpha * x) + beta`.
3. Documented limitation: pending. Not found in Triton's docs (searched 2026-12-05); NVIDIA's fast-math intrinsics differ per op on flushing. Next: a direct FTZ test on the T4 (multiply a subnormal by 0.5 in a Triton kernel, and look for `.ftz` in the PTX).
4. Realistic input? Very unlikely. Activations around 1e-37 don't occur in real models. Probably `not-a-bug` on impact grounds, once FTZ is confirmed as the cause.
5. Existing upstream issue: pending
