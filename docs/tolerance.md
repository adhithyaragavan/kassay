# How kassay decides "correct"

Low-precision kernels are never exact, so "correct" has to mean "about as accurate as a trusted implementation." This page explains how kassay measures that, and why.

## The three runs

For every test case kassay runs:

1. **Golden:** the reference in float64 on CPU. This is the answer we treat as true.
2. **Reference:** the same reference in the case dtype (fp32, fp16, bf16) on the device under test. This shows how accurate a trusted implementation can be in that dtype on that hardware.
3. **Candidate:** the kernel under test, same inputs, same device.

## The error metric: normwise relative error

```
error(out) = max |out - gold| / max |gold|      (over elements that are finite in all three)
```

Both maxima are taken over the whole output tensor, not per element. If `gold` is all zeros, the error is the absolute `max |out|`.

## The pass rule

```
pass  iff  error(candidate) <= max(slack * error(reference), floor[dtype])
```

- `slack` defaults to **4**. A candidate may be up to 4x less accurate than PyTorch's own result in the same dtype. That leaves room for a different accumulation order, fused ops and approximate intrinsics. It is still small enough to catch accumulating in the wrong dtype, a dropped term, or a wrong epsilon.
- `floor` keeps the rule from demanding bit-exactness when the reference happens to be exact (for example, the output is just a copy of the input):

  | dtype    | floor   | machine eps | floor in ulps |
  |----------|---------|-------------|---------------|
  | float32  | 1e-5    | 1.19e-7     | ~84           |
  | float16  | 2e-3    | 9.77e-4     | ~2            |
  | bfloat16 | 1.6e-2  | 7.81e-3     | ~2            |
  | float64  | 1e-12   | 2.22e-16    | ~4500         |

  The fp32 floor is generous on purpose. Fast fp32 kernels often use TF32 or fused approximate math, which is not a bug, and a normwise error of 1e-5 is still far below what a real fp32 bug produces.

Separate from the error check:

- **Non-finite outputs** fail when the golden answer and the reference are both finite there (overflow or bad masking).
- **Expected NaN/inf** (the inputs contained NaN/inf) must match either the golden or the reference behaviour.
- **Integer and bool outputs** must match exactly.
- **Shape and dtype** must match the reference exactly.

## Why normwise and not elementwise

Elementwise relative error (`|out - gold| / |gold|` per element, which is what `torch.allclose` tests in spirit) gives false failures on any output computed by cancellation: elements that are the difference of two nearly equal numbers end up near zero. Those elements have huge relative error in every correct low-precision implementation, PyTorch's included.

### Example: the softmax gradient

`dx = y * (g - sum(g * y))` subtracts two nearly equal quantities for most elements. Measured with PyTorch's own `torch.softmax` backward, input `(64, 1000)`, seed 0, CPU (script below):

| dtype    | max elementwise rel. error | median elementwise | normwise | `torch.allclose` vs float64 |
|----------|----------------------------|--------------------|----------|-----------------------------|
| float32  | 3.1e-4                     | 1.2e-7             | 1.5e-7   | True                        |
| float16  | 1.0                        | 2.7e-4             | 7.1e-4   | **False**                   |
| bfloat16 | 17.4                       | 2.1e-3             | 4.2e-3   | **False**                   |

PyTorch's own fp16 gradient has an element that is 100% wrong, and its bf16 one has an element 1740% wrong, yet both are correct implementations. An elementwise rule would reject PyTorch itself. The normwise error stays at a small multiple of machine epsilon, so it separates "correct but inexact" from "wrong."

The trade-off: a normwise metric can miss a bug confined to small-magnitude elements. kassay offsets this with the `tiny_magnitude` and `zeros` cases, where the small elements are the whole output.

<details><summary>Script</summary>

```python
import torch
torch.manual_seed(0)
x64 = torch.randn(64, 1000, dtype=torch.float64)
g64 = torch.randn(64, 1000, dtype=torch.float64)

def grad(x, g):
    x = x.detach().requires_grad_(True)
    y = torch.softmax(x if x.dtype == torch.float64 else x.float(), -1).to(x.dtype)
    (dx,) = torch.autograd.grad(y, x, g)
    return dx.double()

gold = grad(x64, g64)
for dt in (torch.float32, torch.float16, torch.bfloat16):
    r = grad(x64.to(dt), g64.to(dt))
    nz = gold.abs() > 0
    elem = ((r - gold).abs() / gold.abs())[nz]
    norm = (r - gold).abs().max() / gold.abs().max()
    print(dt, elem.max().item(), elem.median().item(), norm.item())
```

</details>

## Why compare against the reference's own error

A fixed tolerance per dtype is either too loose for easy ops (elementwise ops are accurate to ~1 ulp) or too tight for hard ones (long reductions, cancellation). The reference's own error adapts to the op, the shape and the input values automatically. The float64 golden keeps the comparison honest: the candidate is measured against the true answer, not against a reference that might share its rounding.

This is also why references must use `kassay.upcast` and not `.float()`. `.float()` would silently turn the float64 golden run into a float32 one.

## Changing a tolerance

Don't, unless you can explain here why the current value rejects a correct implementation. Loosening a tolerance hides bugs. Any change to `slack`, `ERROR_FLOOR` or the metric must:

1. come with the correct implementation it was rejecting (added to `tests/known_good/`), and
2. come with a planted-bug kernel that is still caught afterwards, and
3. be recorded in this file with the reason.

### Change log

- Elementwise to normwise metric: fixed false failures on softmax gradients (example above).
