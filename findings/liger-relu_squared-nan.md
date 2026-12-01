# liger: relu_squared maps NaN inputs to a non-NaN output

- **Status:** reported (https://github.com/linkedin/Liger-Kernel/issues/1744, 2026-12-01)
- **Library / version:** liger-kernel 0.8.5
- **Environment:** Colab T4 (sm 7.5), torch 2.14.1+cu130, triton 3.8.0, liger-kernel 0.8.5
- **kassay command:** `kassay run audit/liger.py --grad --dtypes float32,float16`
- **Failure kind:** special_values (forward)

## What kassay reported

```
x special_values: 4 failing
    special_values float32 [(3, 16)]: 1 outputs fail to propagate NaN/inf from the inputs
    special_values float32 [(16, 2)]: 1 outputs fail to propagate NaN/inf from the inputs
    special_values float16 [(2, 127)]: 3 outputs fail to propagate NaN/inf from the inputs
    special_values float16 [(16, 64)]: 16 outputs fail to propagate NaN/inf from the inputs
```

The failing counts match exactly the number of NaNs kassay plants (`max(1, numel // 64)`), and ±inf seem to be fine. The likely cause is a `tl.maximum(x, 0)` / `tl.where(x > 0, ...)`-style ReLU, which returns 0 for NaN. `torch.relu(nan)` is NaN.

## Standalone repro (torch + library only)

```python
import torch
from liger_kernel.transformers.functional import liger_relu_squared
x = torch.tensor([[1.0, -1.0, float("nan"), float("inf"), float("-inf")]], device="cuda")
print("liger:", liger_relu_squared(x))
print("torch:", torch.relu(x).pow(2))
```

Output (T4, 2026-11-30):

```
liger: tensor([[1., 0., 0., inf, 0.]], device='cuda:0')
torch: tensor([[1., 0., nan, inf, 0.]], device='cuda:0')
```

kassay's shrunk case: `special_values float32 [(1, 3)]`, repro script written by `--repro-dir`.

## Root cause

`src/liger_kernel/ops/relu_squared.py` (v0.8.5) computes `relu_x = tl.maximum(x_row, 0)` in both the forward and the backward kernel. Triton's `maximum` defaults to `propagate_nan=PropagateNan.NONE`. Triton's `semantic.py` lowers that to `maxnumf`, which returns the non-NaN operand, so NaN becomes 0. `PropagateNan.ALL` lowers to `maximumf`, which propagates NaN. Triton's docs give the default but don't say what it does with NaN.

The backward has the same call, so it should also give dx = 0 where torch gives NaN. That conclusion is from reading the source only: kassay skips gradients on NaN cases.

## Triage

1. Reproduces without kassay: **yes** (T4, liger-kernel 0.8.5, torch 2.14.1, triton 3.8.0). NaN maps to 0; ±inf are fine.
2. Our reference matches what the library promises: **yes**. Liger's own test (`test/transformers/test_relu_squared.py`) uses `torch.square(torch.nn.functional.relu(x))` as its reference, the same as ours, but only tests random normal inputs.
3. Documented limitation: **no**. Neither the op, the module, nor Triton's `maximum` docs say NaN becomes 0.
4. Realistic input? Only once something upstream has already produced NaN (divergence, a bad batch). Then this layer hides it: activations, and probably gradients, become 0 instead of NaN, so the NaN that would normally surface in the loss can vanish. Low severity, but it makes divergence harder to see, and it differs from the PyTorch module it replaces.
5. Existing upstream issue: **none found** (searched linkedin/Liger-Kernel issues and PRs for "relu nan", "NaN maximum", "propagate_nan", "relu_squared", 2026-11-30).

## Draft upstream report

Posted as https://github.com/linkedin/Liger-Kernel/issues/1744 on 2026-12-01 (re-searched for duplicates first: none).

> **relu_squared turns NaN inputs into 0 (torch.relu keeps NaN)**
>
> `liger_relu_squared` returns 0 where the input is NaN, while `torch.relu(x).square()` returns NaN:
>
> ```python
> import torch
> from liger_kernel.transformers.functional import liger_relu_squared
> x = torch.tensor([[1.0, -1.0, float("nan"), float("inf"), float("-inf")]], device="cuda")
> print(liger_relu_squared(x))     # tensor([[1., 0., 0., inf, 0.]])
> print(torch.relu(x).pow(2))      # tensor([[1., 0., nan, inf, 0.]])
> ```
>
> The kernels use `tl.maximum(x_row, 0)`. Triton's default `propagate_nan=PropagateNan.NONE` lowers to `maxnumf`, which drops the NaN. Passing `propagate_nan=tl.PropagateNan.ALL` (in both the forward and backward kernels) should match PyTorch. It matters mostly for debugging: a NaN from an earlier layer gets silently zeroed here instead of showing up in the loss.
>
> Env: liger-kernel 0.8.5, torch 2.14.1+cu130, triton 3.8.0, Tesla T4.
>
> Found with a fuzzer I'm writing (kassay); happy to send a PR with the fix and a NaN test case.
