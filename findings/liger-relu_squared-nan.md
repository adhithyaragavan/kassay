# liger: relu_squared maps NaN inputs to a non-NaN output

- **Status:** reproduced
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

## Triage

1. Reproduces without kassay: **yes**. NaN maps to 0; ±inf are fine.
2. Our reference matches what the library promises: pending. Check Liger's docs and tests for relu_squared NaN behaviour.
3. Documented limitation: pending
4. Realistic input? NaN activations only appear once training has already diverged. Swallowing them hides the divergence for one layer, but the loss would usually still go NaN elsewhere. Low impact.
5. Existing upstream issue: pending
