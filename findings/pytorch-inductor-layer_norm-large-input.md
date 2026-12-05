# pytorch (Inductor, CPU): compiled layer_norm loses the answer once x² overflows fp32, where eager is still accurate

- **Status:** reproduced
- **Library / version:** torch 2.14.1 (`torch.compile`, Inductor CPU backend)
- **Environment:** Mac (Apple silicon) CPU, torch 2.14.1. Not checked on CUDA (Triton backend).
- **kassay command:** `KASSAY_KNOWN_GOOD=full .venv/bin/python -m pytest tests/known_good -k "liger.layer_norm and compile and cpu" --runxfail`
- **Failure kind:** large_magnitude, grad/large_magnitude

Found by the known-good suite (G2), which treats `torch.compile(F.layer_norm)` as a correct implementation. kassay itself had a false positive here, now fixed (docs/tolerance.md, "Non-finite outputs where the reference lost the answer too"). This file is about what remained after that fix.

## What kassay reported

```
x large_magnitude: 1 failing
    large_magnitude float32 [(1, 3), (3,), (3,)]: 3 NaN/inf outputs where the correct result is finite (overflow or bad masking?)
```

(seed 3). On that case PyTorch's eager fp32 reference is accurate (normwise error 2.9e-8); the compiled kernel returns NaN.

## Standalone repro (torch only)

```python
import torch, torch.nn.functional as F
ln = lambda x, w, b: F.layer_norm(x, (x.shape[-1],), w, b, 1e-6)
cln = torch.compile(ln)
w, b = torch.ones(3), torch.zeros(3)
for big in (1.0e19, 1.8e19, 1.85e19, 2.0e19, 1.0e20):
    x = torch.tensor([[big, 0.0, 0.0]])
    print(big, ln(x, w, b).tolist(), cln(x, w, b).tolist())
```

Output (true answer is `[1.414, -0.707, -0.707]` every time):

```
1e+19   eager [1.414, -0.707, -0.707]  compiled [1.414, -0.707, -0.707]
1.8e+19 eager [1.414, -0.707, -0.707]  compiled [1.414, -0.707, -0.707]
1.85e19 eager [1.414, -0.707, -0.707]  compiled [0.0, 0.0, 0.0]
2e+19   eager [1.414, -0.707, -0.707]  compiled [0.0, 0.0, 0.0]
1e+20   eager [nan, nan, nan]          compiled [0.0, 0.0, 0.0]
```

The compiled kernel breaks exactly where x² overflows fp32 (√max ≈ 1.84e19). Eager breaks where (x − mean)² overflows, which is later. Neither is robust: at 1e20 both lose the answer, in different ways. With other inputs the compiled kernel returns NaN instead of 0.

Likely mechanism (hypothesis, consistent with the threshold): the generated C++ uses `welford_combine`, starting from an empty accumulator. Combining the first element computes `delta² * weight` with `delta = x` and weight 0, which is `inf * 0` once x² overflows.

## Triage

1. Reproduces without kassay: yes (above), CPU only so far.
2. Our reference matches what the library promises: `torch.compile` aims to match eager numerics up to rounding; eager is used as the reference.
3. Documented limitation: not checked yet.
4. Realistic input? Only for LayerNorm inputs above ~1.8e19 in fp32. A real model with activations that large has already diverged. Low practical impact.
5. Existing upstream issue: not searched yet.

No upstream draft: step 4 suggests it isn't worth a maintainer's time unless steps 3 and 5 turn up something. In the known-good suite it is recorded as an accuracy loss kassay flags, not as a kassay false positive.

## Also: RMSNorm backward (found 2026-12-05)

Same suite, compiled RMSNorm (`x * rsqrt(mean(x²) + eps) * w`, bf16 in, fp32 math), dx on `large_magnitude` (1025, 3), seed 6. On one row Σx² = 3.04e38, just under the fp32 max: eager's dx is accurate, the compiled one is NaN. Standalone (torch only, CPU, torch 2.14.1), the row's exact inputs:

```python
import torch
x = torch.tensor([[9.655717601082343e18, 6.917529027641082e18, 1.2754194144713245e19]]).bfloat16()
w = torch.tensor([1.7870283321406128e19, 3.0120074307853877e19, 1.4051230837395948e19]).bfloat16()
g = torch.tensor([[0.75, -1.4765625, 1.40625]]).bfloat16()  # the case's upstream gradient for this row

def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)

def dx(f, x, w, g):
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(f(x, w), x, g)[0].tolist()

print("gold    ", dx(rms, x.double(), w.double(), g.double()))
print("eager   ", dx(rms, x, w, g))
print("compiled", dx(torch.compile(rms), x, w, g))
```

```
gold     [1.332, -4.420, 1.964]
eager    [1.328, -4.406, 1.961]
compiled [nan, nan, nan]          (also with dynamic=True)
```

Not yet narrowed to a threshold like the LayerNorm case. With x, w ~ 1e19 eager's RMSNorm backward is itself unreliable a little lower (a constructed row at Σx² = 5e37 is far off in both), so the window where only eager is right is narrow. Same triage status: reproduced, low impact, no upstream draft.
