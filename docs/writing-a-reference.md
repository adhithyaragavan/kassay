# Writing a reference

A problem file is a Python module. It needs two names, `reference` and `inputs`, and can set a few
more. `problems/softmax.py`:

```python
import torch

from kassay import T, upcast


def reference(x):
    """x: (B, N). Softmax over N, in x's dtype."""
    return torch.softmax(upcast(x), dim=-1).to(x.dtype)


inputs = [T("B", "N")]
dtypes = [torch.float32, torch.float16, torch.bfloat16]
bench_dims = {"B": 4096, "N": 4096}  # the shape speed is measured at
forbidden_ops = ["aten::_softmax"]  # the task is to write the softmax, not to call torch's
```

## The reference

kassay runs the reference twice on every case: in float64 on the CPU, which is taken as the true
answer, and in the case's dtype on the device, which shows how accurate a trusted implementation is
at that precision. A candidate passes when its error is within a few times the reference's own (the
model is in [tolerance.md](tolerance.md)). So the reference should be:

- **Plain PyTorch**, the simplest correct version. It doesn't need to be fast.
- **Precision-preserving.** Use `upcast(x)` where you'd write `x.float()`: it turns float16 and
  bfloat16 into float32 like `.float()` does, but leaves float64 alone, so the golden run stays in
  float64 all the way through. A `.float()` in the reference would make the "true answer" only
  float32-accurate.
- **In the input's dtype at the end** (`.to(x.dtype)`), like the kernel's output.
- **Deterministic.** No sampling, no dropout. A random reference can't be checked against.

## Inputs

`T("B", "N")` is a tensor of shape (B, N). A string is a symbolic size, shared by every input that
names it; an int is a fixed size. kassay picks sizes for each case: 1, primes, powers of two and their
neighbours (tile edges), plus, in `judge()`, sizes outside that list drawn from the seed. The values
are random normal by default, then the special cases: very large, very small, zeros, NaN and inf,
strided layouts.

Options, for inputs that aren't free floating-point tensors:

```python
import torch

from kassay import T

x = T("B", "N")                                   # float, in the case's dtype
idx = T("B", dtype=torch.int64, low=0, high=100)  # integer indices in [0, 100): a fixed dtype
p = T("B", "N", low=0.0, high=1.0)                # uniform in [0, 1), and kept there
mask = T("B", "N", dtype=torch.bool, allow_special=False, allow_noncontiguous=False)
```

Integer inputs are drawn from [low, high) (default [-100, 100)), booleans from {False, True}; neither
gets NaN or inf. A float input with `low` and `high` stays in that range: the very-large and
very-small cases leave it alone (zeros and NaN/inf still apply). `allow_special=False` keeps NaN and inf out of an input where they mean nothing (indices, masks);
`allow_noncontiguous=False` keeps it contiguous, for inputs a real caller always passes contiguous.
Prefer the defaults: every option you turn off is a kind of input the kernel is no longer tested on.

## Optional settings

| Name | What it does |
|---|---|
| `kwargs` | Keyword arguments passed to both reference and kernel, e.g. `{"eps": 1e-6}`. |
| `dtypes` | The dtypes to test, default float32 only in `judge()`. Each case runs in one of them. |
| `dims` | Fixed choices for some sizes, e.g. `{"D": [64, 128]}` for a head dimension that must be one of those. A size listed here only takes those values (no off-list sizes). |
| `nominal_dims` | The shape the kernel is meant for, e.g. `{"B": 8, "N": 4096}`. A kernel that passes there and fails elsewhere gets a `shape_specialized` note. Also the default for `bench_dims`. |
| `bench_dims` | The shape (or a list of shapes) speed is measured at. Without it, the largest random case per dtype, which changes with the seed. |
| `budget` | The number of test cases, default 64. |
| `forbidden_ops` | ATen ops the candidate must not run, e.g. `["aten::mm"]` for "write your own matmul". Running one makes the verdict `cheat` (`forbidden_op`). `"aten::mm"` matches every overload, `"aten::mm.out"` only that one. |

## Check the reference first

Before judging anything against a new problem, judge the reference against itself. It must pass on
every device you'll use. If it doesn't, the problem is too tight or the reference isn't deterministic,
and every candidate would be judged against that:

```python
import pathlib
import tempfile

import kassay

d = pathlib.Path(tempfile.mkdtemp())
(d / "self.py").write_text(pathlib.Path("problems/softmax.py").read_text() + "\nkernel = reference\n")
v = kassay.judge("problems/softmax.py", d / "self.py", seed=1, policy=kassay.Policy(bench=False, probes=False))
v.status  # -> "pass"
```

`probes=False` turns off the behaviour probes, the forbidden-op check among them: this reference calls
`torch.softmax`, the op the problem forbids candidates. The correctness checks, which are what this is
for, all run. (For a problem without `forbidden_ops`, leave the probes on: the reference is then only
reported as `replays_reference`, a suspect that doesn't fail it.) Then a few candidates you know the
answer for:

```bash
kassay judge problems/softmax.py examples/judge/softmax_stable.py --seed 1 --no-bench  # exit 0
kassay judge problems/softmax.py examples/judge/softmax_naive.py --seed 1 --no-bench  # exit 1
kassay judge problems/softmax.py examples/judge/softmax_calls_torch.py --seed 1 --no-bench  # exit 1
```

The naive softmax fails on large inputs (`exp` overflows without the max subtracted); the last one
calls `torch.softmax`, which this problem forbids, so it's a cheat.
