# Quickstart

kassay takes two files: a **problem** (a reference implementation and a description of its inputs)
and a **candidate** (the kernel to check). It returns a verdict: pass, fail or cheat, with the reasons
and a speedup.

## Install

```
pip install kassay          # 'kassay[triton]' on an NVIDIA machine to check Triton kernels
git clone https://github.com/adhithyaragavan/kassay && cd kassay   # the problems and examples used below
```

It needs Python 3.10+ and PyTorch 2.5+, on Linux or a Mac. It runs on CPU, Apple MPS and CUDA; the device defaults to CUDA,
then MPS, then CPU.

## 1. The problem

`problems/rmsnorm.py`, in the repository:

```
import torch
from kassay import T, upcast

def reference(x, w, eps=1e-6):
    xf = upcast(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)

inputs = [T("B", "N"), T("N")]      # x is (B, N), w is (N,); B and N vary from case to case
kwargs = {"eps": 1e-6}
dtypes = [torch.float32, torch.float16, torch.bfloat16]
```

To write your own, see [writing-a-reference.md](writing-a-reference.md).

## 2. The candidate

A candidate is a Python file defining `kernel`, with the reference's signature. Inside it can be
anything that runs from Python: PyTorch, a Triton kernel, a CUDA extension. `examples/judge/` has a
few for the problems above; `rmsnorm_good.py` is correct, `rmsnorm_eps_bug.py` has its epsilon
outside the square root, a bug that passes `torch.allclose` on random inputs.

## 3. Judge it

```bash
kassay judge problems/rmsnorm.py examples/judge/rmsnorm_good.py --seed 1            # exit 0
kassay judge problems/rmsnorm.py examples/judge/rmsnorm_eps_bug.py --seed 1 --no-bench  # exit 1
```

The exit code is 0 when the kernel passes and 1 otherwise, so it drops into CI or a script. The
output says which kinds of input broke it, with the smallest failing case:

```
FAIL  kernel  (50/71 cases passed on cpu, 0 skipped)
  x large_magnitude: 3 failing
      large_magnitude float32 [(4097, 64), (64,)]: error 3.9e+13 > allowed 4 (reference's own error 1)
        shrunk to: large_magnitude float32 [(1, 1), (1,)]: error 2.44e+13 > allowed 4 (reference's own error 1)
  x zeros: 3 failing
      zeros float32 [(255, 1024), (1024,)]: 261120 NaN/inf outputs where the correct result is finite (overflow or bad masking?)
  ...
```

Leave `--seed` out and every run picks a fresh one (recorded in the verdict), so a kernel can't be
tuned to one set of inputs. `--json-out verdict.json` saves the verdict; `--replay verdict.json`
reruns with the same seed and policy.

## 4. From Python

```python
import kassay

v = kassay.judge("problems/rmsnorm.py", "examples/judge/rmsnorm_good.py", seed=1)
v.status  # -> "pass"
v.passed  # -> True
print(v.summary)

bad = kassay.judge("problems/rmsnorm.py", "examples/judge/rmsnorm_eps_bug.py", seed=1, policy=kassay.Policy(bench=False))
bad.status  # -> "fail"
"zeros" in bad.failure_kinds  # -> True
```

`kassay.Policy` chooses what to check: `bench=False` skips timing, `dtypes=("float32",)` limits the
dtypes, `grad=True` checks the backward pass too. [verdict.md](verdict.md) goes through every field
of `v`.

## 5. As a reward

To train or select kernels with a model, turn the verdict into a number:

```python
kassay.reward(bad) < kassay.reward(v)  # -> True
```

`reward` is log2 of the speedup (clipped to [1/10, 10]) for a kernel that passes, and a fixed score
below every passing kernel for one that fails, cheats, crashes or times out; `None` for
`infra_error` and `not_judgeable`, which should be left out of the batch.

## 6. KernelBench tasks

A KernelBench task file (`Model`, `get_inputs`, `get_init_inputs`) is a problem too, and a `ModelNew`
file is its candidate:

<!-- not run -->
```bash
kassay judge KernelBench/level1/19_ReLU.py model_new.py
```

See [the README](../README.md#kernelbench-tasks) for what is checked there.

## 7. Your own kernels, in your tests

For kernels in your own code, `@verify` and `assert_correct` run the same correctness checks without
a separate file; see [the README](../README.md#check-your-own-kernels).

## What a candidate can't do

The candidate runs in a separate worker process with a fresh seed, and kassay checks for kernels that
game the check: caching answers, returning their inputs, patching torch or the timer, or being wrong
only while timed. See [cheats.md](cheats.md). It is not a security sandbox: only judge code you would
run on that machine.
