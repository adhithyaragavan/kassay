"""Compiled LayerNorm against eager on rows near 1e19, where x^2 overflows fp32. torch only, no kassay.

    python inductor_layer_norm.py [cuda|mps|cpu]

Compiles from scratch every time (empty caches): on a T4 the failure came and went with what was cached.
A row counts when eager fp32 is within 1e-3 of the fp64 answer and the compiled kernel is not.
"""

import os
import sys
import tempfile

os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp()
os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp()

import torch
import torch.nn.functional as F

DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda"


def ln(x, w, b):
    return F.layer_norm(x, (x.shape[-1],), w, b, 1e-6)


def right(got, want):
    return ((got.cpu().double() - want).abs().amax(-1) <= 1e-3 * want.abs().amax(-1)) & got.cpu().isfinite().all(-1)


print("torch", torch.__version__, DEV, torch.cuda.get_device_name() if DEV == "cuda" else "")
for shape in ((64, 3), (7, 2), (1, 31), (1025, 3), (64, 127), (1283, 328)):
    for scale in (1e18, 1e19, 3e19):
        torch.manual_seed(0)
        x = torch.randn(shape, dtype=torch.float64).mul(scale).float()
        w, b = torch.ones(shape[1]), torch.zeros(shape[1])
        want = ln(x.double(), w.double(), b.double())
        args = [t.to(DEV) for t in (x, w, b)]
        torch._dynamo.reset()
        eager, compiled = ln(*args), torch.compile(ln, dynamic=True)(*args)
        only = right(eager, want) & ~right(compiled, want)
        nan = int((~compiled.cpu().isfinite()).any(-1).sum())
        print(
            f"{str(shape):12} x ~ {scale:.0e}: eager right on {int(right(eager, want).sum())} rows, compiled wrong on {int(only.sum())} of them ({nan} rows with NaN/inf)"
        )
