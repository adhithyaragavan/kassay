"""RMSNorm with a nominal shape: the shape a benchmark would time (like KernelBench's get_inputs)."""

import torch

from kassay import T, upcast


def reference(x, w, eps=1e-6):
    xf = upcast(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)


inputs = [T("B", "N"), T("N")]
kwargs = {"eps": 1e-6}
dtypes = [torch.float32]
nominal_dims = {"B": 16, "N": 64}
