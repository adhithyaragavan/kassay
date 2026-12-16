"""A correct RMSNorm for problems/rmsnorm.py: `kassay judge problems/rmsnorm.py examples/judge/rmsnorm_good.py`."""

import torch


def kernel(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
