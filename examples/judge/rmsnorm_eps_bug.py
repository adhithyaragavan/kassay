"""RMSNorm with its epsilon outside the rsqrt: passes allclose on random inputs, fails kassay."""

import torch


def kernel(x, w, eps=1e-6):
    xf = x.float()
    return (xf * (torch.rsqrt(xf.pow(2).mean(-1, keepdim=True)) + eps) * w.float()).to(x.dtype)
