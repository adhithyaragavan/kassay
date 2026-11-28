"""RMSNorm: one correct implementation and three plausible-looking buggy ones.

All four pass a quick `torch.allclose` on a random (128, 1024) float32 input.
Run:  kassay run examples/rmsnorm.py
"""

import torch

from kassay import T, upcast, verify


def reference(x, w, eps=1e-6):
    xf = upcast(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)


SPEC = dict(reference=reference, inputs=[T("B", "N"), T("N")], kwargs={"eps": 1e-6})


@verify(**SPEC)
def rmsnorm_correct(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


@verify(**SPEC)
def rmsnorm_low_precision_accumulate(x, w, eps=1e-6):
    # Bug: squares and sums in the input dtype. Fine in fp32, overflows in fp16 on large activations.
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@verify(**SPEC)
def rmsnorm_assumes_contiguous(x, w, eps=1e-6):
    # Bug: reinterprets memory as if the tensor were contiguous. Silently wrong on strided inputs.
    flat = torch.as_strided(x, x.shape, (x.shape[-1], 1)).float()
    return (flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


@verify(**SPEC)
def rmsnorm_eps_outside_sqrt(x, w, eps=1e-6):
    # Bug: eps added after the rsqrt. Indistinguishable on normal inputs, explodes on all-zero rows.
    xf = x.float()
    return (xf * (torch.rsqrt(xf.pow(2).mean(-1, keepdim=True)) + eps) * w.float()).to(x.dtype)
