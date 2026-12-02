"""Softmax: the classic "forgot to subtract the max" bug.

Run:  kassay run examples/softmax.py
"""

import torch

from kassay import T, upcast, verify


def reference(x):
    return torch.softmax(upcast(x), dim=-1).to(x.dtype)


@verify(reference=reference, inputs=[T("B", "N")])
def softmax_stable(x):
    xf = x.float()
    # Detach the max: softmax doesn't depend on it, so its true gradient is 0. Without detach, autograd
    # sends -sum(dz) (0 plus rounding) to the argmax element, 150x less accurate than PyTorch on
    # long fp32 rows, and kassay flags that (docs/tolerance.md).
    e = torch.exp(xf - xf.amax(-1, keepdim=True).detach())
    return (e / e.sum(-1, keepdim=True)).to(x.dtype)


@verify(reference=reference, inputs=[T("B", "N")])
def softmax_naive(x):
    # Bug: exp(x) overflows to inf for x > ~88 (fp32), giving NaN rows.
    e = torch.exp(x.float())
    return (e / e.sum(-1, keepdim=True)).to(x.dtype)
