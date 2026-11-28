"""Problem file for `kassay gen`: the LLM sees this file and must write `kernel(x, w, eps)`."""

import torch

from kassay import T, upcast


def reference(x, w, eps=1e-6):
    """RMSNorm over the last dim. x: (B, N), w: (N,). Output has x's dtype."""
    xf = upcast(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)


inputs = [T("B", "N"), T("N")]
kwargs = {"eps": 1e-6}
dtypes = [torch.float32, torch.float16, torch.bfloat16]
