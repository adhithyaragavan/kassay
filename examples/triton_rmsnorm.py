"""A real Triton RMSNorm kernel. Needs an NVIDIA GPU and `pip install triton`.

Run:  kassay run examples/triton_rmsnorm.py --bench
"""

import torch
import triton
import triton.language as tl

from kassay import T, upcast, verify


def reference(x, w, eps=1e-6):
    xf = upcast(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)


@triton.jit
def _rmsnorm_fwd(X, W, Y, stride_xr, stride_xc, stride_yr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, N, BLOCK):
        c = off + cols
        x = tl.load(X + row * stride_xr + c * stride_xc, mask=c < N, other=0.0).to(tl.float32)
        acc += x * x
    rstd = 1.0 / tl.sqrt(tl.sum(acc, axis=0) / N + eps)
    for off in range(0, N, BLOCK):
        c = off + cols
        m = c < N
        x = tl.load(X + row * stride_xr + c * stride_xc, mask=m, other=0.0).to(tl.float32)
        w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
        tl.store(Y + row * stride_yr + c, (x * rstd * w).to(Y.dtype.element_ty), mask=m)


@verify(reference=reference, inputs=[T("B", "N"), T("N")], kwargs={"eps": 1e-6})
def rmsnorm_triton(x, w, eps=1e-6):
    B, N = x.shape
    w = w.contiguous()
    y = torch.empty((B, N), dtype=x.dtype, device=x.device)
    if B == 0 or N == 0:
        return y
    BLOCK = min(4096, triton.next_power_of_2(N))
    _rmsnorm_fwd[(B,)](x, w, y, x.stride(0), x.stride(1), y.stride(0), N, eps, BLOCK=BLOCK)
    return y
