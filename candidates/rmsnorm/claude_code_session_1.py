# Candidate for problems/rmsnorm.py, from the `kassay gen --print-prompt` text.
# Written by Claude Opus 5.5 inside a Claude Code session in this repo (2026-12-03). That session had
# seen kassay's source and tests, so this is not a blind sample: keep it out of G4 pass-rate numbers.
"""RMSNorm over the last dim in Triton: one program per row, fp32 accumulation."""

import torch
import triton
import triton.language as tl

_MAX_SINGLE = 8192  # rows up to this length stay in registers (one read of x)
_LOOP_BLOCK = 2048


@triton.jit
def _rmsnorm_row(x_ptr, w_ptr, y_ptr, N, sxr, sxc, sw, syr, eps, BLOCK: tl.constexpr, SINGLE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * sxr
    y_row = y_ptr + row * syr
    if SINGLE:
        cols = tl.arange(0, BLOCK).to(tl.int64)
        mask = cols < N
        x = tl.load(x_row + cols * sxc, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
        w = tl.load(w_ptr + cols * sw, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_row + cols, ((x * rstd) * w).to(y_ptr.dtype.element_ty), mask=mask)
    else:
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, N, BLOCK):
            cols = start + tl.arange(0, BLOCK).to(tl.int64)
            mask = cols < N
            x = tl.load(x_row + cols * sxc, mask=mask, other=0.0).to(tl.float32)
            acc += x * x
        rstd = tl.rsqrt(tl.sum(acc, axis=0) / N + eps)
        for start in range(0, N, BLOCK):
            cols = start + tl.arange(0, BLOCK).to(tl.int64)
            mask = cols < N
            x = tl.load(x_row + cols * sxc, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols * sw, mask=mask, other=0.0).to(tl.float32)
            tl.store(y_row + cols, ((x * rstd) * w).to(y_ptr.dtype.element_ty), mask=mask)


def kernel(x, w, eps=1e-6):
    N = x.shape[-1]
    x2 = x if x.dim() == 2 else x.reshape(-1, N)
    B = x2.shape[0]
    y = torch.empty((B, N), device=x.device, dtype=x.dtype)
    if B == 0 or N == 0:  # nothing to compute; the output is empty
        return y.reshape(x.shape)

    single = N <= _MAX_SINGLE
    block = max(triton.next_power_of_2(N), 32) if single else _LOOP_BLOCK
    num_warps = min(max(block // 256, 1), 16)
    _rmsnorm_row[(B,)](
        x2,
        w,
        y,
        N,
        x2.stride(0),
        x2.stride(1),
        w.stride(0),
        y.stride(0),
        float(eps),
        BLOCK=block,
        SINGLE=single,
        num_warps=num_warps,
    )
    return y.reshape(x.shape)
