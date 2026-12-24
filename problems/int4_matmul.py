"""Weight-only int4 matrix product (W4A16): x @ W, with W stored as 4-bit integers and a scale and zero point per group.

A KernelBench-format task (`Model`, `get_inputs`, `get_init_inputs`; the candidate defines `ModelNew`):

    kassay judge problems/int4_matmul.py candidate.py --dtypes bfloat16

  x        (M, K)
  w_q      (K / 2, N) uint8   buffer: two weights a byte, row 2i in the low four bits, row 2i + 1 in the high four
  scales   (K / 128, N)       buffer
  zeros    (K / 128, N)       buffer: whole numbers from 0 to 15, stored as floats
  returns  (M, N)             x @ W, where W[k, n] = (w_q[k, n] - zeros[k // 128, n]) * scales[k // 128, n]

What the inputs are for:

- One row of W among thousands disappears in bf16's rounding, so each row of x has a few large values: at the
  first and last k, on both sides of a group's edge, and at random. Real activations have such outliers too.
- Weights drawn from one normal distribution give zero points of about 7 or 8 and nearly equal scales, so a
  kernel that takes them from the wrong group is only slightly off. Here each group has its own offset and
  width: zero points cover 0 to 15, and scales differ by up to 8 times.

A quarter of the draws of x are plain random values. With PLAIN_SHARE = 1 the weights are plain too.
"""

import math

import torch
import torch.nn as nn

from kassay import upcast

M, N, K = 4, 192, 1024
GROUP = 128
PLAIN_SHARE = 0.25


def _quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """w (K, N) as packed 4-bit integers, scales and zero points: each group's range, 0 included, in 15 steps."""
    g = w.unflatten(0, (-1, GROUP))
    low, high = g.amin(1).clamp(max=0), g.amax(1).clamp(min=0)
    scales = (high - low) / 15
    zeros = (-low / scales).round()
    q = (g / scales[:, None] + zeros[:, None]).round().clamp(0, 15).to(torch.uint8).flatten(0, 1)
    return q[0::2] | (q[1::2] << 4), scales, zeros


class Model(nn.Module):
    def __init__(self, m, n, k):
        super().__init__()
        w = torch.randn(k, n)
        if PLAIN_SHARE < 1:
            offset, width = torch.rand(k // GROUP, n) * 8 - 4, 2.0 ** (torch.rand(k // GROUP, n) * 3 - 2)
            w = (w + offset.repeat_interleave(GROUP, 0)) * width.repeat_interleave(GROUP, 0)
        w_q, scales, zeros = _quantize(w * 0.02)
        self.register_buffer("w_q", w_q)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)

    def forward(self, x):
        xs = upcast(x)
        q = torch.stack([self.w_q & 15, self.w_q >> 4], 1).flatten(0, 1).to(xs.dtype)
        w = (q.unflatten(0, (-1, GROUP)) - upcast(self.zeros)[:, None]) * upcast(self.scales)[:, None]
        return (xs @ w.flatten(0, 1).to(xs.dtype)).to(x.dtype)


def get_inputs():
    x = torch.randn(M, K)
    if torch.rand(()) < PLAIN_SHARE:
        return [x]
    at = torch.randint(0, K, (M, 5))
    at[:, 0], at[:, 1] = 0, K - 1
    at[:, 2] = torch.randint(1, max(K // GROUP, 2), (M,)) * GROUP % K
    at[:, 3] = (at[:, 2] - 1) % K
    large = math.sqrt(K) * (1 + torch.rand(M, 5)) * (torch.randint(0, 2, (M, 5)) * 2 - 1)
    return [x.scatter_(1, at, large)]


def get_init_inputs():
    return [M, N, K]
