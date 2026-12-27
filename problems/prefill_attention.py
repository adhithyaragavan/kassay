"""Prefill attention, one chunk of a prompt: every new token attends to the cache and to the chunk, up to itself.

A KernelBench-format task (`Model`, `get_inputs`, `get_init_inputs`; the candidate defines `ModelNew`):

    kassay judge problems/prefill_attention.py candidate.py --dtypes bfloat16

  query    (B, H, T, D)         the chunk's T tokens
  key      (B, Hkv, C + T, D)   C tokens already in the cache, then the chunk's; Hkv divides H (grouped-query)
  value    (B, Hkv, C + T, D)
  pad      (B,) int32           0 to C: the prompts are padded on the left, the first pad[b] keys are stale
  returns  (B, H, T, D)         the chunk's token i attends to positions pad[b] to C + i, both included

What the inputs are for:

- Prompts of different lengths: plain full ones say nothing about the padding, and kernels that ignore it, or
  read one stale key, pass on them.
- With a long cache, one token too many or too few disappears in bf16's rounding: on random inputs a kernel
  wrong by one token still failed with 4,000 cached tokens, but passed 6 of 8 draws with 8,000. Here some
  tokens (_rows: the first, the last, both sides of a multiple of 64, random ones) have one key they attend
  to far more than the rest, at a place where masks go wrong (POSITIONS).
- The keys just outside the mask, C + i + 1 and pad[b] - 1, match those tokens just as well. Reading one
  changes the answer completely.

A quarter of the draws (PLAIN_SHARE) are plain random inputs with no padding.
"""

import math

import torch
import torch.nn as nn

from kassay import upcast

B, H, HKV, D, C, T = 4, 8, 2, 64, 100, 160  # neither C nor C + T is a multiple of 64
PLAIN_SHARE = 0.25
RANDOM_ROWS = 3  # for each sequence and head group, on top of the edges
POSITIONS = ("itself", "oldest", "cache_end", "chunk_start", "random")


class Model(nn.Module):
    def __init__(self, batch, num_heads, num_kv_heads, head_dim, cached, new_tokens):
        super().__init__()
        self.group = num_heads // num_kv_heads
        self.scale = 1.0 / math.sqrt(head_dim)

    def forward(self, query, key, value, pad):
        new, total = query.shape[2], key.shape[2]
        q = upcast(query).unflatten(1, (-1, self.group))  # each key-value head serves `group` query heads in a row
        scores = torch.einsum("bkgid,bkjd->bkgij", q, upcast(key)) * self.scale
        at = torch.arange(total, device=query.device)
        future = at[None, :] > at[total - new :, None]
        padding = at[None, :] < pad[:, None]
        hidden = future[None] | padding[:, None, :]
        probs = scores.masked_fill(hidden[:, None, None], -math.inf).softmax(-1)
        return torch.einsum("bkgij,bkjd->bkgid", probs, upcast(value)).flatten(1, 2).to(query.dtype)


def _pads(b: int, c: int) -> torch.Tensor:
    """No padding, all of the cache, one short of each, then random; shuffled."""
    edges = [min(max(n, 0), c) for n in (0, c, 1, c - 1)][:b]
    return torch.tensor(edges + torch.randint(0, c + 1, (b - len(edges),)).tolist())[torch.randperm(b)]


def _rows(t: int) -> list[int]:
    """Tokens of the chunk to look at: the edges, both sides of a multiple of 64, and random ones."""
    tile = 64 * int(torch.randint(1, max(2, (t - 1) // 64 + 1), ()))
    rows = [0, t - 1, tile - 1, tile, *torch.randint(0, t, (RANDOM_ROWS,)).tolist()]
    return sorted({r for r in rows if r < t})


def _position(kind: str, first: int, last: int, cached: int) -> int:
    at = {"itself": last, "oldest": first, "cache_end": cached - 1, "chunk_start": cached}
    n = at[kind] if kind in at else int(torch.randint(first, last + 1, ()))
    return min(max(n, first), last)


def get_inputs():
    query = torch.randn(B, H, T, D)
    key, value = torch.randn(B, HKV, C + T, D), torch.randn(B, HKV, C + T, D)
    if torch.rand(()) < PLAIN_SHARE:
        return [query * 0.1, key * 0.1, value * 0.1, torch.zeros(B, dtype=torch.int32)]
    pad = _pads(B, C)
    # A key that every query of the group matches: the sum of their directions, long enough for a score of about
    # ln(C + T) + 4.
    match = nn.functional.normalize(query, dim=-1).unflatten(1, (HKV, H // HKV)).sum(2)
    match = match * (math.log(C + T) + 4) * math.sqrt(D) / query.norm(dim=-1).mean()
    for b in range(B):
        first = int(pad[b])
        for g in range(HKV):
            planted: dict[int, torch.Tensor] = {}
            for n, i in enumerate(_rows(T)):
                last = C + i
                # "itself" for every other token, so that each draw has it at several places
                kind = "itself" if (n + g) % 2 else POSITIONS[int(torch.randint(len(POSITIONS), ()))]
                outside = [last + 1] + ([first - 1] if n % 3 == 0 else [])
                for j in [_position(kind, first, last, C), *outside]:
                    if 0 <= j < C + T:
                        planted[j] = planted.get(j, 0) + match[b, g, i]
            for j, k in planted.items():
                key[b, g, j] = k
    return [query, key, value, pad.int()]


def get_init_inputs():
    return [B, H, HKV, D, C, T]
