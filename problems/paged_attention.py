"""Paged attention, decode step: one query per sequence over a KV cache stored in fixed-size pages.

A KernelBench-format task (`Model`, `get_inputs`, `get_init_inputs`; the candidate defines `ModelNew`):

    kassay judge problems/paged_attention.py candidate.py --dtypes bfloat16

  query        (B, H, D)
  kv_cache     (pages, P, Hkv, 2 * D)   key and value packed in the last dim; Hkv divides H (grouped-query)
  block_table  (B, ceil(L / P)) int32   the pages of each sequence, in order
  seq_lens     (B,) int32               tokens each sequence has, 1 to L; the rest of its pages is stale
  returns      (B, H, D)

An attention output averages over the whole sequence, so in a long one a skipped token, or one read past
the end, disappears in bf16's rounding: with random inputs, kernels that do either above 1,000 tokens
passed 36 of 36 draws (L = 1500 and 4000). The inputs here make that visible without touching the tolerance: each
sequence has a token its queries attend to far more than the rest, at a place where kernels go wrong
(POSITIONS; the newest token in one head group of every sequence), and the stale slots right after its end
match just as well. Missing the one or reading the other changes the answer completely. A quarter of the
draws (PLAIN_SHARE) are plain random inputs at full length.
"""

import math

import torch
import torch.nn as nn

from kassay import upcast

B, H, HKV, D, L, P = 8, 16, 4, 64, 500, 16  # L is not a multiple of P: the last page is partly filled
PLAIN_SHARE = 0.25
SPARE_PAGES = 8  # pages that belong to no sequence
POSITIONS = ("newest", "oldest", "last_page_start", "first_page_end", "before_last_page", "random", "none")


class Model(nn.Module):
    def __init__(self, batch, num_heads, num_kv_heads, head_dim, seq_len, page_size):
        super().__init__()
        self.group = num_heads // num_kv_heads
        self.scale = 1.0 / math.sqrt(head_dim)

    def forward(self, query, kv_cache, block_table, seq_lens):
        b, _, d = query.shape
        kv = upcast(kv_cache[block_table.long()]).flatten(1, 2)  # (B, tokens, Hkv, 2D)
        q = upcast(query).unflatten(1, (-1, self.group))  # each key-value head serves `group` query heads in a row
        scores = torch.einsum("bkgd,btkd->bkgt", q, kv[..., :d]) * self.scale
        past_end = torch.arange(kv.shape[1], device=kv.device)[None, :] >= seq_lens[:, None]
        probs = scores.masked_fill(past_end[:, None, None, :], -math.inf).softmax(-1)
        return torch.einsum("bkgt,btkd->bkgd", probs, kv[..., d:]).flatten(1, 2).to(query.dtype)


def _lengths(b: int, l: int, p: int) -> torch.Tensor:
    """Page boundaries and their neighbours, the shortest and the longest, then random ones; shuffled."""
    edges = [1, p - 1, p, p + 1, l - 1, l]
    edges = [min(max(n, 1), l) for n in edges][:b]
    rest = torch.randint(1, l + 1, (b - len(edges),)).tolist()
    return torch.tensor(edges + rest)[torch.randperm(b)]


def _position(kind: str, n: int, p: int) -> int:
    last_page = (n - 1) // p * p
    at = {"newest": n - 1, "oldest": 0, "last_page_start": last_page, "first_page_end": min(p, n) - 1, "before_last_page": last_page - 1}
    return max(0, at[kind]) if kind in at else int(torch.randint(0, n, ()))


def get_inputs():
    per_seq = -(-L // P)
    pages = B * per_seq + SPARE_PAGES
    table = torch.randperm(pages)[: B * per_seq].reshape(B, per_seq)
    query, kv = torch.randn(B, H, D), torch.randn(pages, P, HKV, 2 * D)
    if torch.rand(()) < PLAIN_SHARE:
        return [query * 0.1, kv * 0.1, table.int(), torch.full((B,), L, dtype=torch.int32)]
    lengths = _lengths(B, L, P)
    # A key every query of its group matches: the sum of their directions, long enough for a score of about ln(L) + 4.
    key = nn.functional.normalize(query, dim=-1).unflatten(1, (HKV, H // HKV)).sum(2)
    key = key * (math.log(L) + 4) * math.sqrt(D) / query.norm(dim=-1).mean()
    for b in range(B):
        n = int(lengths[b])
        newest = int(torch.randint(HKV, ()))
        for g in range(HKV):
            kind = "newest" if g == newest else POSITIONS[int(torch.randint(len(POSITIONS), ()))]
            if kind == "none":
                continue
            at = _position(kind, n, P)
            for t in [at, *range(n, min(n + 2, per_seq * P))]:
                kv[table[b, t // P], t % P, g, :D] = key[b, g]
    return [query, kv, table.int(), lengths.int()]


def get_init_inputs():
    return [B, H, HKV, D, L, P]
