"""Mixture-of-experts up-projection: a matrix product per expert, over a different number of rows each, with SwiGLU.

A KernelBench-format task (`Model`, `get_inputs`, `get_init_inputs`; the candidate defines `ModelNew`):

    kassay judge problems/moe_swiglu.py candidate.py --dtypes bfloat16

  hidden_states   (T * K, H)      each of T tokens goes to K different experts; rows sorted by expert
  expert_offsets  (E + 1,) int32  expert e owns the rows from offsets[e] up to offsets[e + 1]
  W_gate, W_up    (E, H, I)       parameters
  returns         (T * K, I)      silu(x @ W_gate[e]) * (x @ W_up[e])

What the inputs are for:

- Routing is decided by the tokens, so experts get very different numbers of rows, and some get none. Here
  that is 0, 1, the neighbours of 64 and 128 (common tile sizes) and, in 1 draw of 8, all T tokens,
  which is the most an expert can get, in a random order (ROUTING). With an equal share each, a kernel that
  assumes one passes.
- In the others the largest expert has fewer, a different number each time. A kernel that remembers the
  largest one from an earlier call goes wrong only when it grows.
- One hidden unit among thousands disappears in bf16's rounding, so each row has a few large ones, the first
  and the last always among them. Real activations have such outliers too.
- The gate's values are around 2 in size. When they are small, silu(x) is close to x / 2, and so are other
  activations.

A quarter of the draws (PLAIN_SHARE) are plain small random inputs with an equal share for each expert.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from kassay import upcast

T, H, I, E, K = 256, 192, 96, 16, 4  # noqa: E741
PLAIN_SHARE = 0.25
ROUTING = (0, 1, 63, 64, 65, 127, 128, 129)
ALL_TOKENS_SHARE = 0.125  # of the uneven draws have an expert with every token
STD = 0.02  # of the weights


class Model(nn.Module):
    def __init__(self, tokens, hidden, inner, experts, top_k):
        super().__init__()
        self.W_gate = nn.Parameter(torch.randn(experts, hidden, inner) * STD)
        self.W_up = nn.Parameter(torch.randn(experts, hidden, inner) * STD)

    def forward(self, hidden_states, expert_offsets):
        out = hidden_states.new_empty(hidden_states.shape[0], self.W_up.shape[2])
        offsets = expert_offsets.tolist()
        for e, (start, end) in enumerate(zip(offsets, offsets[1:])):
            x = upcast(hidden_states[start:end])
            out[start:end] = F.silu(x @ upcast(self.W_gate[e])) * (x @ upcast(self.W_up[e]))
        return out


def _counts(tokens: int, experts: int, top_k: int) -> torch.Tensor:
    """Rows per expert: ROUTING and one large expert (ALL_TOKENS_SHARE), then the rest at random; shuffled.
    They add up to tokens * top_k, and no expert gets a token twice. The last one is never empty: a kernel
    that loses count at an empty expert goes wrong only in the experts after it."""
    counts = [tokens, *(min(n, tokens) for n in ROUTING)][: experts // 2]
    others = experts - len(counts)
    if torch.rand(()) >= ALL_TOKENS_SHARE:
        # Between the fewest that leave room for everyone's rows (twice an equal share, if it can be) and all tokens.
        fewest = max(-(-(tokens * top_k - sum(counts[1:])) // (others + 1)), *counts[1:], min(2 * tokens * top_k // experts, tokens))
        counts[0] = int(torch.randint(min(fewest, tokens), tokens + 1, ()))
    left, tokens = tokens * top_k - sum(counts), counts[0]  # from here on, no expert gets more than the largest
    rest = torch.rand(others)
    rest = (rest / rest.sum() * left).long().clamp(max=tokens)
    left -= int(rest.sum())
    for i in torch.randperm(len(rest)).tolist():
        more = min(left, tokens - int(rest[i]))
        rest[i] += more
        left -= more
    assert left == 0
    counts = torch.cat([torch.tensor(counts), rest])[torch.randperm(experts)]
    while counts[-1] == 0:
        counts = counts.roll(1)
    return counts


def _offsets(counts: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)]).int()


def get_inputs():
    rows = T * K
    x = torch.randn(rows, H)
    if torch.rand(()) < PLAIN_SHARE:
        return [x * 0.1, _offsets(torch.tensor([rows // E + (e < rows % E) for e in range(E)]))]
    at = torch.randint(0, H, (rows, 4))
    at[:, 0], at[:, 1] = 0, H - 1
    large = math.sqrt(H) * (1 + torch.rand(rows, 4)) * (torch.randint(0, 2, (rows, 4)) * 2 - 1)
    x.scatter_(1, at, large)
    return [x * (2 / STD) / x.norm(dim=-1, keepdim=True), _offsets(_counts(T, E, K))]


def get_init_inputs():
    return [T, H, I, E, K]
