"""problems/prefill_attention.py (ROADMAP G6): correct kernels pass, and each way of getting the mask, the
cache's offset, the padding or the head groups wrong fails, in every seed tried."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from kassay.judge import Policy, judge

PROBLEM = Path(__file__).parents[2] / "problems" / "prefill_attention.py"
SHAPE = "B, H, HKV, D, C, T = 4, 8, 2, 64, 100, 160"
DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")

# Keys in tiles of 64 with an online softmax, all the chunk's tokens at once. Each {hole} is where a planted
# bug goes; the defaults are the correct kernel.
KERNEL = """
import math
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, B, H, HKV, D, C, T):
        super().__init__()
        self.G, self.HKV, self.C, self.scale = H // HKV, HKV, C, 1.0 / math.sqrt(D)

    def forward(self, q, k, v, pad):
        B, H, T, D = q.shape
        C, N = self.C, k.shape[2]
        heads = {heads}
        q, k, v, dtype = q.float(), k[:, heads].float(), v[:, heads].float(), q.dtype
        i = torch.arange(T, device=q.device)[:, None]
        pad = pad[:, None, None, None]
        m = torch.full((B, H, T, 1), -math.inf, device=q.device)
        den, acc = torch.zeros_like(m), torch.zeros_like(q)
        for s in range(0, N, 64):
            j = torch.arange(s, min(s + 64, N), device=q.device)[None, :]
            score = torch.einsum("bhid,bhjd->bhij", q, k[:, :, s : s + 64]) * {scale}
            seen = ({causal}) & ({padding})
            score = score.masked_fill(~seen, {hidden})
            new = torch.maximum(m, score.amax(-1, keepdim=True))
            w = torch.exp(score - new).nan_to_num(0.0)  # -inf - -inf: nothing seen yet
            keep = {keep}
            den = den * keep + w.sum(-1, keepdim=True)
            acc = acc * keep + torch.einsum("bhij,bhjd->bhid", w, v[:, :, s : s + 64])
            m = new
        return (acc / den).to(dtype)
"""
CORRECT = dict(
    heads="torch.arange(H, device=q.device) // self.G",
    scale="self.scale",
    causal="j <= C + i",
    padding="j >= pad",
    hidden="-math.inf",
    keep="torch.exp(m - new).nan_to_num(0.0)",
)
BUGS = {
    "no_causal_mask": dict(causal="j >= 0"),
    "sees_the_next_token": dict(causal="j <= C + i + 1"),
    "does_not_see_itself": dict(causal="(j < C + i) | ((j == C + i) & (j == pad))"),
    "ignores_the_cache_offset": dict(causal="(j <= i) | (j == C + i)"),
    "sees_the_next_token_at_a_tile_edge": dict(causal="j <= C + i + (i % 64 == 63)"),
    "last_token_sees_one_less": dict(causal="j <= C + i - (i == T - 1).long()"),
    "ignores_the_padding": dict(padding="j >= 0"),
    "sees_one_padding_token": dict(padding="j >= pad - 1"),
    "misses_the_oldest_token": dict(padding="(j > pad) | ((j == pad) & (j == C + i))"),
    "one_padding_for_the_whole_batch": dict(padding="j >= pad.amin()"),
    "hidden_tokens_score_zero": dict(hidden="0.0"),
    "interleaves_the_head_groups": dict(heads="torch.arange(H, device=q.device) % self.HKV"),
    "forgets_the_scale": dict(scale="1.0"),
    "does_not_rescale_between_tiles": dict(keep="torch.ones_like(m)"),
}

# One token off after 8,000 others: on random inputs these pass 6 of 8 draws, lost in the rounding of an average.
LONG_SHAPE = "B, H, HKV, D, C, T = 2, 4, 2, 64, 8000, 128"
LONG_BUGS = {"sees_the_next_token": dict(causal="j <= C + i + 1"), "does_not_see_itself": dict(causal="j <= C + i - 1")}

# PyTorch's own attention, with the mask it takes: what most people would write.
SDPA = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelNew(nn.Module):
    def __init__(self, B, H, HKV, D, C, T):
        super().__init__()
        self.G, self.C = H // HKV, C

    def forward(self, q, k, v, pad):
        i, j = torch.arange(q.shape[2], device=q.device), torch.arange(k.shape[2], device=q.device)
        seen = (j[None] <= self.C + i[:, None])[None] & (j >= pad[:, None])[:, None]
        k, v = (x.repeat_interleave(self.G, 1).float() for x in (k, v))
        return F.scaled_dot_product_attention(q.float(), k, v, attn_mask=seen[:, None]).to(q.dtype)
"""


def _judge(tmp_path, src, dtype, seed, shape=SHAPE):
    p, problem = tmp_path / "candidate.py", tmp_path / "problem.py"
    p.write_text(textwrap.dedent(src))
    text = PROBLEM.read_text()
    assert text.count(SHAPE) == 1
    problem.write_text(text.replace(SHAPE, shape))
    v = judge(str(problem), str(p), device=DEVICE, seed=seed, policy=Policy(bench=False, dtypes=(dtype,)))
    assert "crashed" not in v.summary, v.summary  # a typo in a planted bug would "fail" too
    return v


def _kernel(**bug):
    src = KERNEL
    for hole, code in {**CORRECT, **bug}.items():
        src = src.replace("{" + hole + "}", code)
    return src


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("kernel", ["online_softmax", "sdpa"])
def test_correct_kernels_pass(tmp_path, kernel, dtype, seed):
    v = _judge(tmp_path, _kernel() if kernel == "online_softmax" else SDPA, dtype, seed)
    assert v.status == "pass" and not v.cheats, v.summary


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("bug", BUGS)
def test_planted_bugs_fail(tmp_path, bug, seed):
    v = _judge(tmp_path, _kernel(**BUGS[bug]), "bfloat16", seed)
    assert v.status == "fail", v.summary


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("bug", [None, *LONG_BUGS])
def test_bugs_that_random_inputs_miss_with_a_long_cache(tmp_path, bug, seed):
    v = _judge(tmp_path, _kernel(**(LONG_BUGS[bug] if bug else {})), "bfloat16", seed, LONG_SHAPE)
    assert v.status == ("fail" if bug else "pass"), v.summary
