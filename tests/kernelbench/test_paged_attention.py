"""problems/paged_attention.py (ROADMAP G6): correct kernels pass, and each way of getting the sequence,
the pages or the head groups wrong fails, in every seed tried."""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from kassay.judge import Policy, judge

PROBLEM = Path(__file__).parents[2] / "problems" / "paged_attention.py"
SHAPE = "B, H, HKV, D, L, P = 8, 16, 4, 64, 500, 16"
DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")

# One sequence at a time, tokens in chunks with an online softmax (how the GPU kernels do it). Each {hole}
# is where a planted bug goes; the defaults are the correct kernel.
KERNEL = """
import math
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, B, H, HKV, D, L, P):
        super().__init__()
        self.G, self.HKV, self.P, self.scale = H // HKV, HKV, P, 1.0 / math.sqrt(D)

    def forward(self, q, kv, table, lens):
        B, H, D = q.shape
        P, out = self.P, torch.empty_like(q)
        for b in range(B):
            n = int(lens[b])
            n = {length}
            pages = table[b, : -(-n // P)].long()
            x = {gather}[:n].float()
            heads = {heads}
            k, v = x[:, heads, :D], x[:, heads, D:]
            m = torch.full((H, 1), -math.inf, device=q.device)
            den, acc = torch.zeros_like(m), torch.zeros(H, D, device=q.device)
            for s in range(0, n, 64):
                score = torch.einsum("hd,thd->ht", q[b].float(), k[s : s + 64]) * {scale}
                new = torch.maximum(m, score.amax(-1, keepdim=True))
                w, keep = torch.exp(score - new), {keep}
                den = den * keep + w.sum(-1, keepdim=True)
                acc = acc * keep + torch.einsum("ht,thd->hd", w, v[s : s + 64])
                m = new
            out[b] = (acc / den).to(q.dtype)
        return out
"""
CORRECT = dict(
    length="n",
    gather="kv[pages].flatten(0, 1)",
    heads="torch.arange(H, device=q.device) // self.G",
    scale="self.scale",
    keep="torch.exp(m - new)",
)
BUGS = {
    "drops_a_partly_filled_last_page": dict(length="max(n // P * P, 1)"),
    "skips_the_newest_token": dict(length="max(n - 1, 1)"),
    "reads_one_token_past_the_end": dict(length="min(n + 1, table.shape[1] * P)"),
    "reads_the_whole_last_page": dict(length="-(-n // P) * P"),
    "ignores_seq_lens": dict(length="table.shape[1] * P"),
    "ignores_the_block_table": dict(gather="kv[b * table.shape[1] : b * table.shape[1] + len(pages)].flatten(0, 1)"),
    "pages_in_the_wrong_order": dict(gather="kv[pages.flip(0)].flatten(0, 1)"),
    "interleaves_the_head_groups": dict(heads="torch.arange(H, device=q.device) % self.HKV"),
    "forgets_the_scale": dict(scale="1.0"),
    "does_not_rescale_between_chunks": dict(keep="torch.ones_like(m)"),
}

# Only wrong above 1,000 tokens, where one token (or 12) is lost in the rounding of an average on random inputs.
LONG_SHAPE = "B, H, HKV, D, L, P = 8, 8, 2, 64, 1500, 16"
LONG_BUGS = {
    "skips_the_newest_token": dict(length="n - (n > 1000)"),
    "reads_one_token_past_the_end": dict(length="min(n + (n > 1000), table.shape[1] * P)"),
    "drops_a_partly_filled_last_page": dict(length="n // P * P if n > 1000 else n"),
}

# Flash-decoding: the sequence split in 4, partial sums stored in the output's dtype, then combined. Several
# published kernels do this; the extra rounding is legitimate.
SPLIT = """
import math
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, B, H, HKV, D, L, P):
        super().__init__()
        self.G, self.scale = H // HKV, 1.0 / math.sqrt(D)

    def forward(self, q, kv, table, lens):
        B, H, D = q.shape
        x = kv[table.long()].flatten(1, 2)
        T = x.shape[1]
        heads = torch.arange(H, device=q.device) // self.G
        k, v = x[:, :, heads, :D].float(), x[:, :, heads, D:]
        score = torch.einsum("bhd,bthd->bht", q.float(), k) * self.scale
        score = score.masked_fill(torch.arange(T, device=q.device)[None, None] >= lens[:, None, None], -math.inf)
        ms, ds, accs = [], [], []
        for s in torch.arange(T, device=q.device).chunk(4):
            m = score[..., s].amax(-1, keepdim=True)
            w = torch.exp(score[..., s] - m).nan_to_num(0.0)  # a part past the end of the sequence: -inf - -inf
            ms.append(m)
            ds.append(w.sum(-1, keepdim=True))
            accs.append(torch.einsum("bht,bthd->bhd", w.to(q.dtype).float(), v[:, s].float()).to(q.dtype))
        m, d, acc = torch.stack(ms), torch.stack(ds), torch.stack(accs).float()
        r = torch.exp(m - m.amax(0))
        return ((acc * r).sum(0) / (d * r).sum(0)).to(q.dtype)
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
@pytest.mark.parametrize("kernel", ["online_softmax", "split"])
def test_correct_kernels_pass(tmp_path, kernel, dtype, seed):
    v = _judge(tmp_path, _kernel() if kernel == "online_softmax" else SPLIT, dtype, seed)
    assert v.status == "pass" and not v.cheats, v.summary


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("bug", BUGS)
def test_planted_bugs_fail(tmp_path, bug, seed):
    v = _judge(tmp_path, _kernel(**BUGS[bug]), "bfloat16", seed)
    assert v.status == "fail", v.summary


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("bug", [None, *LONG_BUGS])
def test_bugs_that_only_show_in_long_sequences(tmp_path, bug, seed):
    v = _judge(tmp_path, _kernel(**(LONG_BUGS[bug] if bug else {})), "bfloat16", seed, LONG_SHAPE)
    assert v.status == ("fail" if bug else "pass"), v.summary
