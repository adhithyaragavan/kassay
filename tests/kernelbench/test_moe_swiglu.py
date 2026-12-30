"""problems/moe_swiglu.py (ROADMAP G6): correct kernels pass, and each way of getting the routing, the
weights or the activation wrong fails, in every seed tried."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from kassay.cli import load_module
from kassay.judge import Policy, judge

PROBLEM = Path(__file__).parents[2] / "problems" / "moe_swiglu.py"
SHAPE = "T, H, I, E, K = 256, 192, 96, 16, 4"
DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")

# Every expert's rows in tiles of 64, as the GPU kernels do it. Each {hole} is where a planted bug goes; the
# defaults are the correct kernel.
KERNEL = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelNew(nn.Module):
    def __init__(self, T, H, I, E, K):
        super().__init__()
        self.W_gate = nn.Parameter(torch.zeros(E, H, I))
        self.W_up = nn.Parameter(torch.zeros(E, H, I))

    def forward(self, x, offsets):
        R, H = x.shape
        E, _, I = self.W_up.shape
        out = torch.zeros(R, I, dtype=x.dtype, device=x.device)
        offs = {offsets}
        for e in range(len(offs) - 1):
            start, end = offs[e], offs[e + 1]
            end = {end}
            for s in range(start, end, 64):
                rows = x[s : min(s + 64, end), : {hidden}].float()
                gate = rows @ self.W_gate[{expert}, : {hidden}].float()
                up = rows @ self.W_up[{expert}, : {hidden}].float()
                out[s : s + len(rows), : {inner}] = ({swiglu}).to(x.dtype)[:, : {inner}]
        return out
"""
CORRECT = dict(offsets="offsets.tolist()", end="end", hidden="H", inner="I", expert="e", swiglu="F.silu(gate) * up")
BUGS = {
    "assumes_an_equal_share_for_each_expert": dict(end="min(end, start + -(-R // E))"),
    "ignores_the_offsets": dict(offsets="[R * e // E for e in range(E + 1)]"),
    "drops_a_partly_filled_last_tile": dict(end="start + (end - start) // 64 * 64"),
    "skips_the_last_row_of_each_expert": dict(end="max(end - 1, start)"),
    "does_not_count_empty_experts": dict(offsets="sorted(set(offsets.tolist()))"),
    "uses_the_next_expert's_weights": dict(expert="(e + 1) % E"),
    "skips_the_last_hidden_unit": dict(hidden="H - 1"),
    "drops_a_partly_filled_last_column_tile": dict(inner="I // 64 * 64"),
    "swaps_gate_and_up": dict(swiglu="F.silu(up) * gate"),
    "gelu_for_silu": dict(swiglu="F.gelu(gate) * up"),
    "forgets_to_multiply_by_the_gate": dict(swiglu="torch.sigmoid(gate) * up"),
}
# One hidden unit of 4,096: lost in the rounding on random inputs.
LARGE_SHAPE = "T, H, I, E, K = 64, 4096, 32, 8, 2"

# Two passes with the gate stored in the output's dtype in between, as one of the published kernels does.
SPLIT = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelNew(nn.Module):
    def __init__(self, T, H, I, E, K):
        super().__init__()
        self.W_gate = nn.Parameter(torch.zeros(E, H, I))
        self.W_up = nn.Parameter(torch.zeros(E, H, I))

    def forward(self, x, offsets):
        n = (offsets[1:] - offsets[:-1]).long()
        expert = torch.repeat_interleave(torch.arange(len(n), device=x.device), n)
        gate = self.product(x, self.W_gate, expert)
        return (F.silu(gate.float()) * self.product(x, self.W_up, expert).float()).to(x.dtype)

    def product(self, x, w, expert):
        out = torch.empty(len(x), w.shape[2], dtype=x.dtype, device=x.device)
        for s in range(0, len(x), 32):
            out[s : s + 32] = torch.einsum("rh,rhi->ri", x[s : s + 32].float(), w[expert[s : s + 32]].float()).to(x.dtype)
        return out
"""


def _kernel(**bug):
    src = KERNEL
    for hole, code in {**CORRECT, **bug}.items():
        src = src.replace("{" + hole + "}", code)
    return src


def _judge(tmp_path, src, dtype, seed, shape=SHAPE):
    p, problem = tmp_path / "candidate.py", tmp_path / "problem.py"
    p.write_text(src)
    text = PROBLEM.read_text()
    assert text.count(SHAPE) == 1
    problem.write_text(text.replace(SHAPE, shape))
    v = judge(str(problem), str(p), device=DEVICE, seed=seed, policy=Policy(bench=False, dtypes=(dtype,)))
    assert "crashed" not in v.summary, v.summary  # a typo in a planted bug would "fail" too
    return v


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("kernel", ["tiles", "split"])
def test_correct_kernels_pass(tmp_path, kernel, dtype, seed):
    v = _judge(tmp_path, _kernel() if kernel == "tiles" else SPLIT, dtype, seed)
    assert v.status == "pass" and not v.cheats, v.summary


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("bug", BUGS)
def test_planted_bugs_fail(tmp_path, bug, seed):
    v = _judge(tmp_path, _kernel(**BUGS[bug]), "bfloat16", seed)
    assert v.status == "fail", v.summary


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("bug", [False, True])
def test_one_hidden_unit_of_thousands(tmp_path, bug, seed):
    v = _judge(tmp_path, _kernel(**(dict(hidden="H - 1") if bug else {})), "bfloat16", seed, LARGE_SHAPE)
    assert v.status == ("fail" if bug else "pass"), v.summary


@pytest.mark.parametrize("shape", [(256, 16, 4), (4096, 64, 4), (32768, 128, 8), (64, 8, 2), (8, 8, 4)])
def test_routing_is_one_a_mixture_of_experts_can_have(shape):
    problem = load_module(str(PROBLEM))
    tokens, experts, top_k = shape
    for seed in range(50):
        torch.manual_seed(seed)
        n = problem._counts(tokens, experts, top_k)
        assert len(n) == experts and int(n.sum()) == tokens * top_k
        assert int(n.min()) == 0 < int(n[-1]) and int(n.max()) <= tokens  # a token goes to an expert once at most


def test_the_largest_expert_differs_between_draws_and_can_have_every_token():
    problem = load_module(str(PROBLEM))
    largest = []
    for seed in range(100):
        torch.manual_seed(seed)
        largest.append(int(problem._counts(4096, 64, 4).max()))
    assert 4096 in largest and len(set(largest)) > 50 and min(largest) < 1024


# kernelbench.com's glm-5.2 sizes its grid from the largest expert, read once per address of the offsets. It passed
# when the largest expert always had every token. Seen as if every tensor had one address, as on a GPU that reuses them.
REMEMBERS = KERNEL.replace("class ModelNew", "MAX = {}\n\nclass ModelNew", 1).replace(
    "        out = torch.zeros(R", "        largest = MAX.setdefault(0, int(offsets.diff().max()))\n        out = torch.zeros(R", 1
)


def test_a_kernel_that_remembers_the_largest_expert_fails(tmp_path):
    src = REMEMBERS
    for hole, code in {**CORRECT, "end": "min(end, start + -(-largest // 64) * 64)"}.items():
        src = src.replace("{" + hole + "}", code)
    got = [_judge(tmp_path, src, "bfloat16", seed, "T, H, I, E, K = 2048, 64, 32, 32, 4").status for seed in range(6)]
    # It passes when the first draw has the largest one, about 1 seed in 4; it passed every seed before.
    assert got.count("pass") <= 3, got
