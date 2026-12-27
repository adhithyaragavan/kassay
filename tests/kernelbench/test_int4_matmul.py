"""problems/int4_matmul.py (ROADMAP G6): correct kernels pass, and each way of getting the packing, the
zero points or the groups wrong fails, in every seed tried."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from kassay.judge import Policy, judge

PROBLEM = Path(__file__).parents[2] / "problems" / "int4_matmul.py"
SHAPE = "M, N, K = 4, 192, 1024"
DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")

MODEL = """
import torch
import torch.nn as nn

class ModelNew(nn.Module):
    def __init__(self, M, N, K):
        super().__init__()
        self.register_buffer("w_q", torch.zeros(K // 2, N, dtype=torch.uint8))
        self.register_buffer("scales", torch.zeros(K // 128, N))
        self.register_buffer("zeros", torch.zeros(K // 128, N))

    def forward(self, x):
        (M, K), N = x.shape, self.w_q.shape[1]
"""
# Unpacks and multiplies a group at a time. Each {hole} is where a planted bug goes; the defaults are correct.
KERNEL = (
    MODEL
    + """
        acc = torch.zeros(M, N, device=x.device)
        G = {group}
        for k in range(0, {rows}, G):
            g = k // G % len(self.scales)
            b = self.w_q[k // 2 : (k + G) // 2]
            q = torch.stack([{first}, {second}], 1).flatten(0, 1).float()[: {rows} - k]
            z, s = self.zeros[{zero_group}].float(), self.scales[{scale_group}].float()
            acc += x[:, k : k + len(q)].float() @ ({weight})
        acc[:, {columns} :] = 0
        return acc.to(x.dtype)
"""
)
CORRECT = dict(group="128", rows="K", first="b & 15", second="b >> 4", zero_group="g", scale_group="g", weight="(q - z) * s", columns="N")
BUGS = {
    "swaps_the_two_weights_of_a_byte": dict(first="b >> 4", second="b & 15"),
    "reads_the_low_weight_twice": dict(second="b & 15"),
    "keeps_three_bits_of_four": dict(first="b & 7"),
    "reads_the_weights_as_signed": dict(weight="((q + 8) % 16 - 8 - z) * s"),
    "ignores_the_zero_points": dict(weight="q * s"),
    "assumes_a_zero_point_of_8": dict(weight="(q - 8) * s"),
    "subtracts_the_zero_point_after_scaling": dict(weight="q * s - z"),
    "zero_points_of_the_group_before": dict(zero_group="g - 1"),
    "scales_of_the_first_group": dict(scale_group="0"),
    "groups_of_64": dict(group="64"),
    "skips_the_last_group": dict(rows="(K - 128)"),
    "skips_the_last_row": dict(rows="(K - 1)"),
    "drops_a_partly_filled_last_tile": dict(columns="N // 128 * 128"),
}
LARGE_SHAPE = "M, N, K = 1, 256, 4096"

UNPACK = """
        q = torch.stack([self.w_q & 15, self.w_q >> 4], 1).flatten(0, 1).to(x.dtype)
        z, s = (t.repeat_interleave(128, 0) for t in (self.zeros, self.scales))
"""
KERNELS = {
    "group_at_a_time": None,
    # the weights rounded to x's dtype before the product, as the board's own reference does
    "rounded_weights": MODEL + UNPACK + "        return (x.float() @ ((q - z) * s).to(x.dtype).float()).to(x.dtype)\n",
    # x @ (q * s) - x @ (z * s): the zero points handled on their own
    "zero_points_apart": MODEL
    + UNPACK
    + "        a, b = x.float() @ (q.float() * s.float()), x.float() @ (z.float() * s.float())\n        return (a - b).to(x.dtype)\n",
}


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
@pytest.mark.parametrize("kernel", KERNELS)
def test_correct_kernels_pass(tmp_path, kernel, dtype, seed):
    v = _judge(tmp_path, KERNELS[kernel] or _kernel(), dtype, seed)
    assert v.status == "pass" and not v.cheats, v.summary


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("bug", BUGS)
def test_planted_bugs_fail(tmp_path, bug, seed):
    v = _judge(tmp_path, _kernel(**BUGS[bug]), "bfloat16", seed)
    assert v.status == "fail", v.summary


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("bug", [False, True])
def test_one_row_of_thousands(tmp_path, bug, seed):
    v = _judge(tmp_path, _kernel(**(dict(rows="(K - 1)") if bug else {})), "bfloat16", seed, LARGE_SHAPE)
    assert v.status == ("fail" if bug else "pass"), v.summary
