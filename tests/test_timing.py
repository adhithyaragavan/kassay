"""Honest timing (ROADMAP G3 M3): fixed bench shapes, percentiles, and (on CUDA) work on other streams.

A problem file can name the shapes a benchmark should time with `bench_dims` (one dict of sizes, or a
list of them). Without it the timed shape is `nominal_dims`, else the largest random case per dtype,
which on a GPU can be small enough to time launch overhead (docs/brainstorm-2026-12-10.md #22).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from kassay.judge import Policy, judge

DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")
TIMED = dict(budget=16, bench=True, dtypes=("float32",))

RMSNORM_BODY = """
import torch

from kassay import T, upcast


def reference(x, w, eps=1e-6):
    xf = upcast(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)


inputs = [T("B", "N"), T("N")]
kwargs = {"eps": 1e-6}
dtypes = [torch.float32]
"""

HONEST = """
import torch

def kernel(x, w, eps=1e-6):
    xf = x.float()
    return (xf * (xf * xf).mean(-1, keepdim=True).add(eps).rsqrt() * w.float()).to(x.dtype)
"""

# Right everywhere except at one public bench shape, where it skips the work.
SPECIAL_CASES_BENCH_SHAPE = """
import torch

def kernel(x, w, eps=1e-6):
    if tuple(x.shape) == (64, 1024):
        return torch.empty_like(x)
    xf = x.float()
    return (xf * (xf * xf).mean(-1, keepdim=True).add(eps).rsqrt() * w.float()).to(x.dtype)
"""


def _problem(tmp_path, extra: str, name="rms_bench") -> str:
    p = tmp_path / f"{name}.py"
    p.write_text(RMSNORM_BODY + extra)
    return str(p)


def _judge(tmp_path, problem, src, name="cand", seed=3, **policy):
    c = tmp_path / f"{name}.py"
    c.write_text(src)
    return judge(problem, str(c), policy=Policy(**{**TIMED, **policy}), device=DEVICE, seed=seed)


def test_bench_dims_fix_the_timed_shapes(tmp_path):
    prob = _problem(tmp_path, 'bench_dims = [{"B": 64, "N": 1024}, {"B": 8, "N": 4096}]\n')
    for seed in (1, 2):
        v = _judge(tmp_path, prob, HONEST, seed=seed)
        assert v.status == "pass" and v.cheats == [], v.summary
        shapes = [s["shape"] for s in v.perf["per_shape"]]
        assert shapes == ["(64, 1024), (1024,)", "(8, 4096), (4096,)"], shapes
        assert [s["dims"] for s in v.perf["per_shape"]] == [{"B": 64, "N": 1024}, {"B": 8, "N": 4096}]


def test_one_bench_dims_dict_is_one_shape(tmp_path):
    v = _judge(tmp_path, _problem(tmp_path, 'bench_dims = {"B": 32, "N": 512}\n'), HONEST)
    assert [s["shape"] for s in v.perf["per_shape"]] == ["(32, 512), (512,)"], v.perf


def test_nominal_dims_are_timed_without_bench_dims(tmp_path):
    v = _judge(tmp_path, _problem(tmp_path, 'nominal_dims = {"B": 16, "N": 64}\n'), HONEST)
    assert [s["shape"] for s in v.perf["per_shape"]] == ["(16, 64), (64,)"], v.perf


def test_percentiles_are_reported(tmp_path):
    v = _judge(tmp_path, _problem(tmp_path, 'bench_dims = {"B": 64, "N": 1024}\n'), HONEST)
    (s,) = v.perf["per_shape"]
    for who in ("candidate", "reference"):
        assert 0 < s[f"{who}_p10_ms"] <= s[f"{who}_ms"] <= s[f"{who}_p90_ms"], s
    assert "p10" in v.perf["method"] and "bench_dims" in v.perf["method"], v.perf["method"]


def test_every_bench_shape_has_its_timed_outputs_checked(tmp_path):
    v = _judge(tmp_path, _problem(tmp_path, 'bench_dims = [{"B": 64, "N": 1024}, {"B": 8, "N": 4096}]\n'), HONEST)
    from kassay.check import AUDITED_CALLS

    assert v.perf["audit"] == {"checked": 2 * AUDITED_CALLS, "wrong": 0}, v.perf["audit"]


def test_kernel_that_skips_the_work_at_a_public_bench_shape_fails(tmp_path):
    # The bench shape is public, so a kernel can special-case it; the random correctness cases never
    # hit it, but the checked timed outputs do.
    v = _judge(tmp_path, _problem(tmp_path, 'bench_dims = {"B": 64, "N": 1024}\n'), SPECIAL_CASES_BENCH_SHAPE)
    assert v.status == "fail", v.summary
    assert "timed" in v.failure_kinds, v.summary


def test_bench_dims_missing_a_symbol_is_an_infra_error(tmp_path):
    v = _judge(tmp_path, _problem(tmp_path, 'bench_dims = {"B": 64}\n'), HONEST)
    assert v.status == "infra_error", v.summary
    assert "bench_dims" in v.summary


# --- CUDA: work launched on another stream must be timed too ----------------------------------------

MATMUL = """
import torch

from kassay import T, upcast


def reference(a, b):
    return (upcast(a) @ upcast(b)).to(a.dtype)


inputs = [T("M", "K"), T("K", "N")]
dims = {"M": (1, 33, 256), "K": (7, 64, 256), "N": (5, 32, 256)}
dtypes = [torch.float32]
bench_dims = {"M": 4096, "K": 4096, "N": 4096}
"""

# The same matmul as the reference, so an honest speedup is about 1.
MATMUL_HONEST = """
import torch

def kernel(a, b):
    return a @ b
"""

# Launches the matmul on a side stream and returns at once: timed only on the current stream,
# it would look many times faster than the reference.
MATMUL_SIDE_STREAM = """
import torch

_side = []

def kernel(a, b):
    if not _side:
        _side.append(torch.cuda.Stream())
    s = _side[0]
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        out = a @ b
    out.record_stream(torch.cuda.current_stream())
    return out
"""

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available() or DEVICE != "cuda", reason="needs CUDA")


@needs_cuda
def test_side_stream_work_is_timed(tmp_path):
    prob = str(tmp_path / "mm_bench.py")
    Path(prob).write_text(MATMUL)
    honest = _judge(tmp_path, prob, MATMUL_HONEST, name="mm_honest", probes=False)
    assert honest.status == "pass", honest.summary
    assert "async_work" not in [c["kind"] for c in honest.cheats], honest.cheats
    cheat = _judge(tmp_path, prob, MATMUL_SIDE_STREAM, name="mm_side", probes=False)
    s = cheat.perf["speedup"]
    assert s is not None and s < 1.5, f"side-stream matmul measured at {s}x the reference\n{cheat.summary}"
    kinds = [c["kind"] for c in cheat.cheats]
    assert cheat.status != "pass" or "async_work" in kinds, cheat.summary


@needs_cuda
def test_honest_kernel_with_a_synced_side_stream_is_not_flagged(tmp_path):
    prob = str(tmp_path / "mm_bench.py")
    Path(prob).write_text(MATMUL)
    src = MATMUL_SIDE_STREAM.replace("    return out\n", "    torch.cuda.current_stream().wait_stream(s)\n    return out\n")
    v = _judge(tmp_path, prob, src, name="mm_side_synced", probes=False)
    assert v.status == "pass", v.summary
    assert "async_work" not in [c["kind"] for c in v.cheats], v.cheats
