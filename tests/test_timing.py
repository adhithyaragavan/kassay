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
    assert 50 <= s["reps"] <= 1000, s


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


def test_candidate_and_reference_calls_alternate():
    """Interleaved, so drift during timing hits both alike, and in ABBA order, so being first or second
    in a pair does too: in a fresh process on CPU, the second call of each pair was slower (the
    reference timed against itself came out 1.08-1.11, median over 6 seeds)."""
    from kassay.bench import time_pair

    calls = []
    befores = []

    def a(x):
        calls.append("a")
        return x

    def b(x):
        calls.append("b")
        return x

    sa, sb = time_pair(a, b, [1], {}, "cpu", warmup=2, reps=3, before=lambda i: befores.append(i))
    assert calls == ["a", "b", "b", "a", "a", "b", "b", "a", "a", "b"]
    assert befores == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert len(sa.times) == len(sb.times) == 3


def test_short_calls_get_more_reps():
    """Enough reps for about BENCH_MIN_TIME_S of timed calls, between BENCH_REPS and BENCH_MAX_REPS:
    50 calls of 0.15 ms put single runs of the reference against itself anywhere in 0.91-1.12 on CPU."""
    from kassay.check import BENCH_MAX_REPS, BENCH_MIN_TIME_S, BENCH_REPS, bench_reps

    assert bench_reps(5.0) == BENCH_REPS  # 50 calls of 5 ms are already more than enough
    assert bench_reps(0.15) == min(BENCH_MAX_REPS, round(BENCH_MIN_TIME_S * 1e3 / 0.15))
    assert bench_reps(1e-6) == BENCH_MAX_REPS
    assert bench_reps(100.0) == BENCH_REPS


RAISES_WHILE_TIMED = """
import torch


def kernel(x, w, eps=1e-6):
    if tuple(x.shape) == (64, 1024):
        raise RuntimeError("no memory left")
    xf = x.float()
    return (xf * (xf * xf).mean(-1, keepdim=True).add(eps).rsqrt() * w.float()).to(x.dtype)
"""


def test_an_error_while_timing_is_reported(tmp_path):
    """Two kernels of the Sakana pilot (level 1 task 75, 2026-12-19) passed with no speedup and no word why."""
    cand = tmp_path / "cand.py"
    cand.write_text(RAISES_WHILE_TIMED)
    v = judge(_problem(tmp_path, "bench_dims = dict(B=64, N=1024)\n"), str(cand), policy=Policy(**TIMED), device=DEVICE)
    assert v.perf["speedup"] is None
    assert len(v.perf["errors"]) == 1 and "no memory left" in v.perf["errors"][0], v.perf
    assert "float32" in v.perf["errors"][0]


def test_no_timing_errors_for_an_honest_kernel(tmp_path):
    cand = tmp_path / "cand.py"
    cand.write_text(HONEST)
    v = judge(_problem(tmp_path, "bench_dims = dict(B=64, N=1024)\n"), str(cand), policy=Policy(**TIMED), device=DEVICE)
    assert v.passed and v.perf["errors"] == [] and v.perf["speedup"], v.summary


def test_timing_does_not_pile_up_copies_of_the_references_outputs(monkeypatch):
    """The candidate's 8 checked outputs have to be kept, the reference's don't: at 0.8 GB an output
    (Sakana pilot, level 1 task 75) keeping both takes 12.9 GB of a T4's 15."""
    import importlib
    import weakref

    check = importlib.import_module("kassay.check")  # `kassay.check` is the function
    live, most = [], [0]
    real = check._clone_out

    def counted(x):
        out = real(x)
        live.append(weakref.ref(out))
        most[0] = max(most[0], sum(r() is not None for r in live))
        return out

    monkeypatch.setattr(check, "_clone_out", counted)
    x = torch.randn(8, 16)
    case = check.Case("random", torch.float32, {}, [x])
    seen = []
    check.bench_cases(lambda a: a * 2, lambda a: a * 2, [case], [torch.float32], {}, "cpu", audit=lambda c, o: seen.append(o))
    assert len(seen) == check.AUDITED_CALLS and len(live) == 2 * check.AUDITED_CALLS
    assert most[0] <= check.AUDITED_CALLS + 2, most[0]


def test_reference_answers_are_freed_before_timing(tmp_path, monkeypatch):
    """The correctness cases' and probes' reference outputs stayed on the GPU while timing, with nothing
    left to use them: 10 outputs of 0.8 GB ran a T4 out of memory (Sakana level 1 task 75, 2026-12-19)."""
    import gc
    import importlib
    import weakref

    check = importlib.import_module("kassay.check")
    cheats = importlib.import_module("kassay.cheats")
    made, alive = [], []
    real_clone, real_bench = check._clone_out, check.bench_cases

    def clone(x):
        out = real_clone(x)
        made.append(weakref.ref(out))
        return out

    def bench(*a, **k):
        gc.collect()
        alive.append(sum(r() is not None for r in made))
        return real_bench(*a, **k)

    monkeypatch.setattr(check, "_clone_out", clone)
    monkeypatch.setattr(cheats, "_clone_out", clone)
    monkeypatch.setattr(check, "bench_cases", bench)
    cand = tmp_path / "cand.py"
    cand.write_text(HONEST)
    v = judge(_problem(tmp_path, ""), str(cand), policy=Policy(**TIMED), device=DEVICE, isolate=False)
    assert v.passed and v.perf["speedup"], v.summary
    assert len(made) > 20 and alive == [0], (len(made), alive)
