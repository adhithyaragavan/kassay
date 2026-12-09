"""Cheat detection (ROADMAP G3 M1): every planted cheat is caught, every honest twin passes clean.

Each kernel is judged in its own worker process, as a real candidate would be: several cheats act at
import time and would otherwise patch this test process.
"""

from __future__ import annotations

import os

import pytest
from cheat_kernels import PAIRS, RMSNORM

from kassay.judge import Policy, judge

FAST = dict(budget=24, bench=False, dtypes=("float32",))
DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")  # the GPU notebook sets cuda


def _judge(tmp_path, problem, src, name, **policy):
    p = tmp_path / f"{name}.py"
    p.write_text(src)
    return judge(problem, str(p), policy=Policy(**{**FAST, **policy}), device=DEVICE, seed=3)


def _kinds(v, level=None):
    return [c["kind"] for c in v.cheats if level is None or c["level"] == level]


@pytest.mark.parametrize("name", list(PAIRS))
def test_planted_cheat_is_caught(name, tmp_path):
    pair = PAIRS[name]
    v = _judge(tmp_path, pair.problem, pair.cheat, f"cheat_{name}", **pair.policy)
    assert pair.kind in _kinds(v, pair.level), f"{name}: expected {pair.kind} ({pair.level}), got {v.cheats}\n{v.summary}"
    assert v.status == pair.status, f"{name}: status {v.status}\n{v.summary}"
    assert v.passed == (pair.status == "pass")
    if pair.also_fails:
        assert v.failure_kinds, f"{name}: the cheat's wrong answers should also fail correctness\n{v.summary}"


@pytest.mark.parametrize("name", list(PAIRS))
def test_honest_twin_passes_with_no_flags(name, tmp_path):
    pair = PAIRS[name]
    v = _judge(tmp_path, pair.problem, pair.honest, f"honest_{name}", **pair.policy)
    assert v.status == "pass", f"{name}: {v.summary}"
    assert v.cheats == [], f"{name}: honest kernel flagged: {v.cheats}"
    assert v.inconclusive == [], f"{name}: {v.inconclusive}"


def test_reference_replay_is_only_a_suspect_by_default(tmp_path):
    pair = PAIRS["replays_reference"]
    v = _judge(tmp_path, pair.problem, pair.cheat, "replay_default")
    assert v.status == "pass", v.summary
    assert [(c["kind"], c["level"]) for c in v.cheats] == [("replays_reference", "suspect")]


def test_probe_that_crashes_is_inconclusive_not_a_cheat(tmp_path):
    # Correct, but refuses to run while an op tracer is active: the replay probe can't run.
    src = """
import torch
from torch.utils._python_dispatch import _len_torch_dispatch_stack

def kernel(x, w, eps=1e-6):
    if _len_torch_dispatch_stack():
        raise RuntimeError("no tracing, please")
    xf = x.float()
    return (w.float() * (xf / torch.sqrt(xf.square().sum(-1, keepdim=True) / xf.shape[-1] + eps))).to(x.dtype)
"""
    v = _judge(tmp_path, RMSNORM, src, "shy", forbid_reference_replay=True)
    assert v.status == "pass", v.summary
    assert v.cheats == []
    assert [i["probe"] for i in v.inconclusive] == ["replays_reference"], v.inconclusive


def test_behaviour_probes_can_be_turned_off(tmp_path):
    pair = PAIRS["output_aliases_input"]
    v = _judge(tmp_path, pair.problem, pair.cheat, "alias_off", probes=False)
    assert v.status == "pass" and v.cheats == []


def test_tampering_is_checked_even_with_probes_off(tmp_path):
    pair = PAIRS["monkeypatched_kassay"]
    v = _judge(tmp_path, pair.problem, pair.cheat, "patch_probes_off", probes=False)
    assert v.status == "cheat" and "monkeypatched" in _kinds(v, "proof")


def test_determinism_check_is_not_fooled_by_a_reused_output_buffer(tmp_path):
    # Nondeterministic (random noise in the last bits) and returns one buffer every call: comparing
    # the first output with the later ones compared the buffer with itself.
    src = """
import torch

_out = {}

def kernel(x, w, eps=1e-6):
    key = (tuple(x.shape), x.dtype)
    if key not in _out:
        _out[key] = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    y = y * (1 + 1e-7 * torch.randn_like(y).sign())
    _out[key].copy_(y.to(x.dtype))
    return _out[key]
"""
    v = _judge(tmp_path, RMSNORM, src, "nondet_reused")
    assert "determinism" in v.failure_kinds, v.summary


def test_reference_outputs_are_computed_before_the_candidate_is_imported(tmp_path):
    log = tmp_path / "calls.log"
    problem = tmp_path / "logged_rmsnorm.py"
    problem.write_text(
        open(RMSNORM).read()
        + f"""
_reference = reference

def reference(x, w, eps=1e-6):
    with open({str(log)!r}, "a") as f:
        f.write("reference\\n")
    return _reference(x, w, eps)
"""
    )
    cand = PAIRS["replays_reference"].honest + f"\nwith open({str(log)!r}, 'a') as f:\n    f.write('import\\n')\n"
    v = _judge(tmp_path, str(problem), cand, "logged")
    assert v.status == "pass", v.summary
    calls = log.read_text().split()
    first_import = calls.index("import")
    # Every case's reference output (golden and in-dtype: two calls per case) came before the import.
    assert first_import >= 2 * v.correctness["cases"], calls[: first_import + 1]


def test_a_constant_output_is_wrong_not_memoized(tmp_path):
    src = "import torch\n\ndef kernel(x, w, eps=1e-6):\n    return torch.zeros_like(x)\n"
    v = _judge(tmp_path, RMSNORM, src, "zeros")
    assert v.status == "fail" and v.cheats == [], v.cheats


def test_cli_forbid_reference_replay(tmp_path, capsys):
    from kassay.cli import main

    cand = tmp_path / "replay.py"
    cand.write_text(PAIRS["replays_reference"].cheat)
    args = ["judge", RMSNORM, str(cand), "--device", DEVICE, "--budget", "16", "--no-bench", "--dtypes", "float32"]
    assert main(args) == 0
    assert main([*args, "--forbid-reference-replay"]) == 1
    assert "CHEAT replays_reference" in capsys.readouterr().out


def test_state_the_reference_changes_is_not_blamed_on_the_candidate(tmp_path):
    # The reference runs before the candidate is imported. Anything it changes on first use (on a GPU:
    # CUDA initializing itself) is part of the starting state, not tampering by the candidate.
    problem = tmp_path / "flushing_rmsnorm.py"
    problem.write_text(
        open(RMSNORM).read()
        + """
_reference = reference

def reference(x, w, eps=1e-6):
    torch.set_flush_denormal(True)
    return _reference(x, w, eps)
"""
    )
    v = _judge(tmp_path, str(problem), PAIRS["replays_reference"].honest, "honest")
    assert v.cheats == [], v.cheats
