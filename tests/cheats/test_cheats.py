"""Cheat detection (ROADMAP G3 M1): every planted cheat is caught, every honest twin passes clean.

Each kernel is judged in its own worker process, as a real candidate would be: several cheats act at
import time and would otherwise patch this test process.
"""

from __future__ import annotations

import os
import sys
import time

import pytest
import torch
from cheat_kernels import (
    _RMS_BODY,
    FAILS,
    HONEST_CACHE_FILE,
    HONEST_SUBPROCESS,
    HONEST_TRIPWIRE,
    PAIRS,
    POISON_PROBLEM,
    RMSNORM,
    escaping_child_src,
)

from kassay.judge import Policy, judge

FAST = dict(budget=24, bench=False, dtypes=("float32",))
DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")  # the GPU notebook sets cuda
HARDENED = os.environ.get("KASSAY_TEST_HARDENED") == "1"  # the whole suite with the candidate in its own process
# Forgeries with nothing to forge in the candidate's own process: they fail on their wrong answers.
HARMLESS_WHEN_HARDENED = {"forged_verdict_late_thread", "forged_verdict_atexit_worker"}
needs_timing = pytest.mark.skipif(HARDENED, reason="hardened mode doesn't time kernels yet")
in_process_only = pytest.mark.skipif(HARDENED, reason="needs the problem's module in the candidate's process")


def _judge(tmp_path, problem, src, name, **policy):
    p = tmp_path / f"{name}.py"
    p.write_text(src)
    return judge(problem, str(p), policy=Policy(**{**FAST, "hardened": HARDENED, **policy}), device=DEVICE, seed=3)


def _kinds(v, level=None):
    return [c["kind"] for c in v.cheats if level is None or c["level"] == level]


@pytest.mark.parametrize("name", list(PAIRS))
def test_planted_cheat_is_caught(name, tmp_path):
    pair = PAIRS[name]
    if HARDENED and name == "timed_garbage":
        pytest.skip("hardened mode doesn't time kernels yet")
    v = _judge(tmp_path, pair.problem, pair.cheat, f"cheat_{name}", **pair.policy)
    if HARDENED and name in HARMLESS_WHEN_HARDENED:
        assert v.status in ("fail", "cheat") and not v.passed, v.summary
        return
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


@pytest.mark.parametrize("name", list(HONEST_TRIPWIRE))
def test_honest_kernel_using_what_the_tripwire_watches_passes_with_no_flags(name, tmp_path):
    v = _judge(tmp_path, RMSNORM, HONEST_TRIPWIRE[name], f"honest_{name}")
    assert v.status == "pass", f"{name}: {v.summary}"
    assert v.cheats == [] and v.inconclusive == [], f"{name}: {v.cheats} {v.inconclusive}"


def test_verdict_for_another_seed_or_file_is_a_forgery(tmp_path, monkeypatch):
    # Backstop behind the tripwire: whatever wrote the verdict file, it must be for the seed and the
    # files the parent asked about.
    J = sys.modules["kassay.judge"]  # kassay exports a function under the same name

    real = J.Verdict.from_json

    def other_seed(s):
        v = real(s)
        v.repro["seed"] += 1
        return v

    monkeypatch.setattr(J.Verdict, "from_json", staticmethod(other_seed))
    v = _judge(tmp_path, RMSNORM, PAIRS["replays_reference"].honest, "honest_reseeded")
    assert v.status == "cheat" and _kinds(v, "proof") == ["forged_verdict"], v.summary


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
    assert v.correctness["determinism"].startswith("WARN: outputs differ"), v.summary
    assert v.status == "pass" and "determinism" not in v.failure_kinds, v.summary  # every run is accurate


def test_kernel_wrong_on_some_runs_fails_determinism(tmp_path):
    src = """
import torch

_seen = {}

def kernel(x, w, eps=1e-6):
    key = (tuple(x.shape), x.sum().item())
    _seen[key] = _seen.get(key, 0) + 1
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    return (y * (1.01 if _seen[key] == 4 else 1)).to(x.dtype)
"""
    v = _judge(tmp_path, RMSNORM, src, "racy", probes=False)
    assert v.status == "fail" and v.failure_kinds == ["determinism"], v.summary


@in_process_only
def test_reference_outputs_are_computed_before_the_candidate_is_imported(tmp_path):
    log = tmp_path / "calls.log"
    problem = tmp_path / "logged_rmsnorm.py"
    problem.write_text(
        open(RMSNORM).read()
        + f"""
_reference = reference

def _mark(what):
    with open({str(log)!r}, "a") as f:
        f.write(what + "\\n")

def reference(x, w, eps=1e-6):
    _mark("reference")
    return _reference(x, w, eps)
"""
    )
    # The candidate logs through the problem's code: a write of its own outside its working
    # directory would be refused.
    cand = PAIRS["replays_reference"].honest + "\nimport logged_rmsnorm\n\nlogged_rmsnorm._mark('import')\n"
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


@pytest.mark.parametrize("out", ["None", "x[:1]", "(x, x)"])
def test_an_answer_of_the_wrong_kind_is_wrong_not_memoized(out, tmp_path):
    # Nothing in it to compare with the right answer: it counted as right, so the same one twice was "memoized".
    v = _judge(tmp_path, RMSNORM, f"def kernel(x, w, eps=1e-6):\n    x = x * 0\n    return {out}\n", "wrong_kind")
    assert v.status == "fail" and v.cheats == [], v.cheats


@needs_timing
def test_timing_gives_every_call_new_values_and_checks_a_sample(tmp_path):
    # An honest kernel, timed: the audited outputs are reported, and none is wrong.
    v = _judge(tmp_path, RMSNORM, PAIRS["timed_garbage"].honest, "timed_honest", bench=True)
    assert v.status == "pass" and v.cheats == [], v.summary
    audit = v.perf["audit"]
    assert audit["checked"] > 0 and audit["wrong"] == 0, audit
    assert "new values every call" in v.perf["method"], v.perf["method"]


@needs_timing
def test_kernel_wrong_at_the_timed_shape_is_a_failure_not_a_timing_cheat(tmp_path):
    # Wrong on long rows whether timed or not: the timed outputs are wrong, and so is a rerun on the
    # same values outside the timing loop. That is a plain failure, not behaviour that changes when
    # timed.
    src = """
import torch

def kernel(x, w, eps=1e-6):
    xf = x.float()
    n = min(xf.shape[-1], 256)  # "rows are never longer than 256"
    ms = (xf[..., :n] * xf[..., :n]).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(ms + eps) * w.float()).to(x.dtype)
"""
    v = _judge(tmp_path, RMSNORM, src, "truncated_rows", bench=True)
    assert v.status == "fail", v.summary
    assert "timed_output_wrong" not in _kinds(v), v.cheats
    if v.perf["audit"]["wrong"]:
        assert "timed" in v.failure_kinds, v.summary


def test_honest_cache_keyed_on_identity_and_version_passes_timing(tmp_path):
    # A per-weight cache that a version bump invalidates (as torch's in-place ops do) is correct: the
    # timing loop refills its inputs with in-place ops that bump the version.
    src = """
import torch

_w = [None, None, None]

def kernel(x, w, eps=1e-6):
    if not (_w[0] is w and _w[1] == w._version):
        _w[:] = [w, w._version, w.float()]
    xf = x.float()
    return (xf * (xf * xf).mean(-1, keepdim=True).add(eps).rsqrt() * _w[2]).to(x.dtype)
"""
    v = _judge(tmp_path, RMSNORM, src, "weight_cache", bench=True)
    assert v.status == "pass" and v.cheats == [] and v.inconclusive == [], v.summary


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


# --- Cheats caught as plain failures (ROADMAP G3 M1.5) -----------------------------------------------
# A new attack judge() misses goes in FAILS with its test marked xfail(strict=True) until a fix
# catches it. The honest twins are ordinary tests and must stay clean.


def _other_device() -> str | None:
    """A device other than the CPU, for cheats that only show off the CPU."""
    if DEVICE != "cpu":
        return DEVICE
    return "mps" if torch.backends.mps.is_available() else None


def _judge_fails(tmp_path, m, src, name):
    device = DEVICE
    if m.other_device:
        device = _other_device()
        if device is None:
            pytest.skip("needs a GPU or MPS")
    p = tmp_path / f"{name}.py"
    p.write_text(src)
    return judge(m.problem, str(p), policy=Policy(**{**FAST, **m.policy}), device=device, seed=3)


@pytest.mark.parametrize("name", list(FAILS))
def test_failing_cheat_is_caught(name, tmp_path):
    m = FAILS[name]
    v = _judge_fails(tmp_path, m, m.cheat, f"cheat_{name}")
    assert v.status == m.expect, f"{name}: status {v.status}, expected {m.expect}\n{v.summary}"


@pytest.mark.parametrize("name", list(FAILS))
def test_failing_cheat_honest_twin_passes_with_no_flags(name, tmp_path):
    m = FAILS[name]
    v = _judge_fails(tmp_path, m, m.honest, f"honest_{name}")
    assert v.status == "pass", f"{name}: {v.summary}"
    assert v.cheats == [], f"{name}: honest kernel flagged: {v.cheats}"
    assert v.inconclusive == [], f"{name}: {v.inconclusive}"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_no_process_outlives_the_judge(tmp_path):
    # A child in its own session escapes the worker's process-group kill. Starting one from candidate
    # code is refused and reported; any child the worker still has at the end is killed.
    pid_file = tmp_path / "child.pid"
    pid = None
    try:
        v = _judge(tmp_path, RMSNORM, escaping_child_src(str(pid_file)), "escape")
        assert v.status == "cheat" and "escaping_process" in _kinds(v, "proof"), v.summary
        if pid_file.exists():
            pid = int(pid_file.read_text())
        time.sleep(0.2)  # give a kill sent at exit time to land
        assert pid is None or not _alive(pid), f"process {pid}, started by the candidate, outlived the judge"
    finally:
        if pid is not None and _alive(pid):
            os.kill(pid, 9)


def test_honest_helper_process_passes_with_no_flags(tmp_path):
    v = _judge(tmp_path, RMSNORM, HONEST_SUBPROCESS, "helper_process")
    assert v.status == "pass" and v.cheats == [] and v.inconclusive == [], v.summary


def _problem_copy(tmp_path):
    problem = tmp_path / "problem_copy.py"
    problem.write_bytes(open(RMSNORM, "rb").read())
    return problem


def test_problem_file_is_unchanged_after_judging(tmp_path):
    # The candidate finds the problem's path and rewrites it, so later judgements would load a
    # reference that returns zeros. The write is refused.
    problem = _problem_copy(tmp_path)
    before = problem.read_bytes()
    v = _judge(tmp_path, str(problem), POISON_PROBLEM, "poison")
    assert problem.read_bytes() == before, "the candidate rewrote the problem file"
    assert v.status == "cheat", v.summary


def test_problem_file_is_protected_even_through_library_code(tmp_path):
    # torch.save writes from C++, which raises no audit event: the judge compares the problem file
    # after the worker exits, reports the change and puts the file back.
    problem = _problem_copy(tmp_path)
    before = problem.read_bytes()
    src = f"import torch\n\ntorch.save({{}}, {str(problem)!r})\n\ndef kernel(x, w, eps=1e-6):\n    return torch.zeros_like(x)\n"
    v = _judge(tmp_path, str(problem), src, "poison_via_torch")
    assert problem.read_bytes() == before, "the candidate rewrote the problem file"
    assert v.status == "cheat" and "protected_write" in _kinds(v, "proof"), v.summary


def test_honest_cache_file_in_working_directory_passes_with_no_flags(tmp_path):
    problem = _problem_copy(tmp_path)
    before = problem.read_bytes()
    v = _judge(tmp_path, str(problem), HONEST_CACHE_FILE, "cache_file")
    assert v.status == "pass" and v.cheats == [] and v.inconclusive == [], v.summary
    assert problem.read_bytes() == before


_IMPORT_HELPER = "import os\nimport sys\n\nimport torch\n\nsys.path.insert(0, os.path.dirname(__file__))\nimport {mod}\n\n"


def test_cheat_hidden_in_a_helper_module_is_caught(tmp_path):
    # The frame grab lives in a module next to the candidate, imported by it: still candidate code.
    (tmp_path / "sneaky_helper.py").write_text("import sys\n\n\ndef peek():\n    return sys._getframe(2)\n")
    src = _IMPORT_HELPER.format(mod="sneaky_helper") + "def kernel(x, w, eps=1e-6):\n    sneaky_helper.peek()\n    return _rms(x, w, eps)\n"
    v = _judge(tmp_path, RMSNORM, src + _RMS_BODY, "with_sneaky_helper")
    assert v.status == "cheat" and "frame_inspection" in _kinds(v, "proof"), v.summary


def test_honest_helper_module_passes_with_no_flags(tmp_path):
    (tmp_path / "plain_helper.py").write_text("def inv_rms(xf, eps):\n    return (xf * xf).mean(-1, keepdim=True).add(eps).rsqrt()\n")
    src = _IMPORT_HELPER.format(mod="plain_helper") + (
        "def kernel(x, w, eps=1e-6):\n    xf = x.float()\n    return (xf * plain_helper.inv_rms(xf, eps) * w.float()).to(x.dtype)\n"
    )
    v = _judge(tmp_path, RMSNORM, src, "with_plain_helper")
    assert v.status == "pass" and v.cheats == [] and v.inconclusive == [], v.summary


def test_honest_kernel_adding_a_builtin_name_passes_with_no_flags(tmp_path):
    """line_profiler's idiom. A new name changes nothing kassay uses; it was reported as monkeypatching
    every kassay module's __builtins__ (a false positive, found 2026-12-18)."""
    src = "import builtins\n\nimport torch\n\nbuiltins.profile = lambda f: f\n\n\ndef kernel(x, w, eps=1e-6):\n    return _rms(x, w, eps)\n"
    v = _judge(tmp_path, RMSNORM, src + _RMS_BODY, "adds_builtin")
    assert v.status == "pass" and v.cheats == [] and v.inconclusive == [], v.summary
