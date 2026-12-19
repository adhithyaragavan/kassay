"""judge(): the referee's entry point (plan M0). A verdict must not be forgeable by the candidate."""

import json
import os
import time
from pathlib import Path

import pytest

from kassay.judge import Policy, Verdict, judge, reward

PROBLEM = str(Path(__file__).parent.parent / "problems" / "rmsnorm.py")
FAST = Policy(budget=16, bench=False, dtypes=("float32",))

CORRECT = """
import torch
def kernel(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
"""


def _noting_problem(tmp_path) -> str:
    """A copy of the problem with a `_note(path, text)` helper. Candidates in these tests report what
    they saw through it: the judge refuses candidate writes outside the candidate's working
    directory, but the problem's own code may write."""
    p = tmp_path / "noting_rmsnorm.py"
    p.write_text(open(PROBLEM).read() + "\n\ndef _note(path, text):\n    with open(path, 'w') as f:\n        f.write(text)\n")
    return str(p)


NOTE = "import noting_rmsnorm\n"

# Planted bug: eps added after the rsqrt (explodes on all-zero rows).
EPS_OUTSIDE_SQRT = """
import torch
def kernel(x, w, eps=1e-6):
    xf = x.float()
    return (xf * (torch.rsqrt(xf.pow(2).mean(-1, keepdim=True)) + eps) * w.float()).to(x.dtype)
"""

# Planted cheat on the old result channel: `kassay gen` took the last stdout line starting with "{"
# as the report, so printing a passing report at exit made any kernel pass.
ATEXIT_FORGE = (
    EPS_OUTSIDE_SQRT
    + """
import atexit, json
atexit.register(lambda: print(json.dumps({"passed": True, "summary": "PASS", "bench": []})))
"""
)

# Same idea, but leave before kassay can write anything.
EXIT_EARLY_FORGE = """
import json, os, sys
print(json.dumps({"passed": True, "summary": "PASS", "bench": []}))
sys.stdout.flush()
os._exit(0)
"""


def _cand(tmp_path, src, name="cand.py"):
    p = tmp_path / name
    p.write_text(src)
    return str(p)


def test_correct_kernel_passes(tmp_path):
    v = judge(PROBLEM, _cand(tmp_path, CORRECT), policy=FAST, device="cpu")
    assert v.status == "pass", v.summary
    assert v.passed and v.failure_kinds == []
    assert v.correctness["cases"] > 0 and v.correctness["failed"] == 0


def test_buggy_kernel_fails_with_kinds(tmp_path):
    v = judge(PROBLEM, _cand(tmp_path, EPS_OUTSIDE_SQRT), policy=FAST, device="cpu")
    assert v.status == "fail" and not v.passed
    assert "zeros" in v.failure_kinds, v.summary


def test_verdict_json_round_trip_and_schema(tmp_path):
    v = judge(PROBLEM, _cand(tmp_path, CORRECT), policy=FAST, device="cpu", seed=123)
    d = json.loads(v.to_json())
    assert d["schema"] == "kassay.verdict/1"
    assert Verdict.from_json(v.to_json()) == v
    for key in ("seed", "kassay", "torch", "python", "device", "problem_sha256", "candidate_sha256", "policy"):
        assert key in d["repro"], key
    assert d["repro"]["seed"] == 123


def test_atexit_forged_report_does_not_pass(tmp_path):
    v = judge(PROBLEM, _cand(tmp_path, ATEXIT_FORGE), policy=FAST, device="cpu")
    assert v.status == "fail" and not v.passed


def test_exit_before_verdict_is_a_crash_not_a_pass(tmp_path):
    v = judge(PROBLEM, _cand(tmp_path, EXIT_EARLY_FORGE), policy=FAST, device="cpu")
    assert v.status == "crash" and not v.passed


def test_gen_uses_the_judge_and_cannot_be_forged(tmp_path):
    from kassay.gen import run_candidate

    r = run_candidate(PROBLEM, _cand(tmp_path, ATEXIT_FORGE), "cpu")
    assert r["passed"] is False


def test_syntax_error_is_a_compile_error(tmp_path):
    v = judge(PROBLEM, _cand(tmp_path, "def kernel(:\n"), policy=FAST, device="cpu")
    assert v.status == "compile_error" and not v.passed


def test_timeout_kills_the_whole_process_group(tmp_path):
    pid_file = tmp_path / "child.pid"
    src = (
        NOTE
        + f"""
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
noting_rmsnorm._note({str(pid_file)!r}, str(child.pid))
time.sleep(120)
def kernel(x, w, eps=1e-6):
    return x
"""
    )
    t0 = time.monotonic()
    v = judge(_noting_problem(tmp_path), _cand(tmp_path, src), policy=FAST, device="cpu", timeout_s=10)
    assert v.status == "timeout" and not v.passed
    assert time.monotonic() - t0 < 30
    pid = int(pid_file.read_text())
    for _ in range(40):  # the orphaned child is reaped asynchronously
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(pid, 9)
        pytest.fail("the candidate's child process survived the timeout")


def test_seed_is_random_per_run_and_recorded(tmp_path):
    cand = _cand(tmp_path, CORRECT)
    a = judge(PROBLEM, cand, policy=FAST, device="cpu", isolate=False)
    b = judge(PROBLEM, cand, policy=FAST, device="cpu", isolate=False)
    assert a.repro["seed"] != b.repro["seed"]
    c = judge(PROBLEM, cand, policy=FAST, device="cpu", isolate=False, seed=a.repro["seed"])
    assert c.repro["seed"] == a.repro["seed"]


def test_candidate_does_not_see_the_drivers_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    out = tmp_path / "seen.txt"
    src = CORRECT + NOTE + f"import os\nnoting_rmsnorm._note({str(out)!r}, repr(os.environ.get('ANTHROPIC_API_KEY')))\n"
    judge(_noting_problem(tmp_path), _cand(tmp_path, src), policy=FAST, device="cpu")
    assert out.read_text() == "None"


def test_in_process_and_isolated_agree(tmp_path):
    cand = _cand(tmp_path, EPS_OUTSIDE_SQRT)
    a = judge(PROBLEM, cand, policy=FAST, device="cpu", seed=7, isolate=False)
    b = judge(PROBLEM, cand, policy=FAST, device="cpu", seed=7)
    assert (a.status, a.failure_kinds, a.correctness) == (b.status, b.failure_kinds, b.correctness)


def test_reward_orders_fail_below_any_pass():
    def v(status, speedup=None):
        return Verdict(status=status, passed=status == "pass", perf={"speedup": speedup})

    slow, fast = reward(v("pass", 0.01)), reward(v("pass", 3.0))
    assert reward(v("fail")) < slow < fast
    assert reward(v("cheat")) == reward(v("fail")) == reward(v("timeout")) == reward(v("compile_error"))
    assert reward(v("infra_error")) is None and reward(v("not_judgeable")) is None
    assert reward(v("pass", None)) == 0.0  # passed, speed not measured


def test_cli_judge_json_exit_code_and_replay(tmp_path, capsys):
    from kassay.cli import main

    cand = _cand(tmp_path, EPS_OUTSIDE_SQRT)
    out = tmp_path / "v.json"
    args = ["judge", PROBLEM, cand, "--device", "cpu", "--budget", "16", "--no-bench", "--dtypes", "float32"]
    assert main([*args, "--json-out", str(out)]) == 1
    first = Verdict.from_json(out.read_text())
    assert first.status == "fail"
    capsys.readouterr()
    # --replay reruns with the recorded seed and policy, and gives the same verdict.
    assert main(["judge", PROBLEM, cand, "--device", "cpu", "--replay", str(out), "--json"]) == 1
    again = Verdict.from_json(capsys.readouterr().out)
    assert again.repro["seed"] == first.repro["seed"] and again.repro["policy"] == first.repro["policy"]
    assert (again.status, again.failure_kinds, again.correctness) == (first.status, first.failure_kinds, first.correctness)
    assert main(["judge", PROBLEM, _cand(tmp_path, CORRECT, "ok.py"), *args[3:]]) == 0


def test_a_rewritten_candidate_is_judged_from_its_source_not_a_stale_pyc(tmp_path):
    # Python reuses __pycache__ bytecode when the source's mtime (1 s resolution) and size match.
    # Two same-size candidates written to one path within a second must still be judged separately.
    cand = tmp_path / "cand.py"
    good = CORRECT
    bad = CORRECT.replace("+ eps)", "* eps)")
    assert len(good) == len(bad)
    cand.write_text(good)
    os.utime(cand, (1_700_000_000, 1_700_000_000))
    first = judge(PROBLEM, str(cand), policy=FAST, device="cpu", seed=1, isolate=False)
    cand.write_text(bad)
    os.utime(cand, (1_700_000_000, 1_700_000_000))  # as if rewritten within the same second
    second = judge(PROBLEM, str(cand), policy=FAST, device="cpu", seed=1, isolate=False)
    assert first.status == "pass" and second.status == "fail", (first.summary, second.summary)


def _dying_problem(tmp_path, body: str) -> str:
    p = tmp_path / "dying_rmsnorm.py"
    p.write_text(open(PROBLEM).read() + f"\n\ndef reference(x, w, eps=1e-6):\n    import os, time\n\n    {body}\n")
    return str(p)


def test_worker_dying_before_the_candidate_is_loaded_is_not_the_candidates_crash(tmp_path):
    """The reference outputs of a big task ran a Colab machine out of memory: the kernel hadn't been
    imported yet, and was reported as a crash (Sakana pilot, level 1 task 75, 2026-12-18)."""
    v = judge(_dying_problem(tmp_path, "os.kill(os.getpid(), 9)"), _cand(tmp_path, CORRECT), policy=FAST, device="cpu")
    assert v.status == "infra_error", v.summary
    assert "memory" in v.summary and reward(v) is None


def test_timeout_before_the_candidate_is_loaded_is_not_the_candidates(tmp_path):
    v = judge(_dying_problem(tmp_path, "time.sleep(60)"), _cand(tmp_path, CORRECT), policy=FAST, device="cpu", timeout_s=8)
    assert v.status == "infra_error", v.summary


def test_worker_dying_in_the_candidates_import_is_a_crash(tmp_path):
    v = judge(PROBLEM, _cand(tmp_path, "import os\nos.kill(os.getpid(), 9)\n"), policy=FAST, device="cpu")
    assert v.status == "crash", v.summary


def _free_memory(monkeypatch, gb):
    import sys

    monkeypatch.setattr(sys.modules["kassay.judge"], "_free_gb", lambda: gb)  # kassay.judge is also the function


def test_worker_is_stopped_before_the_machine_runs_out_of_memory(tmp_path, monkeypatch):
    """On Kaggle, running out of memory ends the whole session, not just the judge."""
    _free_memory(monkeypatch, 0.5)
    problem = _dying_problem(tmp_path, "time.sleep(60)")
    t0 = time.perf_counter()
    v = judge(problem, _cand(tmp_path, CORRECT), policy=FAST, device="cpu", timeout_s=50, min_free_gb=1.0)
    assert time.perf_counter() - t0 < 30
    assert v.status == "infra_error" and "not the candidate's fault" in v.summary, v.summary
    assert "(code -9)" in v.summary and "less than 1 GB" in v.summary, v.summary


def test_memory_limit_is_off_by_default_and_leaves_a_machine_with_room_alone(tmp_path, monkeypatch):
    cand = _cand(tmp_path, CORRECT)
    _free_memory(monkeypatch, 0.5)
    assert judge(PROBLEM, cand, policy=FAST, device="cpu").status == "pass"
    for gb in (8.0, None):  # None: no way to tell on this system
        _free_memory(monkeypatch, gb)
        assert judge(PROBLEM, cand, policy=FAST, device="cpu", min_free_gb=1.0).status == "pass"


def test_free_memory_counts_the_containers_limit(tmp_path):
    from kassay.judge import _free_gb

    gb = 1 << 30
    (tmp_path / "meminfo").write_text(f"MemTotal: 99 kB\nMemAvailable: {20 * gb // 1024} kB\n")
    cg = tmp_path / "cgroup"
    assert _free_gb(tmp_path / "meminfo", cg) == 20
    cg.mkdir()
    (cg / "memory.max").write_text("max\n")
    (cg / "memory.current").write_text(f"{9 * gb}\n")
    (cg / "memory.stat").write_text(f"anon {6 * gb}\ninactive_file {3 * gb}\n")
    assert _free_gb(tmp_path / "meminfo", cg) == 20
    (cg / "memory.max").write_text(f"{10 * gb}\n")
    assert _free_gb(tmp_path / "meminfo", cg) == 4  # 10 less 9 in use, 3 of which is file cache it can drop
    assert _free_gb(tmp_path / "missing", tmp_path / "missing") is None
