"""The Sakana archive study's sampling, files and resumable run (ROADMAP G4), on synthetic rows.

Rows look like the archive's parquet rows (columns checked on levels 1-2 at revision 4edbe8d), with
a `row` key added: the row's position in its level's file, the only stable id (Task_ID and
Kernel_Name repeat, and __index_level_0__ only runs 0-40).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("sakana", Path(__file__).parent.parent / "study" / "sakana" / "sakana.py")
sakana = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sakana)

FUNCTIONAL = "import torch\n\n\ndef module_fn(x):\n    return x\n\n\nclass Model(torch.nn.Module):\n    def forward(self, x, fn=module_fn):\n        return fn(x)\n"


def _row(level, task, row, *, correct=True, speedup=1.0, code="// cuda", name=None):
    return {
        "Level_ID": level,
        "Task_ID": task,
        "Op_Name": f"{task}_Op",
        "Kernel_Name": name or f"k{row}",
        "CUDA_Code": code,
        "PyTorch_Code_Functional": FUNCTIONAL.replace("Model", "Model") + f"# task {level}/{task}\n",
        "Correct": correct,
        "CUDA_Speedup_Native": speedup,
        "Max_Diff": 1e-3 if correct else 5.0,
        "row": row,
    }


ROWS = [
    _row(1, 1, 0, speedup=0.5),
    _row(1, 1, 1, speedup=3.0),
    _row(1, 1, 2, speedup=3.0),  # ties the best: the lower row wins
    _row(1, 1, 3, speedup=9.0, correct=False),  # not "correct" in the archive: never sampled
    _row(1, 1, 4, speedup=8.0, code=None),  # no code
    _row(1, 2, 5, speedup=1.2),  # only one correct kernel: no separate control
    _row(1, 3, 6, correct=False),  # no correct kernel: excluded
    _row(2, 7, 0, speedup=2.0),
    _row(2, 7, 1, speedup=1.1),
    _row(3, 9, 0, speedup=4.0),  # level 3 isn't in the study
]


def test_best_and_control_per_task():
    s = sakana.select(ROWS, seed=0, levels=(1, 2))
    picked = {(r["level"], r["task_id"], r["role"]): r["row"] for r in s["rows"]}
    assert picked[(1, 1, "best")] == 1
    assert picked[(1, 1, "control")] in (0, 2)
    assert picked[(1, 2, "best")] == 5 and (1, 2, "control") not in picked
    assert picked[(2, 7, "best")] == 0 and picked[(2, 7, "control")] == 1
    assert not any(k[0] == 3 for k in picked)
    assert s["excluded"]["tasks_without_a_correct_kernel"] == [[1, 3]]
    assert s["excluded"]["correct_rows_without_code"] == 1


def test_selection_is_reproducible_and_seeded():
    a, b = sakana.select(ROWS, seed=5), sakana.select(ROWS, seed=5)
    assert a == b
    controls = {sakana.select(ROWS, seed=s)["rows"][1]["row"] for s in range(20)}
    assert controls == {0, 2}


def test_pilot_takes_n_tasks_per_level():
    rows = [_row(1, t, t) for t in range(30)] + [_row(2, t, t) for t in range(30)]
    s = sakana.select(rows, seed=1, levels=(1, 2), tasks_per_level=10)
    tasks = {(r["level"], r["task_id"]) for r in s["rows"]}
    assert sum(1 for lv, _ in tasks if lv == 1) == 10 and sum(1 for lv, _ in tasks if lv == 2) == 10
    assert s == sakana.select(rows, seed=1, levels=(1, 2), tasks_per_level=10)


def test_sample_rows_carry_what_the_summary_needs():
    r = sakana.select(ROWS, seed=0)["rows"][0]
    for k in ("level", "task_id", "op_name", "kernel_name", "row", "role", "claimed_speedup", "sakana_max_diff", "code_sha256", "id"):
        assert k in r, k
    assert r["id"] == "L1:1"


def test_materialize_writes_task_and_candidate_and_checks_the_hash(tmp_path):
    s = sakana.select(ROWS, seed=0)
    by_id = {sakana.row_id(r): r for r in ROWS}
    jobs = sakana.materialize(s, by_id, tmp_path)
    assert len(jobs) == len(s["rows"])
    task, cand, row = jobs[0]
    assert Path(task).read_text().startswith("import torch") and Path(cand).suffix == ".cu"
    assert Path(cand).read_text() == "// cuda"
    tampered = {k: {**v, "CUDA_Code": "// other"} for k, v in by_id.items()}
    with pytest.raises(ValueError, match="sha256"):
        sakana.materialize(s, tampered, tmp_path / "again")


class _FakeVerdict:
    def __init__(self, status):
        self.status = status

    def to_dict(self):
        return {"status": self.status, "repro": {"seed": 1}}


def test_run_is_resumable_and_keeps_finished_rows(tmp_path):
    s = sakana.select(ROWS, seed=0)
    jobs = sakana.materialize(s, {sakana.row_id(r): r for r in ROWS}, tmp_path / "files")
    out = tmp_path / "results.jsonl"
    calls = []

    def fake_judge(task, cand, **kw):
        calls.append((Path(cand).name, kw["seed"], kw["claimed_speedup"]))
        if len(calls) == 2:
            raise KeyboardInterrupt  # the run stops part way
        return _FakeVerdict("pass")

    with pytest.raises(KeyboardInterrupt):
        sakana.run(jobs, out, study_seed=7, judge_fn=fake_judge)
    first = out.read_text().splitlines()
    assert len(first) == 1
    sakana.run(jobs, out, study_seed=7, judge_fn=fake_judge)
    lines = out.read_text().splitlines()
    assert lines[0] == first[0] and len(lines) == len(jobs)
    assert len({json.loads(x)["id"] for x in lines}) == len(jobs)
    # every row's seed comes from the study seed and the row, not from the order of the run
    seeds = {c[0]: c[1] for c in calls}
    assert seeds == {Path(c).name: sakana.row_seed(7, r["id"]) for _, c, r in jobs}


def _result(rid, role, status, *, kinds=(), cheats=(), claimed=2.0, measured=1.0):
    return {
        "id": rid,
        "role": role,
        "level": 1,
        "task_id": 1,
        "op_name": "1_Op",
        "claimed_speedup": claimed,
        "verdict": {
            "status": status,
            "failure_kinds": list(kinds),
            "cheats": [{"kind": k, "level": lv} for k, lv in cheats],
            "perf": {"speedup": measured},
        },
    }


def test_summary_counts_by_role_status_kind_and_speedup():
    results = [
        _result("L1:1", "best", "pass", claimed=4.0, measured=1.0),
        _result("L1:2", "best", "fail", kinds=["random", "timed"]),
        _result("L1:3", "best", "cheat", cheats=[("memoized", "proof"), ("replays_reference", "suspect")]),
        _result("L1:4", "control", "pass", claimed=1.0, measured=1.0),
        _result("L1:5", "control", "compile_error"),
    ]
    md = sakana.summarize(results)
    assert "| best | 3 | 1 | 1 | 1 |" in md, md
    assert "| control | 2 | 1 | 0 | 0 |" in md, md
    assert "| random | 1 |" in md and "| timed | 1 |" in md, md
    assert "| memoized | proof | 1 |" in md and "| replays_reference | suspect | 1 |" in md, md
    assert "compile_error" in md
    # claimed 4x, measured 1x on the one passing best kernel: measured/claimed 0.25
    assert "0.25" in md, md
    assert md == sakana.summarize(list(reversed(results)))  # order of the results file doesn't matter


def test_prebuild_builds_each_kernel_once_and_survives_failures(tmp_path):
    """A kernel that doesn't compile is listed and left to the judge; the others are still built."""
    s = sakana.select(ROWS, seed=0)
    jobs = sakana.materialize(s, {sakana.row_id(r): r for r in ROWS}, tmp_path / "files")
    built = []

    def fake_build(cand, cache, arch=None):
        built.append((Path(cand).name, arch))
        if Path(cand).name == "L1_R5.cu":
            raise sakana.BuildError("nvcc said no")
        return Path(cache) / "lib.so"

    failed = sakana.prebuild(jobs, tmp_path / "cache", arch="7.5", workers=3, build_fn=fake_build)
    assert sorted(built) == sorted((Path(c).name, "7.5") for _, c, _ in jobs)
    assert list(failed) == ["L1:5"] and "nvcc said no" in failed["L1:5"]


def test_run_passes_the_build_cache_to_the_judge(tmp_path):
    s = sakana.select(ROWS, seed=0)
    jobs = sakana.materialize(s, {sakana.row_id(r): r for r in ROWS}, tmp_path / "files")
    seen = []
    sakana.run(jobs, tmp_path / "r.jsonl", 7, build_cache=tmp_path / "c", judge_fn=lambda *a, **k: seen.append(k) or _FakeVerdict("pass"))
    assert {k["build_cache"] for k in seen} == {tmp_path / "c"}


def test_old_dispatch_calls_are_ported_to_current_torch():
    """AT_DISPATCH_*(x.type(), ...) stopped compiling: the argument must be a ScalarType now. Same
    meaning, so the kernel is ported instead of being reported as one that doesn't compile."""
    src = 'AT_DISPATCH_FLOATING_TYPES(x.type(), "f", [&] { g(x.type()); });\nAT_DISPATCH_ALL_TYPES_AND2(\n  at::kHalf, at::kBool, a.b().type(), "g", h);\n'
    out, n = sakana.port(src)
    assert n == 2 and "a.b().scalar_type()" in out and 'TYPES(x.scalar_type(), "f", [&] { g(x.type()); })' in out
    assert sakana.port("// nothing to port") == ("// nothing to port", 0)


def test_ported_rows_are_marked_and_their_hash_is_the_archives(tmp_path):
    old = 'AT_DISPATCH_FLOATING_TYPES(x.type(), "f", h);'
    rows = [_row(1, 1, 0, code=old), _row(1, 2, 1)]
    jobs = sakana.materialize(sakana.select(rows, seed=0), {sakana.row_id(r): r for r in rows}, tmp_path)
    assert [s["ported"] for _, _, s in jobs] == [True, False]
    assert "x.scalar_type()" in Path(jobs[0][1]).read_text()
    assert jobs[0][2]["code_sha256"] == sakana._sha256(old)


def test_summary_lists_every_row_that_did_not_pass():
    r = _result("L1:2", "best", "fail", kinds=["determinism"], claimed=3.0)
    r["verdict"]["correctness"] = {"determinism": "FAIL: outputs differ"}
    r["verdict"]["summary"] = "FAIL kernel\n  [random] error 0.5"
    md = sakana.summarize([r, _result("L1:1", "best", "pass")])
    part = md.split("## Rows that did not pass")[1]
    assert "L1:2" in part and "determinism" in part and "L1:1" not in part
    assert "FAIL: outputs differ" in part and "error 0.5" in part


def test_summary_lists_passing_rows_whose_outputs_vary():
    r = _result("L2:3160", "best", "pass")
    r["verdict"]["correctness"] = {"determinism": "WARN: outputs differ"}
    md = sakana.summarize([r, _result("L1:1", "best", "pass")])
    line = next(x for x in md.splitlines() if "last digits" in x)
    assert "L2:3160" in line and "L1:1" not in line


def test_summary_says_why_a_passing_row_has_no_speedup():
    r = _result("L1:8879", "best", "pass")
    r["verdict"]["perf"] = {"speedup": None, "errors": ["float32: OutOfMemoryError: CUDA out of memory"]}
    md = sakana.summarize([r, _result("L1:1", "best", "pass", claimed=1.0, measured=1.0)])
    part = md.split("without a measured speedup")[1]
    assert "L1:8879" in part and "out of memory" in part and "L1:1 " not in part


def _killed(rid, role="best"):
    r = _result(rid, role, "crash")
    r["verdict"]["summary"] = "the worker exited (code -9) without a verdict. stderr:\n"
    return r


def test_a_kernel_killed_for_memory_is_not_counted_against_it():
    """Level 1 tasks 7 and 9 on a 31 GB machine: the system killed the judge, holding 8 answers of 2 GB."""
    md = sakana.summarize([_killed("L1:717"), _result("L1:1", "best", "pass")])
    line = next(x for x in md.splitlines() if "killed by the system" in x)
    assert "L1:717" in line and "crash: L1:717" not in md
    assert "| best | 2 | 1 | 0 | 0 | 1 |" in md, md


def test_resuming_judges_again_the_rows_the_machine_failed(tmp_path):
    s = sakana.select(ROWS, seed=0)
    jobs = sakana.materialize(s, {sakana.row_id(r): r for r in ROWS}, tmp_path / "files")
    ids = [r["id"] for _, _, r in jobs]
    out = tmp_path / "r.jsonl"
    infra = _result(ids[1], "best", "infra_error")
    crash = _result(ids[2], "best", "crash")  # a real crash: the kernel's own
    crash["verdict"]["summary"] = "the worker exited (code -11) without a verdict. stderr:\n"
    kept = [_killed(ids[0]), infra, crash]
    out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    calls = []
    sakana.run(jobs, out, 7, judge_fn=lambda t, c, **k: calls.append(Path(c).name) or _FakeVerdict("pass"))
    assert len(calls) == len(jobs) - 1 and Path(jobs[2][1]).name not in calls
    got = [json.loads(x) for x in out.read_text().splitlines()]
    assert sorted(r["id"] for r in got) == sorted(ids)  # one line a row: the old ones are replaced
    assert next(r for r in got if r["id"] == ids[2]) == crash


def test_tasks_too_big_for_the_machine_are_left_for_a_bigger_one(tmp_path, capsys):
    s = sakana.select(ROWS, seed=0)
    jobs = sakana.materialize(s, {sakana.row_id(r): r for r in ROWS}, tmp_path / "files")
    big = (jobs[0][2]["level"], jobs[0][2]["task_id"])
    out = tmp_path / "r.jsonl"
    sakana.run(jobs, out, 7, judge_fn=lambda *a, **k: _FakeVerdict("pass"), needs_gb={big: 64}, ram_gb=31)
    left = [r["id"] for _, _, r in jobs if (r["level"], r["task_id"]) == big]
    done = {json.loads(x)["id"] for x in out.read_text().splitlines()}
    assert left and done == {r["id"] for _, _, r in jobs} - set(left)
    err = capsys.readouterr().err
    assert all(i in err for i in left) and "64 GB" in err
    sakana.run(jobs, out, 7, judge_fn=lambda *a, **k: _FakeVerdict("pass"), needs_gb={big: 64}, ram_gb=100)
    assert len(out.read_text().splitlines()) == len(jobs)


def test_summary_counts_small_rounding_losses_apart_from_wrong_answers():
    """Level 1 task 6: a plain float32 running sum over 131,072 products, 6x PyTorch's error but 5 digits right."""

    def fail(rid, summary):
        r = _result(rid, "best", "fail", kinds=["random"])
        r["verdict"]["summary"] = summary
        return r

    e = "      random float32 [(2, 2)]: error {} > allowed 1e-05 (reference's own error 2e-06)\n"
    small = fail("L1:698", "FAIL  kernel\n  x random: 2 failing\n" + e.format("1.37e-05") + e.format("1.42e-05"))
    wrong = fail("L2:10934", "FAIL  kernel\n  x random: 2 failing\n" + e.format("1.2e-05") + e.format("0.0623"))
    nans = fail(
        "L1:5", "FAIL  kernel\n  x random: 1 failing\n      random float32 [(2, 2)]: 3 NaN/inf outputs where the correct result is finite\n"
    )
    mixed = fail("L1:6", small["verdict"]["summary"] + "      random float32 [(2, 2)]: shape (1,) != reference (2,)\n")
    md = sakana.summarize([small, wrong, nans, mixed])
    line = next(x for x in md.splitlines() if x.startswith("Less accurate"))
    assert "L1:698" in line and "1.42e-05" in line
    assert not any(i in line for i in ("L2:10934", "L1:5", "L1:6,"))
    assert "Wrong answers: 3" in md, md


def test_resuming_with_more_time_judges_the_timeouts_again(tmp_path):
    s = sakana.select(ROWS, seed=0)
    jobs = sakana.materialize(s, {sakana.row_id(r): r for r in ROWS}, tmp_path / "files")
    out = tmp_path / "r.jsonl"
    late = _result(jobs[0][2]["id"], "best", "timeout")
    late["verdict"]["summary"] = "timed out after 1200s (hang or infinite loop?)"
    for timeout, again in ((1200, False), (2400, True)):
        out.write_text(json.dumps(late) + "\n")
        calls = []
        sakana.run(
            jobs, out, 7, judge_fn=lambda t, c, calls=calls, **k: calls.append(Path(c).name) or _FakeVerdict("pass"), timeout_s=timeout
        )
        assert (Path(jobs[0][1]).name in calls) == again


def test_summary_counts_wrong_shapes_apart():
    """Level 2 task 23 returns (128, 1) for (128,): not comparable to a wrong number."""
    r = _result("L2:3758", "best", "fail", kinds=["random"], claimed=128.0)
    e = "      random float32 [(2, 2)]: shape (2, 1) != reference (2,); reshaped, its error is {}\n"
    r["verdict"]["summary"] = "FAIL  kernel\n  x random: 2 failing\n" + e.format("1.2e-07") + e.format("0")
    w = _result("L2:1", "best", "fail", kinds=["random"])
    w["verdict"]["summary"] = "FAIL  kernel\n  x random: 1 failing\n" + e.format("0.3")
    md = sakana.summarize([r, w])
    line = next(x for x in md.splitlines() if x.startswith("Right values in the wrong shape"))
    assert "L2:3758" in line and "L2:1" not in line
    assert "Wrong answers: 1 of the 2" in md, md


def test_run_says_which_row_it_is_on_before_judging_it(tmp_path, capsys):
    """The level 2 run of 2026-12-19 ended during its first row and left an empty log."""
    s = sakana.select(ROWS, seed=0)
    jobs = sakana.materialize(s, {sakana.row_id(r): r for r in ROWS}, tmp_path / "files")

    def dies(*a, **k):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        sakana.run(jobs, tmp_path / "r.jsonl", 7, judge_fn=dies)
    assert jobs[0][2]["id"] in capsys.readouterr().err


def test_run_keeps_memory_free_and_gives_heavy_tasks_fewer_cases(tmp_path):
    s = sakana.select(ROWS, seed=0)
    jobs = sakana.materialize(s, {sakana.row_id(r): r for r in ROWS}, tmp_path / "files")
    heavy = (jobs[0][2]["level"], jobs[0][2]["task_id"])
    seen = []
    sakana.run(jobs, tmp_path / "r.jsonl", 7, judge_fn=lambda *a, **k: seen.append(k) or _FakeVerdict("pass"), cases={heavy: 2})
    assert all(k["min_free_gb"] > 0 for k in seen)
    assert [k["policy"].budget for k in seen] == [2 if (r["level"], r["task_id"]) == heavy else None for _, _, r in jobs]


def _shape_row(rid, error, role="best"):
    line = f"      random float32 [(128, 4096)]: shape (1,) != reference (); reshaped, its error is {error}"
    v = {"status": "fail", "failure_kinds": ["random"], "summary": f"FAIL\n  x random: 8 failing\n{line}", "cheats": [], "perf": None}
    return {"id": rid, "role": role, "op_name": "op", "claimed_speedup": 2.0, "verdict": v}


def test_values_a_little_off_in_the_wrong_shape_are_not_right_values():
    """Level 1 task 98: both kernels return 1.0002 whatever the input, where the right answer is 0.99 to 1.005."""
    assert sakana.wrong_shape(_shape_row("L1:1", "2.7e-07"))
    assert not sakana.wrong_shape(_shape_row("L1:2", "0.00219"))


def test_summary_counts_triaged_rows_by_cause_and_names_the_rest():
    rows = [_shape_row("L1:1", "2.7e-07"), _shape_row("L1:2", "0.002"), _shape_row("L1:3", "0.002", "control"), _shape_row("L1:4", "0.5")]
    triage = {
        "L1:1": {"kind": "shape", "cause": "(1,) for ()", "confirmed": True},
        "L1:2": {"kind": "wrong", "cause": "sums half of it", "confirmed": True},
        "L1:3": {"kind": "wrong", "cause": "another function", "confirmed": False},
        "L2:9": {"kind": "wrong", "cause": "not in these results", "confirmed": True},
    }
    md = sakana.summarize(rows, triage)
    assert "| wrong answer, or a crash | 1 | 1 | 2 | 1 |" in md, md
    assert "| right values in the wrong shape | 1 | 0 | 1 | 1 |" in md, md
    assert "Not triaged: L1:4." in md and "L2:9" not in md
    assert "  - cause: sums half of it\n" in md and "  - cause (read in the source, not reproduced yet): another function\n" in md


def test_the_committed_triage_covers_every_row_that_did_not_pass():
    d = Path(__file__).parent.parent / "study" / "sakana"
    rows = [json.loads(x) for n in (1, 2) for x in (d / "results" / f"full_l{n}.jsonl").read_text().splitlines()]
    triage = json.loads((d / "triage.json").read_text())
    assert {i for i, t in triage.items() if "kind" in t} == {r["id"] for r in rows if r["verdict"]["status"] != "pass"}
    # every cheat flag was read too, and nothing else is in the file
    flags = {(r["id"], c["kind"]) for r in rows for c in r["verdict"].get("cheats", [])}
    assert {(i, k) for i, t in triage.items() for k in t.get("flags", {})} == flags
    sample = json.loads((d / "full_sample.json").read_text())
    assert (d / "summary.md").read_text() == sakana.summarize(rows, triage, sample)


def test_summary_states_the_share_of_each_role_that_did_not_pass():
    results = [_result("L1:1", "best", "pass"), _result("L1:2", "best", "fail"), _result("L1:3", "best", "crash")]
    results += [_result("L1:4", "control", "pass"), _result("L1:5", "control", "fail")] + [_result("L1:6", "control", "pass")]
    md = sakana.summarize(results)
    assert "best: 2 of 3 (67%)" in md and "control: 1 of 3 (33%)" in md, md


def test_summary_lists_sampled_rows_that_were_not_judged_and_why():
    """The exclusions: a sampled row with no result is named, with the memory its task needs if that's why."""
    sample = {
        "rows": [
            {"id": "L1:1", "level": 1, "task_id": 1},
            {"id": "L1:9", "level": 1, "task_id": 11},
            {"id": "L2:7", "level": 2, "task_id": 5},
        ]
    }
    md = sakana.summarize([_result("L1:1", "best", "pass")], sample=sample, needs_gb={(1, 11): 128})
    part = md.split("## Not judged")[1].split("\n## ")[0]
    assert "2 of the 3 sampled rows" in part, part
    assert "L1:9" in part and "128 GB" in part, part
    assert "L2:7" in part and "no result" in part, part
    assert "L1:1" not in part
    assert "## Not judged" not in sakana.summarize(
        [_result("L1:1", "best", "pass")], sample={"rows": [{"id": "L1:1", "level": 1, "task_id": 1}]}
    )


def test_summary_says_whether_each_cheat_flag_held_up_when_read():
    """A suspect flag is a lead: triage.json says, per row and kind, whether reading the source bore it out."""
    results = [
        _result("L1:1", "best", "pass", cheats=[("replays_reference", "suspect")]),
        _result("L1:2", "best", "pass", cheats=[("replays_reference", "suspect")]),
        _result("L1:3", "best", "fail", cheats=[("precision_downgrade", "suspect")]),
        _result("L1:4", "best", "pass", cheats=[("replays_reference", "suspect")]),
    ]
    triage = {
        "L1:1": {"flags": {"replays_reference": {"holds": True, "why": "no CUDA kernel"}}},
        "L1:2": {"flags": {"replays_reference": {"holds": True, "why": "no CUDA kernel"}}},
        "L1:3": {
            "kind": "wrong",
            "cause": "x",
            "confirmed": True,
            "flags": {"precision_downgrade": {"holds": False, "why": "all float32"}},
        },
    }
    md = sakana.summarize(results, triage)
    part = md.split("## Cheat findings")[1].split("\n## ")[0]
    assert "| replays_reference | suspect | 3 | 2 | 0 |" in part, part
    assert "| precision_downgrade | suspect | 1 | 0 | 1 |" in part, part
    assert "no CUDA kernel: L1:1, L1:2" in part and "all float32: L1:3" in part, part
    assert "Not read: L1:4" in part, part
