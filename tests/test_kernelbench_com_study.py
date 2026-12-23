"""study/kernelbench_com/study.py: the deck's kernels are turned into judgements correctly (no download)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("kernelbench_com_study", ROOT / "study/kernelbench_com/study.py")
study = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = study
spec.loader.exec_module(study)

NAME = "03_paged_attention"
REFERENCE = (ROOT / "problems/paged_attention.py").read_text()
SMALL = (8, 8, 2, 32, 100, 16)


def _row(model="m", solution=REFERENCE, **kw):
    return {"model": model, "problem": NAME, "correct": True, "solution": solution, "run_id": f"run-{model}", **kw}


def test_jobs_are_the_correct_kernels_at_every_shape_with_both_inputs():
    rows = [_row("a"), _row("b", correct=False), _row("c", problem="05_topk_bitonic")]
    got = [j for j, _ in study.jobs(rows)]
    assert {j["model"] for j in got} == {"a"}
    assert len(got) == 5 * 2 == len({study._key(j) for j in got})
    assert len(study.jobs(rows, shapes=[0])) == 2


@pytest.mark.parametrize("inputs", study.INPUTS)
def test_problem_source_has_the_shape_and_the_inputs(inputs):
    import torch

    ns: dict = {}
    exec(study.problem_source(NAME, SMALL, inputs), ns)
    assert tuple(ns["get_init_inputs"]()) == SMALL
    for seed in range(8):
        torch.manual_seed(seed)
        lengths = ns["get_inputs"]()[3]
        assert (lengths == 100).all() if inputs == "plain" else (lengths < 100).any()


def test_run_tells_a_kernel_that_assumes_full_sequences_from_a_correct_one(tmp_path, monkeypatch):
    path, line, _ = study.PROBLEMS[NAME]
    monkeypatch.setitem(study.PROBLEMS, NAME, (path, line, [SMALL]))
    assert REFERENCE.count(">= seq_lens[:, None]") == 1
    full_only = REFERENCE.replace(">= seq_lens[:, None]", ">= seq_lens.max()")
    todo = study.jobs([_row("right"), _row("full-only", full_only)])
    results = tmp_path / "r.jsonl"
    study.run(todo, results, tmp_path / "work", "cpu", 120, 0)
    got = {(r["model"], r["inputs"]): r["verdict"]["status"] for r in study.read(results)}
    assert got == {("right", "plain"): "pass", ("right", "uneven"): "pass", ("full-only", "plain"): "pass", ("full-only", "uneven"): "fail"}
    before = results.read_text()
    study.run(todo, results, tmp_path / "work", "cpu", 120, 0)  # nothing left to do
    assert results.read_text() == before
    table = study.summary([json.loads(x) for x in before.splitlines()])
    assert "| 03_paged_attention | full-only | 1/1 | 0/1 |" in table and "- full-only, uneven" in table
