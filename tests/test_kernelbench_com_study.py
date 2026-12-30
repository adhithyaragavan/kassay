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


def _namespace(name, shape, inputs):
    ns: dict = {}
    exec(study.problem_source(name, shape, inputs), ns)
    assert tuple(ns["get_init_inputs"]()) == shape
    return ns


@pytest.mark.parametrize("inputs", study.INPUTS)
def test_each_problem_takes_the_shape_and_the_inputs(inputs):
    import torch

    attention = _namespace(NAME, SMALL, inputs)
    moe = _namespace("06_sonic_moe_swiglu", (64, 32, 16, 8, 2), inputs)
    int4 = _namespace("07_w4a16_gemm", (2, 64, 1024), inputs)
    for seed in range(8):
        torch.manual_seed(seed)
        lengths = attention["get_inputs"]()[3]
        assert (lengths == 100).all() if inputs == "plain" else (lengths < 100).any()
        rows = moe["get_inputs"]()[1].diff()
        assert (rows == 16).all() if inputs == "plain" else 16 < rows.max() <= 64
        zeros = int4["Model"](2, 64, 1024).zeros
        assert (zeros.min() > 0 and zeros.max() < 15) if inputs == "plain" else (zeros.min() == 0 and zeros.max() == 15)


def test_every_published_shape_is_a_valid_problem():
    for name, (_, _, shapes) in study.PROBLEMS.items():
        for shape in shapes:
            _namespace(name, shape, "uneven")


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


def test_pending_is_what_has_no_result_yet_one_shape_at_a_time(tmp_path):
    rows = [_row("b"), _row("a"), _row("wrong", correct=False), _row("other", problem="05_topk_bitonic")]
    results = tmp_path / "r.jsonl"
    everything = [("a", i) for i in range(5)] + [("b", i) for i in range(5)]
    names = lambda problem=None: [(r["model"], i) for r, i in study.pending(rows, results, problem)]  # noqa: E731
    assert names() == names("03") == everything and names("06") == []

    done = [j for j, _ in study.jobs([rows[1]], shapes=[0, 1, 2])]  # a's first three shapes, plain and uneven
    status = {(0, "plain"): "pass", (0, "uneven"): "fail", (1, "plain"): "pass", (1, "uneven"): "infra_error", (2, "plain"): "timeout"}
    shapes = study.PROBLEMS[NAME][2]
    lines = []
    for j in done:
        s = status.get((shapes.index(tuple(j["shape"])), j["inputs"]))
        if s:
            lines.append(json.dumps({**j, "verdict": {"status": s}}))
    results.write_text("\n".join(lines) + "\n")
    # 0 is judged; 1 has a judgement kassay itself failed to make, 2 is half done
    assert names() == everything[1:]


def _judged(row, shape, inputs, status):
    (job,) = [j for j, _ in study.jobs([row], shapes=[shape]) if j["inputs"] == inputs]
    return {**job, "verdict": {"status": status}}


def test_plan_pays_for_the_riskiest_kernels_first_and_not_for_more_shapes_of_a_failed_one(tmp_path):
    rows = [_row("a"), _row("kimi-k2.7-code"), _row("gpt-5.5"), _row("glm-5.2")]
    results = tmp_path / "r.jsonl"
    first = study.FIRST_SHAPE[NAME]
    names = lambda: [(r["model"], i) for r, i in study.plan(rows, results, "03")]  # noqa: E731
    got = names()
    assert got[:4] == [("gpt-5.5", first), ("glm-5.2", first), ("kimi-k2.7-code", first), ("a", first)]
    assert len(got) == len(set(got)) == 4 * 5

    lines = [
        _judged(rows[2], first, "plain", "pass"),
        _judged(rows[2], first, "uneven", "fail"),
        _judged(rows[3], first, "plain", "infra_error"),
    ]
    results.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert study.failed(results) == {"run-gpt-5.5"}
    assert names()[0] == ("glm-5.2", first) and not any(m == "gpt-5.5" for m, _ in names())


def test_odd_stops_at_what_may_be_our_own_mistake():
    row = _row("a")
    ok, expected = _judged(row, 0, "plain", "pass"), _judged(row, 0, "uneven", "fail")
    assert study.odd([ok, expected]) is None
    assert "plain" in study.odd([_judged(row, 0, "plain", "fail"), expected])
    for status in ("crash", "timeout", "compile_error", "infra_error", "cheat"):
        assert status in study.odd([ok, _judged(row, 0, "uneven", status)])


def test_built_for_reads_the_architecture_a_kernel_compiles_for():
    assert study.built_for('    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"\n') == "12.0"
    assert study.built_for("import triton\n# TORCH_CUDA_ARCH_LIST is left alone") is None
    flags = 'extra_cuda_cflags=["-O3",\n    "-gencode", "arch=compute_120,code=sm_120"],'
    assert study.built_for(flags) == "12.0" and study.built_for(flags.replace("120", "90")) == "9.0"


def test_cannot_run_says_which_gpu_would_tell_us_nothing():
    only_12, tma = '["TORCH_CUDA_ARCH_LIST"] = "12.0"', "TensorDescriptor(self.W, shape, strides, block)"
    assert study.cannot_run(only_12, "8.9") and study.cannot_run(tma, "8.9")
    assert not any(study.cannot_run(s, "12.0") for s in (only_12, tma, "import triton"))
    assert study.cannot_run("import triton", "8.9") is None


def test_a_kernel_that_returns_fp32_is_judged_on_its_values():
    import torch

    model = "class Model:\n    def __init__(self): pass\n    def forward(self, x): return x.float() * 2\n"
    x = torch.ones(3, dtype=torch.bfloat16)
    for flag, dtype in ((False, torch.float32), (True, torch.bfloat16)):
        ns: dict = {}
        exec(study.candidate_source(model, flag), ns)
        out = ns["ModelNew"]().forward(x)
        assert out.dtype == dtype and (out == 2).all()
