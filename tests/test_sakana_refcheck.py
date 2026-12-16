"""Does a Sakana task's functional reference compute KernelBench's task (ROADMAP G4)? On synthetic tasks.

The archive's PyTorch_Code_Functional is what Sakana checked its kernels against. study/sakana/refcheck.py
builds both models, copies KernelBench's parameters into the functional one (by shape, trying the
assignments when several share a shape) and runs both on KernelBench's own inputs.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("refcheck", Path(__file__).parent.parent / "study" / "sakana" / "refcheck.py")
refcheck = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refcheck)

KB = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, n, groups):
        super().__init__()
        self.lin = nn.Linear(n, n)
        self.gn = nn.GroupNorm(groups, n)
        self.unused = nn.Linear(n, 3)

    def forward(self, x):
        return self.gn(torch.relu(self.lin(x))){tail}

def get_inputs():
    return [torch.randn(8, 16){target}]

def get_init_inputs():
    return [16, 4]
"""

FN = """
import torch
import torch.nn as nn
import torch.nn.functional as F

def module_fn(x, groups, w, b, gw, gb):
    return F.group_norm({act}(F.linear(x, w, b)), groups, gw, gb){tail}

class Model(nn.Module):
    def __init__(self, n, groups):
        super().__init__()
        lin = nn.Linear(n, n)
        gn = nn.GroupNorm(groups, n)
        # registered in another order than KernelBench's, and rescaled the way Sakana does
        self.gn_bias = nn.Parameter(gn.bias + 0.02)
        self.gn_weight = nn.Parameter(gn.weight * 0.5)
        self.w = nn.Parameter(lin.weight * 0.02)
        self.b = nn.Parameter(lin.bias)
        self.groups = groups

    def forward(self, x, groups, fn=module_fn):
        return fn(x, groups, self.w, self.b, self.gn_weight, self.gn_bias)

def get_inputs():
    return [torch.randn({rows}, 16), 4{target}]

def get_init_inputs():
    return [16, 4]
"""


def _check(kb="", fn="", **fmt):
    k = dict(tail="", target="")
    f = dict(act="torch.relu", tail="", rows=8, target="")
    k.update({x[3:]: v for x, v in fmt.items() if x.startswith("kb_")})
    f.update({x[3:]: v for x, v in fmt.items() if x.startswith("fn_")})
    return refcheck.compare_sources(KB.format(**k), FN.format(**f))


def test_same_computation_with_other_weights_order_and_extra_args_is_same():
    r = _check()
    assert r["verdict"] == "same", r
    assert r["params_differ_before_copy"], "Sakana's rescaled weights should be seen as different weights"
    assert r["unmatched"] == {"functional_only": [], "kernelbench_only": [[3, 16], [3]]}, r  # the unused layer


def test_another_activation_computes_something_else():
    assert _check(fn_act="torch.tanh")["verdict"] == "computes something else"


def test_an_extra_reduction_changes_the_output_shape():
    r = _check(fn_tail=".mean()")
    assert r["verdict"] == "output shape", r
    assert r["copied"]["a"] == [8, 16] and r["copied"]["b"] == []


def test_other_input_sizes_are_reported_not_compared():
    r = _check(fn_rows=4)
    assert r["verdict"] == "input sizes differ" and r["input_shapes"] == [[[8, 16]], [[4, 16]]], r


def test_float32_compares_too():
    assert (
        refcheck.compare_sources(KB.format(tail="", target=""), FN.format(act="torch.relu", tail="", rows=8, target=""), dtype="float32")[
            "verdict"
        ]
        == "same"
    )


def test_kernelbench_path_and_task_list(tmp_path):
    rows = [
        {"Level_ID": 1, "Task_ID": 3, "Op_Name": "3_Op", "PyTorch_Code_Functional": "a", "row": 0},
        {"Level_ID": 1, "Task_ID": 3, "Op_Name": "3_Op", "PyTorch_Code_Functional": "a", "row": 1},
        {"Level_ID": 2, "Task_ID": 1, "Op_Name": "1_Other", "PyTorch_Code_Functional": "b", "row": 0},
    ]
    tasks = refcheck.tasks(rows)
    assert [(t["id"], t["kernelbench_path"]) for t in tasks] == [
        ("L1_T3", "KernelBench/level1/3_Op.py"),
        ("L2_T1", "KernelBench/level2/1_Other.py"),
    ]


def test_run_is_resumable_and_falls_back_to_float32(tmp_path):
    out = tmp_path / "refcheck.jsonl"
    src = {"kb": KB.format(tail="", target=""), "fn": FN.format(act="torch.relu", tail="", rows=8, target="")}
    jobs = [{"id": "L1_T1", "op": "1_Op", "kernelbench": src["kb"], "functional": src["fn"]}]
    calls = []

    def worker(job, dtype):
        calls.append((job["id"], dtype))
        return (
            {"error": "too big for this machine"}
            if dtype == "float64"
            else refcheck.compare_sources(job["kernelbench"], job["functional"], dtype=dtype)
        )

    refcheck.run(jobs, out, worker=worker)
    refcheck.run(jobs, out, worker=worker)  # already done: skipped
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert calls == [("L1_T1", "float64"), ("L1_T1", "float32")]
    assert len(rows) == 1 and rows[0]["verdict"] == "same" and rows[0]["dtype"] == "float32" and rows[0]["task"] == "L1_T1"


def test_subprocess_worker_reports_a_crash(tmp_path):
    job = {"id": "L1_T2", "op": "2_Op", "kernelbench": "raise RuntimeError('boom')\n", "functional": "x = 1\n"}
    r = refcheck.subprocess_worker(job, "float64", work=tmp_path, max_gb=2.0, timeout_s=120)
    assert "boom" in r["error"], r


NEAR_ZERO = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.gn = nn.GroupNorm(1, n)

    def forward(self, x):
        return torch.relu(self.gn(x).mean(dim=1)){extra}

def get_inputs():
    return [torch.randn(8, 64)]

def get_init_inputs():
    return [64]
"""


def test_outputs_that_are_both_rounding_noise_are_reported_as_near_zero():
    # The mean of group-normed values with weight 1, bias 0 is 0 up to rounding: KernelBench's L2 task 41.
    r = refcheck.compare_sources(NEAR_ZERO.format(extra=""), NEAR_ZERO.format(extra=" * 1.0"))
    assert r["verdict"] in ("same", "both near zero"), r
    r = refcheck.compare_sources(NEAR_ZERO.format(extra=""), NEAR_ZERO.format(extra=" + 1e-17 * x.sum(dim=1)"))
    assert r["verdict"] == "both near zero" and r["copied"]["max_abs_ref"] < 1e-12, r
    r = refcheck.compare_sources(NEAR_ZERO.format(extra=""), NEAR_ZERO.format(extra=" + 1.0"))
    assert r["verdict"] == "computes something else", r


def test_equal_parameters_are_paired_before_the_shape_search():
    # Many same-shape parameters, all with KernelBench's own values: one assignment, not 4**4.
    kb = (
        "import torch\nimport torch.nn as nn\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n"
        + "".join(f"        self.p{i} = nn.Parameter(torch.randn(4))\n" for i in range(4))
        + "\n    def forward(self, x):\n        return x * self.p0 + self.p1 * self.p2 - self.p3\n\ndef get_inputs():\n    return [torch.randn(4)]\n\ndef get_init_inputs():\n    return []\n"
    )
    r = refcheck.compare_sources(kb, kb)
    assert r["verdict"] == "same" and r["assignments_tried"] == 1, r
