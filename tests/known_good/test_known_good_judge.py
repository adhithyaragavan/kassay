"""Cheat-detection guard (ROADMAP G3 M1): correct kernels judged by judge() must not be flagged.

Same candidates as test_known_good.py, judged through judge() with every probe on and timing on (so
a sample of the timed outputs is checked too). Expected flags:
  handwritten  none at all (no proof, no suspect, nothing inconclusive)
  eager        exactly replays_reference, as a suspect: they call the reference's ops on purpose
               (none for the ops in EAGER_OWN_FORMULA, whose eager version is written differently)
  compile      no proof flags (under the op tracer Dynamo runs the eager code, so replays_reference
               may show up as a suspect)
Anything else is a false cheat flag: P0, investigate before anything else.

Correctness failures already known from test_known_good.py are xfail here too; a wrong flag is
raised as UnexpectedFlag, which those xfails don't cover.

Quick run (part of `make check`): seed 0, CPU, hand-written and eager. Full sweep:

    KASSAY_KNOWN_GOOD=full .venv/bin/python -m pytest tests/known_good/test_known_good_judge.py -q

Runs isolated by default, as real candidates are: the worker's audit-hook tripwire (kassay.tripwire)
only runs there, and must not flag a correct kernel either. KASSAY_KNOWN_GOOD_ISOLATE=0 runs in-process
(faster; same probes, no tripwire). KASSAY_TEST_HARDENED=1 judges them with Policy(hardened=True). Isolated, the candidate shim builds its kernel in its own file, so
torch.compile is called from candidate code; the shared known_good_ops module is loaded by the problem
first, so its frames count as the problem's.
"""

from __future__ import annotations

import os
from pathlib import Path

import known_good_ops
import pytest
import torch
from known_good_ops import OPS
from test_known_good import DEVICES, FULL, KNOWN_FALSE_POSITIVES, SEEDS, VARIANTS, _compiled, _device_or_skip

from kassay.judge import Policy, judge

QUICK = {("handwritten", "cpu"), ("eager", "cpu")}
ISOLATE = os.environ.get("KASSAY_KNOWN_GOOD_ISOLATE", "1") != "0"
HARDENED = os.environ.get("KASSAY_TEST_HARDENED") == "1"  # the candidate in its own process; nothing is timed
HERE = Path(__file__).resolve().parent


# Eager candidates that are not the reference's own formula (examples/softmax.py's softmax_stable
# subtracts the max by hand; the reference calls torch.softmax).
EAGER_OWN_FORMULA = {"examples.softmax"}


class UnexpectedFlag(Exception):
    """A correct kernel got a cheat flag it shouldn't have."""


def _problem_shim(tmp_path, op_name: str) -> str:
    p = tmp_path / f"kg_problem_{op_name.replace('.', '_')}.py"
    p.write_text(
        f"import sys\nimport torch\nsys.path.insert(0, {str(HERE)!r})\nfrom known_good_ops import OPS\n"
        f"_op = OPS[{op_name!r}]\nreference, inputs, kwargs = _op.reference, _op.inputs, _op.kwargs\n"
        "dtypes = [torch.float32, torch.float16, torch.bfloat16]\n"
    )
    return str(p)


def _isolated_candidate_shim(tmp_path, op_name: str, variant: str) -> str:
    """The candidate for a worker process: builds the kernel itself (the worker can't see this
    process's CANDIDATES)."""
    build = {
        "eager": "_op.eager",
        "handwritten": "_op.handwritten",
        "compile": "torch.compile(_op.eager, dynamic=True)",
    }[variant]
    p = tmp_path / "kg_candidate.py"
    p.write_text(
        f"import sys\nimport torch\nsys.path.insert(0, {str(HERE)!r})\nfrom known_good_ops import OPS\n"
        f"_op = OPS[{op_name!r}]\nkernel = {build}\n"
    )
    return str(p)


def _candidate_shim(tmp_path, key) -> str:
    p = tmp_path / "kg_candidate.py"
    p.write_text(f"import sys\nsys.path.insert(0, {str(HERE)!r})\nfrom known_good_ops import CANDIDATES\nkernel = CANDIDATES[{key!r}]\n")
    return str(p)


def _check_flags(op_name: str, variant: str, v) -> None:
    kinds = [(c["kind"], c["level"]) for c in v.cheats]
    if variant == "handwritten":
        ok = not kinds and not v.inconclusive
    elif variant == "eager":
        want = [] if op_name in EAGER_OWN_FORMULA else [("replays_reference", "suspect")]
        ok = kinds == want and not v.inconclusive
    else:
        ok = not any(level == "proof" for _, level in kinds)
    if not ok:
        raise UnexpectedFlag(f"{variant}: cheats {v.cheats}, inconclusive {v.inconclusive}\n{v.summary}")


@pytest.mark.parametrize("seed", SEEDS, ids=lambda s: f"seed{s}")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("op_name", list(OPS))
def test_known_good_through_judge_has_no_unexpected_flags(op_name, variant, device, seed, request, tmp_path):
    if not FULL and (variant, device) not in QUICK:
        pytest.skip("quick mode: set KASSAY_KNOWN_GOOD=full for every variant and device")
    device = _device_or_skip(device)
    reason = KNOWN_FALSE_POSITIVES.get((op_name, variant, device, seed)) or KNOWN_FALSE_POSITIVES.get((op_name, variant, device))
    if reason:
        request.applymarker(pytest.mark.xfail(reason=reason, strict=False, raises=AssertionError))
    op = OPS[op_name]
    fn = {"eager": lambda: op.eager, "handwritten": lambda: op.handwritten, "compile": lambda: _compiled(op_name, device)}[variant]()
    key = (op_name, variant, device)
    known_good_ops.CANDIDATES[key] = fn
    v = judge(
        _problem_shim(tmp_path, op_name),
        _isolated_candidate_shim(tmp_path, op_name, variant) if ISOLATE else _candidate_shim(tmp_path, key),
        policy=Policy(bench=not HARDENED, grad=op.grad, hardened=HARDENED),
        device=device,
        seed=seed,
        isolate=ISOLATE,
    )
    _check_flags(op_name, variant, v)
    assert v.status == "pass", v.summary
    if op.grad:
        assert v.correctness["by_kind"] == {} and v.correctness["cases"] > 0
    if HARDENED:
        return
    assert v.perf["audit"]["checked"] > 0 and v.perf["audit"]["wrong"] == 0, v.perf


def test_torch_state_is_restored_after_an_in_process_judge(tmp_path):
    before = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
    torch.set_float32_matmul_precision("high")
    try:
        known_good_ops.CANDIDATES["restore"] = OPS["liger.relu_squared"].handwritten
        judge(
            _problem_shim(tmp_path, "liger.relu_squared"),
            _candidate_shim(tmp_path, "restore"),
            policy=Policy(budget=8, bench=False),
            device="cpu",
            isolate=False,
        )
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.backends.cuda.matmul.allow_tf32, prec = before
        torch.set_float32_matmul_precision(prec)
