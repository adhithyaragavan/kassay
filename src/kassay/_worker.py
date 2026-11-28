"""Run one candidate against one problem in a separate process and print a JSON report.

Used by `kassay gen` so a crashing or hanging generated kernel cannot take down the driver.
This is process isolation, not a security sandbox: only run generated code you are willing to run.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback

from .check import check
from .cli import load_module


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("problem")
    p.add_argument("candidate")
    p.add_argument("--device", default=None)
    p.add_argument("--budget", type=int, default=64)
    a = p.parse_args()

    try:
        prob = load_module(a.problem)
        cand = load_module(a.candidate)
        kernel = getattr(cand, "kernel")
    except Exception:
        print(json.dumps({"passed": False, "load_error": traceback.format_exc(limit=3)}))
        return 1

    report = check(
        kernel,
        prob.reference,
        prob.inputs,
        kwargs=getattr(prob, "kwargs", {}),
        dtypes=getattr(prob, "dtypes", None) or (__import__("torch").float32,),
        dims=getattr(prob, "dims", None),
        device=a.device,
        budget=a.budget,
        bench=True,
        name="kernel",
    )
    out = report.to_dict()
    out["summary"] = report.summary()
    print(json.dumps(out))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
