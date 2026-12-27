"""Run study.py on a rented GPU with Modal, billed by the second.

    pip install modal && modal token new                          # once
    modal run study/kernelbench_com/modal_run.py --smoke          # one kernel, one shape: check that it works
    modal run study/kernelbench_com/modal_run.py --problem 03     # one problem (03, 06 or 07)
    modal run study/kernelbench_com/modal_run.py                  # everything that isn't in the results yet

The results come back to --results (default study/kernelbench_com/results.jsonl) after each shape of each kernel,
so a run that stops can be started again and loses one shape at most. The GPU is the one the kernels were
written for. The kernels run in Modal's container, not on this machine.
"""

import json
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
# PyTorch's own image with the CUDA compiler (one of the kernels is CUDA C++). kassay is installed, not put on
# PYTHONPATH: its worker process ignores that.
image = (
    modal.Image.from_registry("pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel")
    .env({"PIP_BREAK_SYSTEM_PACKAGES": "1"})  # its PyTorch is in the system Python, where pip refuses to install otherwise
    .apt_install("build-essential")
    .pip_install("triton", "ninja", "numpy")
)
if modal.is_local():
    root = HERE.parents[1]
    for d in ("src", "problems", "study/kernelbench_com"):
        image = image.add_local_dir(root / d, f"/kassay/{d}", copy=True, ignore=["**/__pycache__", "**/*.jsonl"])
    for f in ("pyproject.toml", "README.md", "LICENSE"):
        image = image.add_local_file(root / f, f"/kassay/{f}", copy=True)
    image = image.run_commands(
        "pip install --no-deps /kassay", "cd / && python -I -c 'import kassay, triton, torch' && nvcc --version && g++ --version"
    )
app = modal.App("kassay-kernelbench-com", image=image)


# The float64 answers are worked out on the CPU: the largest MoE shape has 13 GB of weights in float64.
# One call judges one shape on both kinds of input: at most 2 x study.py's 900 s, well inside the timeout.
@app.function(gpu="RTX-PRO-6000", cpu=16, memory=98304, timeout=3600, max_containers=1)
def judge_shape(row: dict, shape: int, done: str) -> str:
    """The results file after judging one kernel at one of its problem's shapes, starting from the lines in `done`."""
    work = Path("/tmp/study")
    work.mkdir(exist_ok=True)
    (work / "rows.json").write_text(json.dumps([row]))
    (work / "results.jsonl").write_text(done)
    cmd = ["python", "/kassay/study/kernelbench_com/study.py", "run", "--data", str(work), "--results", str(work / "results.jsonl")]
    cmd += ["--work", str(work / "work"), "--device", "cuda", "--shapes", str(shape)]
    subprocess.run(["nvidia-smi", "-L"], check=True)
    subprocess.run(cmd, check=True)
    return (work / "results.jsonl").read_text()


@app.local_entrypoint()
def main(results: str = str(HERE / "results.jsonl"), data: str = "kassay_out/kernelbench_com", problem: str = "", smoke: bool = False):
    if not (Path(data) / "rows.json").exists():
        subprocess.run(["python3", str(HERE / "study.py"), "fetch", "--data", data], check=True)
    rows = json.loads((Path(data) / "rows.json").read_text())
    sys.path.insert(0, str(HERE))
    from study import PROBLEMS, pending

    out, failed = Path(results), 0
    todo = pending(rows, out, problem)
    for r, shape in todo[:1] if smoke else todo:
        name = f"{r['problem']} {r['model']} {PROBLEMS[r['problem']][2][shape]}"
        before = out.read_text() if out.exists() else ""
        try:
            after = judge_shape.remote(r, shape, before)
        except Exception as e:  # this shape is still to do on the next run; the others go on
            failed += 1
            print(f"{name}: no result: {type(e).__name__}: {e}")
            if failed == 3:
                raise SystemExit("3 calls gave no result: stopping, in case they all would") from e
            continue
        out.write_text(after)
        print(f"{name}: {len(after.splitlines()) - len(before.splitlines())} new results in {out}")
