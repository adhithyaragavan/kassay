"""Run study.py on a rented GPU with Modal, billed by the second.

    pip install modal && modal token new                          # once
    modal run study/kernelbench_com/modal_run.py --smoke          # one kernel, one shape: check that it works
    modal run study/kernelbench_com/modal_run.py --problem 03     # one problem (03, 06 or 07)
    modal run study/kernelbench_com/modal_run.py                  # everything that isn't in the results yet
    KASSAY_GPU=RTX-PRO-6000 modal run ... --only MODEL            # the GPU the kernels were written for, at 3x the price

--max-usd (default 5) caps what one run can spend: it stops before a call that could go over.

The results come back to --results (default study/kernelbench_com/results.jsonl) after each shape of each kernel,
so a run that stops can be started again and loses one shape at most. The default GPU is an L4, the cheapest
with native bf16. The kernels were written for an RTX PRO 6000, so one that fails on an L4 is judged there too
(with another --results) before anything is said about it. They run in Modal's container, not on this machine.
"""

import json
import os
import subprocess
import sys
import time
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

# name: (CPU cores, GiB of memory, $ an hour for the GPU). Prices from `modal billing rates`, 2026-12-30.
GPUS = {"L4": (8, 48, 0.74), "RTX-PRO-6000": (8, 96, 3.39)}
GPU = os.environ.get("KASSAY_GPU", "L4")
CORES, MEMORY_GIB, GPU_USD = GPUS[GPU]
USD_PER_HOUR = GPU_USD + 0.0473 * CORES + 0.008 * MEMORY_GIB
TIMEOUT_S = 2100  # study.py's 900 s on each kind of input, and what goes around them


# The float64 answers are worked out on the CPU: the largest MoE shape has 13 GB of weights in float64.
# One call judges one shape on both kinds of input: at most 2 x study.py's 900 s, well inside the timeout.
@app.function(gpu=GPU, cpu=(CORES, CORES), memory=(MEMORY_GIB << 10, MEMORY_GIB << 10), timeout=TIMEOUT_S, max_containers=1)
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
def main(
    results: str = str(HERE / "results.jsonl"),
    data: str = "kassay_out/kernelbench_com",
    problem: str = "",
    only: str = "",
    smoke: bool = False,
    max_usd: float = 5.0,
):
    if not (Path(data) / "rows.json").exists():
        subprocess.run(["python3", str(HERE / "study.py"), "fetch", "--data", data], check=True)
    rows = json.loads((Path(data) / "rows.json").read_text())
    sys.path.insert(0, str(HERE))
    from study import PROBLEMS, pending

    out, failed = Path(results), 0
    todo = [(r, shape) for r, shape in pending(rows, out, problem) if only in r["model"]]
    start, worst = time.monotonic(), TIMEOUT_S / 3600 * USD_PER_HOUR
    print(f"{GPU}: ${USD_PER_HOUR:.2f} an hour, at most ${worst:.2f} a call; {len(todo)} calls to make, stopping at ${max_usd:.2f}")
    for r, shape in todo[:1] if smoke else todo:
        name = f"{r['problem']} {r['model']} {PROBLEMS[r['problem']][2][shape]}"
        # Time on this machine's clock, waiting for a GPU included: more than Modal bills for.
        spent = (time.monotonic() - start) / 3600 * USD_PER_HOUR
        if spent + worst > max_usd:
            print(f"stopping: up to ${spent:.2f} spent, and the next call could take it over ${max_usd:.2f}")
            break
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
        print(
            f"{name}: {len(after.splitlines()) - len(before.splitlines())} new results in {out} (up to ${(time.monotonic() - start) / 3600 * USD_PER_HOUR:.2f} spent)"
        )
