"""Run study.py on a rented GPU with Modal, billed by the second.

    pip install modal && modal token new                          # once
    modal run study/kernelbench_com/modal_run.py --smoke          # one kernel, one shape: check that it works
    modal run study/kernelbench_com/modal_run.py --problem 03     # one problem (03, 06 or 07)
    modal run study/kernelbench_com/modal_run.py                  # everything that isn't in the results yet

The results come back to --results (default study/kernelbench_com/results.jsonl) as each kernel finishes, so a
run that stops can be started again. The GPU is the one the kernels were written for. The kernels run in Modal's
container, not on this machine.
"""

import json
import subprocess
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
PROBLEMS = ("03_paged_attention", "06_sonic_moe_swiglu", "07_w4a16_gemm")
app = modal.App("kassay-kernelbench-com", image=image)


# The float64 answers are worked out on the CPU: the largest MoE shape has 13 GB of weights in float64.
@app.function(gpu="RTX-PRO-6000", cpu=16, memory=98304, timeout=7200, max_containers=1)
def judge_kernel(rows: list, model: str, problem: str, shapes: str, done: str) -> str:
    """The results file after judging one model's kernel for one problem, starting from the lines in `done`."""
    work = Path("/tmp/study")
    work.mkdir(exist_ok=True)
    (work / "rows.json").write_text(json.dumps(rows))
    (work / "results.jsonl").write_text(done)
    cmd = ["python", "/kassay/study/kernelbench_com/study.py", "run", "--data", str(work), "--results", str(work / "results.jsonl")]
    cmd += ["--work", str(work / "work"), "--device", "cuda", "--only", model, "--problem", problem] + (
        ["--shapes", shapes] if shapes else []
    )
    subprocess.run(["nvidia-smi", "-L"], check=True)
    subprocess.run(cmd, check=True)
    return (work / "results.jsonl").read_text()


@app.local_entrypoint()
def main(results: str = str(HERE / "results.jsonl"), data: str = "kassay_out/kernelbench_com", problem: str = "", smoke: bool = False):
    if not (Path(data) / "rows.json").exists():
        subprocess.run(["python3", str(HERE / "study.py"), "fetch", "--data", data], check=True)
    rows = json.loads((Path(data) / "rows.json").read_text())
    out = Path(results)
    todo = [r for r in rows if r["correct"] and r["problem"] in PROBLEMS and problem in r["problem"]]
    todo.sort(key=lambda r: (r["problem"], r["model"]))
    for r in todo[:1] if smoke else todo:
        before = out.read_text() if out.exists() else ""
        out.write_text(judge_kernel.remote([r], r["model"], r["problem"], "0" if smoke else "", before))
        print(f"{r['problem']} {r['model']}: {len(out.read_text().splitlines()) - len(before.splitlines())} new results in {out}")
