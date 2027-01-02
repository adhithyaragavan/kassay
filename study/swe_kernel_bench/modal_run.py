"""The tasks a T4 can't compile, on a rented L4 (Modal, billed by the second), in one call.

    modal run study/swe_kernel_bench/modal_run.py --names "nvfp4_linear kv_c4"   # a first look: two problems, no leads
    modal run study/swe_kernel_bench/modal_run.py                                # leads.py, then every problem in paid_tasks.py

The call is stopped after TIMEOUT_S, which caps what it can cost; that is printed first. What it prints is also kept in
kassay_out/swe_kernel_bench_l4.txt, so a run that is stopped keeps what it had.
"""

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
BENCH = "https://github.com/IBM/SWE-kernel-bench"
COMMIT = "e6b2c7400fecb45098ebe9ec52a8c6aeb6203438"
image = (
    modal.Image.from_registry("pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel")
    .env({"PIP_BREAK_SYSTEM_PACKAGES": "1"})
    .apt_install("build-essential", "git")
    .pip_install("triton==3.6.0", "ninja", "numpy", "nvidia-cutlass-dsl==4.9.1", "apache-tvm-ffi==0.1.16")
    .run_commands(f"git init -q /swe && cd /swe && git fetch -q --depth 1 {BENCH} {COMMIT} && git checkout -q FETCH_HEAD")
)
if modal.is_local():
    root = HERE.parents[1]
    for d in ("src", "study/swe_kernel_bench"):
        image = image.add_local_dir(root / d, f"/kassay/{d}", copy=True, ignore=["**/__pycache__"])
    for f in ("pyproject.toml", "README.md", "LICENSE"):
        image = image.add_local_file(root / f, f"/kassay/{f}", copy=True)
    image = image.run_commands(
        "pip install --no-deps /kassay", "cd / && python -I -c 'import kassay, triton, torch, cutlass, tvm_ffi' && nvcc --version"
    )
app = modal.App("kassay-swe-kernel-bench", image=image)

CORES, MEMORY_GIB, TIMEOUT_S = 4, 32, 2400
USD_PER_HOUR = 0.74 + 0.0473 * CORES + 0.008 * MEMORY_GIB  # an L4, from `modal billing rates`, 2027-01-02


@app.function(gpu="L4", cpu=(CORES, CORES), memory=(MEMORY_GIB << 10, MEMORY_GIB << 10), timeout=TIMEOUT_S, max_containers=1)
def run(names: list[str], leads: bool):
    """Yields what the scripts print, line by line."""
    here = "/kassay/study/swe_kernel_bench"
    commands = [["nvidia-smi", "-L"]] + [["python", f"{here}/leads.py", "/swe"]] * leads + [["python", f"{here}/tasks.py", "/swe", *names]]
    for command in commands:
        p = subprocess.Popen(
            ["env", "TORCH_CUDA_ARCH_LIST=8.9", "PYTHONUNBUFFERED=1", *command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        yield from p.stdout
        yield f"exit {p.wait()}: {' '.join(command[:2])}\n"


@app.local_entrypoint()
def main(names: str = ""):
    print(f"L4: ${USD_PER_HOUR:.2f} an hour, at most ${USD_PER_HOUR * TIMEOUT_S / 3600:.2f} for this call")
    out = HERE.parents[1] / "kassay_out/swe_kernel_bench_l4.txt"
    out.parent.mkdir(exist_ok=True)
    with out.open("a") as f:
        for line in run.remote_gen(names.split() or ["paid"], not names):
            f.write(line)
            f.flush()
            print(line, end="")
