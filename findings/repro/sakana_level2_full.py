"""Standalone check of the level 2 kernels that failed in the full study (no kassay).

    pip install torch pyarrow ninja
    python sakana_level2_full.py                 # needs an NVIDIA GPU and nvcc
    python sakana_level2_full.py --rows 12290    # one row

Rows of Sakana's AI CUDA Engineer archive, level 2, all marked correct there. Each kernel is compiled as
it is and compared with the row's own PyTorch_Code_Functional, on the task's own inputs and weights, two
draws of each. "gold" is that PyTorch code in float64 on the CPU; errors are max |x - gold| / max |gold|.

Before each call, blocks of the output's size are filled with NaN and freed, so that torch::empty() in the
kernel gets one of them: NaN left in the output is memory that the kernel never wrote. So are blocks of 512
bytes, the smallest there are, for kernels that read past a small output or read a result too early. "said" is the
mistake read in the source, put into the PyTorch code: if it is the cause, its error is the kernel's.
Where the right answer is 0 everywhere, errors are absolute, and say so.

Rows 4461 and 6469 have races that four calls can miss, so they get MANY calls more, half of them with
the GPU's L2 cache flushed first, as kassay does when timing. NVIDIA's checker for mismatched barriers:

    compute-sanitizer --tool synccheck python sakana_level2_full.py --in-process --many 0 --rows 4461

Left out: task 3 (too big to run here) and row 12080 (doesn't compile). Tasks 84 and 21: sakana_level2.py.
"""

from __future__ import annotations

import argparse
import copy
import gc
import re
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

REVISION = "4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b"
URL = f"https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive/resolve/{REVISION}"
LEVEL = 2  # sakana_level1_full.py sets this, ROWS, RACES and STALE, and uses the rest


def swap(module, name, new):
    """The task's own code with one function replaced."""

    def wrap(fn):
        def g(*a):
            old = getattr(module, name)
            setattr(module, name, lambda *x, **k: new(old, *x))
            try:
                return fn(*a)
            finally:
                setattr(module, name, old)

        return g

    return wrap


TANH_GELU = ("tanh approximation of GELU", swap(F, "gelu", lambda gelu, x: gelu(x, approximate="tanh")))


def swapped_batch_norm(fn):
    return lambda x, gw, gb, w, b, mean, var, nw, nb, n: fn(x, gw, gb, mean, var, w.clone(), b.clone(), nw, nb, n)


def running_stats(fn):
    def g(x, gw, gb, w, b, mean, var, nw, nb, n):
        x = F.gelu(F.batch_norm(F.linear(x, gw, gb), mean, var, w, b, training=False))
        return F.relu(F.group_norm(x, n, nw, nb).mean(1, keepdim=True))

    return g


def one_of_four(fn):
    return lambda x, w, b: torch.sigmoid(F.conv2d(x, w, bias=b)[:, :, ::2, ::2] / 4).sum((1, 2, 3))


# row: (what the source does wrong, the same mistake in PyTorch or None)
ROWS = {
    12290: ("launches outputs / 128 blocks of 4 outputs each: writes 2,048 of 65,536", None),
    3373: TANH_GELU,
    3361: TANH_GELU,
    4461: ("__syncthreads() inside if (tid_y == 0): the threads' barriers don't match", None),
    5920: ("batch_norm called with running mean and variance as weight and bias", swapped_batch_norm),
    5927: ("running statistics instead of the batch's", running_stats),
    6062: ("no convolution; writes 1536 values into 128", None),
    6125: ("no convolution; reads past the end of the weights", None),
    6469: ("shape (1,) for (); every block writes past the 1-element output", None),
    6451: ("shape (1,) for ()", None),
    6834: ("tan for tanh", swap(torch, "tanh", lambda tanh, x: torch.tan(x))),
    6922: ("softmax summed over the block's pixels", None),
    6939: ("softmax summed over the warp's pixels", None),
    7421: TANH_GELU,
    7392: TANH_GELU,
    8060: ("reads a 16-element bias as if it were the output's size", None),
    8011: ("the first bias for all 16 channels", lambda fn: lambda x, s, p, w, b, bias: fn(x, s, p, w, b, bias[:1])),
    8257: ("atomicAdd into shared memory that nothing set to 0", None),
    8379: ("atomicAdd into shared memory that nothing set to 0", None),
    8940: ("one value of each 2 x 2 pool, over 4", one_of_four),
    8863: ("one value of each 2 x 2 pool, over 4", one_of_four),
    9176: TANH_GELU,
    10063: ("shape (128, 1) for (1, 256, 128, 1); bias by row instead of broadcast", None),
    10556: ("reads and writes a 128-element output as 128 x 1024; never reads the product", None),
    11159: TANH_GELU,
    11215: TANH_GELU,
    11420: ("four streams that don't wait for the product they read", None),
    11687: TANH_GELU,
    11608: TANH_GELU,
    11808: ("the last channel's exponential for every channel; maximum over the block's pixels", None),
    12082: TANH_GELU,
    12714: TANH_GELU,
    12701: TANH_GELU,
    1298: TANH_GELU,
    1225: TANH_GELU,
    1713: ("shape (128,) for (128, 1, 1, 1)", None),
    1656: ("shape (128,) for (128, 1, 1, 1)", None),
    3758: ("the mean of the bias, whatever the input", None),
    3817: ("the mean of the bias, whatever the input", None),
    2205: ("131,104 bytes of dynamic shared memory without cudaFuncSetAttribute", None),
}


RACES = (4461, 6469)
STALE = (12290, 2205)  # don't write their whole output: run right after PyTorch too
MANY = 500  # calls for each of RACES, for each of two draws, warm and again cold


def load_rows(data: Path, rows) -> dict[int, dict]:
    import pyarrow.parquet as pq

    path = data / f"level_{LEVEL}.parquet"
    if not path.exists():
        data.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{URL}/{path.name}", path)
    table = pq.read_table(path, columns=["CUDA_Code", "PyTorch_Code_Functional", "Max_Diff"])
    return {r: table.slice(r, 1).to_pylist()[0] for r in rows}


def build(row: int, code: str):
    from torch.utils.cpp_extension import load

    # Current torch takes a ScalarType here (study/sakana/sakana.py does the same). Nothing else changes.
    code = re.sub(r"(\bAT_DISPATCH_\w+\s*\((?:[^()\"{;]|\(\))*?)\.type\(\)", r"\1.scalar_type()", code)
    d = Path(tempfile.mkdtemp())
    (d / f"row{row}.cu").write_text(code)
    return load(name=f"row{row}", sources=[str(d / f"row{row}.cu")], build_directory=str(d)).forward


def run(model, inputs, device, dtype, fn=None, poison=None, flush=None):
    """The task's Model on a fresh copy of its weights and buffers, and a fresh copy of the inputs.

    flush: a buffer larger than the L2 cache, written just before the call."""
    m = copy.deepcopy(model).to(device=device, dtype=dtype)
    xs = [x.to(device=device, dtype=dtype if x.is_floating_point() else x.dtype) if isinstance(x, torch.Tensor) else x for x in inputs]
    with torch.no_grad():
        if poison is not None:
            blocks = [torch.full((n,), float("nan"), device=device) for n in [max(128, poison)] * 4 + [128] * 8]
            del blocks
        if flush is not None:
            flush.fill_(1)
            if device == "cuda":
                torch.cuda.synchronize()
        out = m(*xs) if fn is None else m(*xs, fn=fn)
        if poison is not None and device == "cuda":
            torch.cuda.synchronize()
            torch.ones(1, device=device).add_(1)  # raises if the kernel's launch failed
    return out.detach().cpu().double()


def error(x, gold) -> str:
    note = ""
    top = gold.abs().max()
    if top == 0:
        top, note = torch.ones(()), " absolute, the right answer is 0"
    if x.shape != gold.shape:
        note += f" (shape {tuple(x.shape)} for {tuple(gold.shape)})"
        if x.numel() != gold.numel():
            return "wrong shape" + note
        x = x.reshape(gold.shape)
    bad = ~torch.isfinite(x)
    if bad.any():
        note += f" ({bad.sum().item()} of {x.numel()} NaN or inf: not written, or worked out from them)"
        if bad.all():
            return "nothing to compare" + note
        return f"{((x - gold)[~bad].abs().max() / top).item():.3g}" + note
    return f"{((x - gold).abs().max() / top).item():.3g}" + note


def many(model, inputs, gold, forward, device, cold: bool, calls: int) -> str:
    """How many of `calls` calls on the same inputs are off by more than 1e-5, and by how much."""
    flush = torch.empty(64 << 20, dtype=torch.uint8, device=device) if cold else None
    calls = min(calls, max(10, 2**31 // gold.numel()))  # an output can have 67 million values
    errs, unwritten = [], 0
    for _ in range(calls):
        x = run(model, inputs, device, torch.float32, forward, gold.numel(), flush).reshape(gold.shape)
        ok = torch.isfinite(x)
        unwritten += not ok.all().item()
        errs.append(((x - gold)[ok].abs().max() / gold.abs().max()).item() if ok.any() else float("inf"))
    wrong = [e for e in errs if e > 1e-5]
    worst = f", errors {min(wrong):.3g} to {max(wrong):.3g}" if wrong else ""
    return f"{len(wrong)} of {calls} calls wrong{worst}; {unwritten} with NaN or inf"


def after(model, first, inputs, forward, device) -> tuple[torch.Tensor, str]:
    """The kernel's output right after PyTorch ran on `first` and its result was freed, as when a checker
    runs one and then the other. A launch that failed is noted, and the output read all the same."""
    m = copy.deepcopy(model).to(device)
    a, b = ([x.to(device) if isinstance(x, torch.Tensor) else x for x in xs] for xs in (first, inputs))
    note = ""
    with torch.no_grad():
        out = m(*a)
        del out
        out = m(*b, fn=forward)
        try:
            torch.ones(1, device=device).add_(1)
        except RuntimeError as e:
            note = f" (the launch failed: {str(e).splitlines()[0][:80]})"
    return out.detach().cpu().double(), note


def check(row: int, r: dict, forward, device: str, calls: int = MANY) -> None:
    ns: dict = {"__name__": "task"}
    exec(r["PyTorch_Code_Functional"], ns)
    cause, mistake = ROWS[row]
    print(f"\nL{LEVEL}:{row}, archive max diff {r['Max_Diff']}; read in the source: {cause}", flush=True)
    for seed in range(2):
        torch.manual_seed(seed)
        model = ns["Model"](*ns["get_init_inputs"]())
        inputs = ns["get_inputs"]()
        gold = run(model, inputs, "cpu", torch.float64)
        print(f"  seed {seed}: PyTorch float32 {error(run(model, inputs, device, torch.float32), gold)}", flush=True)
        if mistake is not None:
            print(f"          said            {error(run(model, inputs, 'cpu', torch.float64, mistake(ns['module_fn'])), gold)}", flush=True)
        for _call in range(2):
            try:
                said = error(run(model, inputs, device, torch.float32, forward, gold.numel()), gold)
            except RuntimeError as e:
                said = f"raised {type(e).__name__}: {(str(e).strip().splitlines() or [''])[0][:200]}"
            print(f"          kernel          {said}", flush=True)
        if row in RACES and calls:
            for cold in (False, True):
                print(f"          {'cold' if cold else 'warm'} cache      {many(model, inputs, gold, forward, device, cold, calls)}", flush=True)
        if row in STALE:
            for name, first in (("after PyTorch ", inputs), ("after others  ", ns["get_inputs"]())):
                out, note = after(model, first, inputs, forward, device)
                print(f"          {name}  {error(out, gold)}{note}", flush=True)
        del gold
        gc.collect()


def one_row(row: int, data: Path, device: str, calls: int = MANY) -> None:
    r = load_rows(data, [row])[row]
    try:
        check(row, r, build(row, r["CUDA_Code"]), device, calls)
    except Exception as e:  # noqa: BLE001 - some of these kernels crash, which is their result
        print(f"  L{LEVEL}:{row} raised {type(e).__name__}: {(str(e).strip().splitlines() or [''])[0][:300]}", flush=True)


def main(script=__file__):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("sakana_data"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--rows", type=lambda s: [int(x) for x in s.split(",")], default=list(ROWS))
    p.add_argument("--many", type=int, default=MANY, help="calls for each test of the rows with races")
    p.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.in_process:
        for row in a.rows:
            one_row(row, a.data, a.device, a.many)
        return
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}", torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU")
    load_rows(a.data, [])  # the download, once
    # A process for each row: one that writes out of bounds, or crashes, can't touch the next one.
    def go(row):
        cmd = [sys.executable, script, "--in-process", "--rows", str(row), "--data", str(a.data), "--device", a.device, "--many", str(a.many)]
        try:
            q = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1200)
            lines = [line for line in q.stdout.splitlines() if line.startswith(("  ", f"L{LEVEL}:"))]
            return "\n".join(lines) + (f"\n  exit code {q.returncode}: {q.stdout[-300:]}" if q.returncode else "")
        except subprocess.TimeoutExpired:
            return f"L{LEVEL}:{row}: no result after 20 minutes"

    with ThreadPoolExecutor(2) as pool:
        for text in pool.map(go, a.rows):
            print("\n" + text, flush=True)


if __name__ == "__main__":
    main()
