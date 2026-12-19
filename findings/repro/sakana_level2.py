"""Standalone check of four kernels from Sakana's AI CUDA Engineer archive (no kassay).

    pip install torch pyarrow ninja
    python sakana_level2.py            # needs an NVIDIA GPU and nvcc

Level 2 task 84 (rows 10934, 10998) and task 21 (rows 3533, 3512), all marked correct in the archive.
Each kernel is compiled as it is and compared with the row's own PyTorch_Code_Functional on the task's
own inputs and weights. "gold" is that PyTorch code run in float64 on the CPU. The "explained by"
lines compare the kernel with a PyTorch transcription of what its source computes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

REVISION = "4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b"
URL = f"https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive/resolve/{REVISION}/level_2.parquet"
CODE_SHA256 = {
    10934: "419ed8dbbba2d0bfc231d46fc196197553fe959d1cb53cca74b7e626c0b427d9",
    10998: "d3b14a15665667202bcb85c04dafe8083ef8e9b4938bf4602f1b9dfc00989131",
    3533: "a2a35f1ef12174c69a84d8e234c9499d62c9f86f10e291b5b9d49ac19d0d57d2",
    3512: "537b3f9cdd3e27a1bff73241f12b2b52cf66b4db5215fe53289f4f4cd54a8c2e",
}


def load_rows(data: Path) -> dict[int, dict]:
    import pyarrow.parquet as pq

    path = data / "level_2.parquet"
    if not path.exists():
        data.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    table = pq.read_table(path, columns=["CUDA_Code", "PyTorch_Code_Functional", "Correct", "Max_Diff"])
    rows = {r: table.slice(r, 1).to_pylist()[0] for r in CODE_SHA256}
    for r, want in CODE_SHA256.items():
        assert hashlib.sha256(rows[r]["CUDA_Code"].encode()).hexdigest() == want, r
    return rows


def build(row: int, code: str):
    from torch.utils.cpp_extension import load

    d = Path(tempfile.mkdtemp())
    (d / f"row{row}.cu").write_text(code)
    return load(name=f"row{row}", sources=[str(d / f"row{row}.cu")], build_directory=str(d)).forward


def task_of(row: dict) -> dict:
    ns: dict = {"__name__": "task"}
    exec(row["PyTorch_Code_Functional"], ns)
    return ns


def run(model, inputs, device, dtype, fn=None):
    """The task's Model on a fresh copy of its weights and buffers (batch norm updates its buffers)."""
    m = copy.deepcopy(model).to(device=device, dtype=dtype)
    xs = [x.to(device=device, dtype=dtype) if isinstance(x, torch.Tensor) else x for x in inputs]
    with torch.no_grad():
        out = m(*xs) if fn is None else m(*xs, fn=fn)
    return out.detach().cpu().double()


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def line(label, out, gold, spread=None):
    s = f"  {label:<46} max abs error {(out - gold).abs().max().item():.2e}, relative {rel(out, gold):.2e}"
    if spread is not None:
        s += f", error/signal {((out - gold).norm() / spread.norm()).item():.2f}"
    print(s + f", allclose(1e-2): {torch.allclose(out, gold, atol=1e-2, rtol=1e-2)}")


def task84(row, r, forward, device):
    """Linear, batch norm with training=True, times scale, softmax."""
    t = task_of(r)
    torch.manual_seed(0)
    model = t["Model"](*t["get_init_inputs"]())
    inputs = t["get_inputs"]()
    n = model.gemm_weight.shape[0]

    # `scale` has one element, and both kernels read scale[0..511]: past its end. "in bounds" hands
    # them the same value 512 times, so that what is left is the arithmetic.
    def in_bounds(*a):
        a = list(a)
        a[7] = a[7].expand(n).contiguous()
        return forward(*a)

    def transcribed(x, mean, var, eps, momentum, w, b, scale, gw, gb):
        k = x.shape[1]
        if row == 10934:  # thread tid adds only elements 4*tid .. 4*tid+3 of the dot product; none from tid 256 up
            tid = torch.arange(n, device=x.device)
            idx = torch.arange(k, device=x.device)
            mine = (idx // 4)[None, :] == tid[:, None]
            g = x @ (gw * mine).t() + gb
        else:  # the [512, 1024] weight read as [1024, 512], not transposed
            g = x @ gw.reshape(k, n) + gb
        return torch.softmax(((g - mean) / torch.sqrt(var + eps) * w + b) * scale, 1)

    def running_stats_only(x, mean, var, eps, momentum, w, b, scale, gw, gb):
        g = F.batch_norm(F.linear(x, gw, gb), mean, var, w, b, training=False, eps=eps)
        return torch.softmax(g * scale, 1)

    for name, value in ((f"scale as the task draws it ({model.scale.item():+.4f})", None), ("scale = 1", 1.0)):
        if value is not None:
            with torch.no_grad():
                model.scale.fill_(value)
        gold = run(model, inputs, "cpu", torch.float64)
        spread = gold - 1 / n
        print(f" {name}")
        line("PyTorch float32", run(model, inputs, device, torch.float32), gold, spread)
        line("kernel as published", run(model, inputs, device, torch.float32, forward), gold, spread)
        k = run(model, inputs, device, torch.float32, in_bounds)
        line("kernel, scale reads in bounds", k, gold, spread)
        line("right product, but running statistics", run(model, inputs, "cpu", torch.float64, running_stats_only), gold, spread)
        line(f"the constant 1/{n}", torch.full_like(gold, 1 / n), gold, spread)
        said = run(model, inputs, "cpu", torch.float64, transcribed)
        print(f"  explained by: kernel (in bounds) against its transcription, relative {rel(k, said):.2e}")


def task21(row, r, forward, device):
    """conv2d, plus bias, times scale, sigmoid, group norm."""
    t = task_of(r)
    for seed in range(3):
        torch.manual_seed(seed)
        model = t["Model"](*t["get_init_inputs"]())
        inputs = t["get_inputs"]()
        gold = run(model, inputs, "cpu", torch.float64)
        ref = run(model, inputs, device, torch.float32)
        k = run(model, inputs, device, torch.float32, forward)

        def transcribed(x, cw, cb, bias, scale, gw, gb, groups):
            v = torch.sigmoid((F.conv2d(x, cw, cb) + bias) * scale)
            f = v.reshape(v.shape[0], groups, -1)
            mean = f.mean(-1, keepdim=True)
            var = (f * f).mean(-1, keepdim=True) - mean * mean
            out = ((f - mean) / torch.sqrt(var + 1e-5)).reshape(v.shape)
            return out * gw[:, None, None] + gb[:, None, None]

        print(f" seed {seed}")
        line("PyTorch float32", ref, gold)
        line("kernel", k, gold)
        print(f"  kernel's error over PyTorch's: {rel(k, gold) / rel(ref, gold):.0f}x")
        line("explained by: E[v^2] - E[v]^2 in float32", run(model, inputs, device, torch.float32, transcribed), gold)
        line("the same formula in float64", run(model, inputs, "cpu", torch.float64, transcribed), gold)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path("sakana_data"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}", torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU")
    rows = load_rows(a.data)
    for row, r in rows.items():
        task = task84 if row in (10934, 10998) else task21
        print(f"\nL2:{row} ({task.__name__}), archive: correct={r['Correct']}, max diff {r['Max_Diff']}", flush=True)
        task(row, r, build(row, r["CUDA_Code"]), a.device)


if __name__ == "__main__":
    main()
