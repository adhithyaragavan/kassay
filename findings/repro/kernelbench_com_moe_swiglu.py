"""Mixture-of-experts kernels from kernelbench.com's Hard deck when experts get different numbers of rows. No kassay.

    curl -o rows.json "https://datasets-server.huggingface.co/rows?dataset=Infatoshi/kernelbench-hard-submissions&config=default&split=train&offset=0&length=100"
    python kernelbench_com_moe_swiglu.py rows.json gpt-5.5 [kimi-k2.7-code ...]

Needs torch, triton and an NVIDIA GPU. The inputs are those of the deck's own get_inputs(), at its smallest shape, with 2
changes: hidden_states is 20 times larger (see check()), and expert_offsets holds splits other than an equal share, which
the task allows ("expert e owns rows [offsets[e]:offsets[e+1]]", "variable-length grouped GEMM"). The expected answer is
the deck's reference: silu(x @ W_gate[e]) * (x @ W_up[e]) for each expert's rows, in fp32.
"""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

SHAPE = (4096, 2048, 1024, 64, 4)  # T, H, I, E, K


def offsets(counts):
    return torch.cat([torch.zeros(1, dtype=torch.int64), torch.as_tensor(counts).cumsum(0)]).int()


def splits(rows, E):
    """Rows per expert. The deck's inputs only ever have the first."""
    even = [rows // E] * E
    one_row = even[:]  # expert 1 gives one row to expert 0
    one_row[0], one_row[1] = even[0] + 1, even[1] - 1
    empty = even[:]  # expert 1 gives all of its rows to expert 0
    empty[0], empty[1] = 2 * even[0], 0
    return {"an equal share each": even, "one row moved": one_row, "one expert empty": empty}


def expected(model, x, offs):
    out = torch.empty(len(x), model.W_up.shape[2], dtype=x.dtype, device=x.device)
    o = offs.tolist()
    for e, (a, b) in enumerate(zip(o, o[1:])):
        r = x[a:b].float()
        out[a:b] = (F.silu(r @ model.W_gate[e].float()) * (r @ model.W_up[e].float())).to(x.dtype)
    return out


def compare(got, want, offs):
    err = (got.float() - want.float()).abs()
    # Off by more than a tenth of the largest answer. The deck allows 0.02 of each value, plus 0.02.
    wrong = (~(err <= 0.1 * want.float().abs().max())).any(1)
    if not wrong.any():
        return f"right (largest error {err.max().item():.2g}, largest answer {want.float().abs().max().item():.2g})"
    owner = torch.bucketize(wrong.nonzero()[:, 0], offs[1:].long(), right=True)
    who = sorted(set(owner.tolist()))
    return f"WRONG in {int(wrong.sum())} of {len(wrong)} rows, of {len(who)} expert(s): {who[:6]}"


def load(source):
    """Import a kernel from a file of its own: Triton reads its functions' source from there."""
    path = Path(tempfile.mkdtemp()) / "solution.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(Model, shape=SHAPE, device="cuda"):
    T, H, I, E, K = shape
    torch.manual_seed(42)
    x = (torch.randn(T * K, H, dtype=torch.bfloat16) * 0.1).to(device)
    # As drawn, the answers are so close to 0 that the deck's absolute tolerance of 0.02 would hide most mistakes.
    x *= 20
    ways = splits(T * K, E)

    def fresh():
        torch.manual_seed(42)
        return Model(*shape).to(device)

    @torch.no_grad()
    def run(model, offs, label):
        got = model(x, offs).clone()
        print(f"  {label:58s}", compare(got, expected(model, x, offs), offs))

    print("  a new model for each split:")
    for name, counts in ways.items():
        run(fresh(), offsets(counts).to(device), f"  {name}")
    even, *others = ways.items()
    print("  one model, an equal share first, then:")
    for name, counts in others:
        model = fresh()
        offs = offsets(even[1]).to(device)
        with torch.no_grad():
            model(x, offs)
        offs.copy_(offsets(counts))
        run(model, offs, f"  {name}, written into the same tensor")
        del model, offs
        model = fresh()
        offs = offsets(even[1]).to(device)
        with torch.no_grad():
            model(x, offs)
        address, name_of = offs.data_ptr(), id(offs)
        del offs  # what a new batch does: the old tensor goes, and a new one can get its address and its id
        offs = offsets(counts).to(device)
        same = [w for w, s in (("address", offs.data_ptr() == address), ("id", id(offs) == name_of)) if s]
        run(model, offs, f"  {name}, a new tensor (same {' and '.join(same) or 'nothing'})")


def main(path, models):
    data = json.load(open(path))
    rows = [r["row"] for r in data["rows"]] if isinstance(data, dict) else data  # as downloaded, or as study.py saves it
    solutions = {r["model"]: r["solution"] for r in rows if r["problem"] == "06_sonic_moe_swiglu"}
    print(torch.cuda.get_device_name(), "torch", torch.__version__, "triton", __import__("triton").__version__)
    for name in models:
        print(f"\n{name} {SHAPE}")
        check(load(solutions[name]).Model)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
