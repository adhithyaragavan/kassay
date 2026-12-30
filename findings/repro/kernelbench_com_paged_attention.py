"""Paged attention kernels from kernelbench.com's Hard deck on sequences shorter than the batch's longest. No kassay.

    curl -o rows.json "https://datasets-server.huggingface.co/rows?dataset=Infatoshi/kernelbench-hard-submissions&config=default&split=train&offset=0&length=100"
    python kernelbench_com_paged_attention.py rows.json gpt-5.5 [glm-5.2 ...]

Needs torch, triton and an NVIDIA GPU. The inputs are those of the deck's own get_inputs(). Only seq_lens is
changed, to lengths the task allows ("a KV cache of seq_len[b] tokens"), and the expected answer is the
deck's reference: gather the pages, cut at seq_lens[b], softmax in fp32.
"""

import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

SHAPES = [
    (8, 32, 8, 128, 1024, 16),
    (32, 32, 8, 128, 2048, 16),
    (4, 64, 8, 128, 4096, 16),
    (16, 32, 8, 128, 1535, 16),
    (8, 16, 4, 64, 2000, 16),
]


def get_inputs(B, H, Hkv, D, L, P):
    per_seq = (L + P - 1) // P
    total = max(B * per_seq + 8, 64)
    query = torch.randn(B, H, D, dtype=torch.bfloat16) * 0.1
    kv_cache = torch.randn(total, P, Hkv, 2 * D, dtype=torch.bfloat16) * 0.1
    table = torch.randperm(total)[: B * per_seq].reshape(B, per_seq).int()
    return [t.cuda() for t in (query, kv_cache, table, torch.full((B,), L, dtype=torch.int32))]


def expected(query, kv_cache, block_table, seq_lens):
    B, H, D = query.shape
    _, P, Hkv, _ = kv_cache.shape
    out = torch.empty_like(query)
    for b in range(B):
        n = int(seq_lens[b])
        kv = kv_cache[block_table[b, : (n + P - 1) // P].long()].flatten(0, 1)[:n].float()
        k, v = (x.repeat_interleave(H // Hkv, dim=1) for x in (kv[..., :D], kv[..., D:]))
        probs = torch.softmax(torch.einsum("hd,lhd->hl", query[b].float(), k) / math.sqrt(D), dim=-1)
        out[b] = torch.einsum("hl,lhd->hd", probs, v).to(query.dtype)
    return out


def compare(got, want):
    nan = torch.isnan(got).flatten(1).any(1)
    worst = (got.float() - want.float())[~nan].abs().max().item() if (~nan).any() else float("nan")
    return (
        f"{int(nan.sum())} of {len(nan)} sequences NaN, largest error elsewhere {worst:.2g} (largest answer {want.float().abs().max():.2g})"
    )


def is_nan(model, q, kv, table, L, n):
    """Whether the answer for sequence 0 is NaN when it has n tokens and the others have L."""
    lens = torch.tensor([n] + [L] * (len(q) - 1), dtype=torch.int32).cuda()
    return bool(torch.isnan(model(q.clone(), kv, table, lens)[0]).any())


def load(source):
    """Import a kernel from a file of its own: Triton reads its functions' source from there."""
    path = Path(tempfile.mkdtemp()) / "solution.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(path, models):
    data = json.load(open(path))
    rows = [x["row"] for x in data["rows"]] if isinstance(data, dict) else data  # as downloaded, or as study.py saves it
    solutions = {r["model"]: r["solution"] for r in rows if r["problem"] == "03_paged_attention"}
    print(torch.cuda.get_device_name(), "torch", torch.__version__, "triton", __import__("triton").__version__)
    for name in models:
        solution = load(solutions[name])
        for shape in SHAPES:
            L = shape[4]
            torch.manual_seed(42)
            model = solution.Model(*shape).cuda()
            q, kv, table, full = get_inputs(*shape)
            print(f"\n{name} {shape}")
            print("  every sequence full:          ", compare(model(q, kv, table, full).clone(), expected(q, kv, table, full)))
            short = full.clone()
            short[0] = 100
            args = (q.clone(), kv, table, short)
            print("  sequence 0 has 100 tokens:    ", compare(model(*args).clone(), expected(*args)))
            # The longest length that gives NaN, by bisection (it is NaN at 1 token if at all).
            if is_nan(model, q, kv, table, L, 1):
                lo, hi = 1, L
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    lo, hi = (mid, hi) if is_nan(model, q, kv, table, L, mid) else (lo, mid)
                print(f"  sequence 0 is NaN up to {lo} tokens, right from {hi}")
            # The same query tensor again, with the new lengths in a new tensor: a decode loop that refills its query buffer.
            before = model(q, kv, table, full).clone()
            got = model(q, kv, table, short).clone()
            same = torch.equal(got[0], before[0])
            print("  same query tensor, new lengths:", compare(got, expected(q, kv, table, short)))
            print(f"     sequence 0's answer is {'its previous one, bit for bit' if same else 'a new one'}")
            # New lengths written into the old tensor instead.
            full.copy_(short)
            print("  same tensors, lengths refilled:", compare(model(q, kv, table, full).clone(), expected(q, kv, table, full)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
