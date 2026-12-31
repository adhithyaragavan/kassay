"""Tasks marked for newer GPUs (sm80+, sm90+) that compile for a T4 anyway, in the form of more_tasks.py. Triton ones."""

import torch
from more_tasks import F16, F32, I32, _gen, _lengths, _wide

from kassay import T

BF16 = [torch.bfloat16]


def relu2(seed, m=33, n=1000):
    g, _ = _gen(seed)
    return [torch.randn(m, n, generator=g), torch.randn(m, n, generator=g)]


def xent(seed, scale=3.0, b=2, rows=37, vocab=5000):
    """scale 20: confident predictions, right ones and wrong ones."""
    g, _ = _gen(seed)
    return [scale * torch.randn(b, rows, vocab, generator=g), torch.randint(0, vocab, (b, rows), generator=g)]


def sinkhorn(seed, same_grad=False, s=5, b=33, n=4):
    """same_grad: a gradient of ones, as in every workload. The right answer is then 0, up to the iteration's own error."""
    g, _ = _gen(seed)
    x = lambda: torch.randn(s, b, n, n, generator=g)  # noqa: E731
    return [x(), torch.ones(s, b, n, n) if same_grad else x()]


def sinkhorn_reference(H_res, grad_out, n, iters, recompute):
    with torch.enable_grad():
        h = _wide(H_res).detach().requires_grad_(True)
        g = torch.zeros_like(h[..., 0])
        for _ in range(iters):
            f = -torch.logsumexp(h + g.unsqueeze(2), dim=3)
            g = -torch.logsumexp(h + f.unsqueeze(3), dim=2)
        out = torch.exp(f.unsqueeze(3) + h + g.unsqueeze(2))
        (grad,) = torch.autograd.grad(out, h, _wide(grad_out))
    return out.detach().to(H_res.dtype), grad.to(H_res.dtype)


def grouped_bias(seed, uneven=False, hidden=200):
    """uneven: groups of any size, empty ones too (the workloads' are multiples of 256)."""
    g, r = _gen(seed)
    sizes = _lengths(r, 3, 300) if uneven else [256, 512, 256, 768]
    n, u = sum(sizes), lambda *s: torch.rand(*s, generator=g)
    return [(u(n, hidden) - 0.5) / 2, u(n), u(len(sizes), hidden) - 0.5, torch.tensor([0, *sizes]).cumsum(0)]


def grouped_bias_args(a):  # the scales are fp32 in the task, whatever the rest is
    return dict(a, scales=_wide(a["scales"]), split_sizes=a["offsets"].diff().tolist())


def grouped_bias_reference(dy, scales, bias, offsets, split_sizes):
    group = torch.repeat_interleave(torch.arange(len(split_sizes), device=dy.device), offsets.diff())
    d = _wide(dy)
    dbias = torch.zeros(bias.shape, dtype=d.dtype, device=d.device).index_add_(0, group, d * _wide(scales)[:, None])
    return dbias, (d * _wide(bias)[group]).sum(-1)


def mrope(seed, batched=False, b=2, heads=6, kv_heads=2, seq=65, dim=128):
    """batched: every sequence has positions of its own, so cos and sin are (3, b, seq, dim). The task says (3, 1, seq, dim)."""
    g, _ = _gen(seed)
    x = lambda h: torch.randn(b, seq, h, dim, generator=g)  # noqa: E731
    at = torch.randint(0, 2000, (3, b if batched else 1, seq, 1), generator=g).float()
    freqs = 1e4 ** (-torch.arange(0, dim, 2).float() / dim)
    angles = at * torch.cat([freqs, freqs])
    return [x(heads), x(kv_heads), angles.cos(), angles.sin(), x(heads), x(kv_heads)]


def mrope_args(a):  # (batch, heads, seq, dim) seen through a transpose, as in the workloads
    return {k: v if k in ("cos", "sin") else v.transpose(1, 2) for k, v in a.items()}


def mamba(seed, any_row=False, layers=3, blocks=9, batch=6, steps=4, gens=5, state=(20, 7)):
    g, _ = _gen(seed)
    pick = lambda n: torch.randperm(n, generator=g)[:gens].to(I32)  # noqa: E731
    src = pick(batch) if any_row else torch.arange(gens, dtype=I32)
    x = lambda *s: torch.randn(*s, *state, generator=g)  # noqa: E731
    return [x(layers, blocks), x(layers, batch, steps), src, torch.randint(0, steps, (gens,), generator=g, dtype=I32), pick(blocks)]


def mamba_args(a):  # written in place, through a view with gaps between the blocks
    dst = a["dst"]
    layers, blocks, size = *dst.shape[:2], dst[0, 0].numel()
    pool = torch.zeros(layers, blocks, size + 24, dtype=dst.dtype, device=dst.device)
    return dict(a, dst=pool[:, :, :size].view(dst.shape).copy_(dst))


def pack_qkv(seed, any_order=False, b=3, seq=50, heads=5, dim=60, valid=77):
    g, _ = _gen(seed)
    where = torch.randperm(b * seq, generator=g)[:valid]
    return [*(torch.randn(b, seq, heads, dim, generator=g) for _ in range(3)), where if any_order else where.sort().values]


def unpack(seed, rows=150, heads=5, dim=60, valid=77):
    g, _ = _gen(seed)
    return [torch.randn(valid, heads, dim, generator=g), torch.randperm(rows, generator=g)[:valid].sort().values]


def unpack_args(a):
    indices = a["indices"]
    inv = torch.full((150,), -1, dtype=I32, device=indices.device)
    inv[indices] = torch.arange(len(indices), dtype=I32, device=indices.device)
    return dict(a, inv_indices=inv)


def gated_norm(seed, mean=0.0, rows=33, hidden=50):
    g, _ = _gen(seed)
    x = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return [x(rows, hidden) + mean, x(rows, hidden), torch.rand(hidden, generator=g)]


def gated_norm_reference(x, gate, weight, group_size, eps):
    z = (_wide(x) * torch.nn.functional.silu(_wide(gate))).unflatten(-1, (-1, group_size))
    return (_wide(weight) * (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)).flatten(-2)).to(x.dtype)


def moe_lora(seed, tokens=30, k=3, experts=8, loras=3, rank=16, wide=192, out=96):
    g, _ = _gen(seed)
    x = lambda *s: torch.rand(*s, generator=g)  # noqa: E731
    ids = torch.stack([torch.randperm(experts, generator=g)[:k] for _ in range(tokens)]).to(I32)
    owner = torch.randint(0, loras, (tokens,), generator=g, dtype=I32)
    return [x(tokens, wide), x(loras, experts, rank, wide), x(loras, experts, out, rank), ids, owner]


def moe_lora_args(a, block=16):
    """vLLM's own order: for each LoRA, the (token, choice) pairs by expert, each expert's padded to a whole block."""
    ids, owner, dev = a["topk_ids"].cpu(), a["token_lora_mapping"].cpu(), a["topk_ids"].device
    loras, experts, pairs = *a["lora_a_stacked"].shape[:2], ids.numel()
    room = -(-(pairs + experts * (block - 1)) // block)
    order = torch.full((loras, room * block), pairs, dtype=I32)
    which, padded = torch.full((loras, room), -1, dtype=I32), torch.zeros(loras, dtype=I32)
    for m in range(loras):
        at = 0
        for e in range(experts):
            mine = ((ids == e) & (owner == m)[:, None]).flatten().nonzero().flatten()
            blocks = -(-len(mine) // block)
            order[m, at * block : at * block + len(mine)] = mine.to(I32)
            which[m, at : at + blocks] = e
            at += blocks
        padded[m] = at * block
    return dict(
        a,
        lora_a_stacked=[a["lora_a_stacked"]],
        lora_b_stacked=[a["lora_b_stacked"]],
        topk_weights=torch.ones(ids.shape, device=dev),
        sorted_token_ids=order.to(dev),
        expert_ids=which.to(dev),
        num_tokens_post_padded=padded.to(dev),
    )


def pack_ids(seed, m=77, experts=256, k=8):
    g, _ = _gen(seed)
    top = torch.softmax(torch.randn(m, experts, generator=g), -1).topk(k, -1)
    return [top.indices.to(I32), top.values]


def dequant(seed, bits=4, groups=1, hidden=1000, vocab=90, n=70):
    g, _ = _gen(seed)
    words = torch.randint(-(2**31), 2**31, (vocab, -(-hidden // (32 // bits))), generator=g, dtype=I32)
    return [torch.randint(0, vocab, (n,), generator=g), words, torch.rand(vocab, groups, generator=g) + 0.01]


RELU2, XENT = "linkedin_Liger-Kernel/1171/e0", "NVIDIA_TransformerEngine/1456/e0"
SINKHORN, GROUPED = "NVIDIA_TransformerEngine/2790/e2", "NVIDIA_TransformerEngine/2864/e0"
MROPE, MAMBA = "linkedin_Liger-Kernel/384/e0", "NVIDIA_TensorRT-LLM/14869/e0"
MROPE_ARGS, SECTIONS = "q k cos sin dq dk", {"mrope_section": [16, 24, 24]}
MAMBA_ARGS = "dst intermediate src_state_indices accepted_draft dst_state_indices"
LORA = dict(max_lora_rank=16, top_k_num=3, N=96, block_size_m=16, block_size_n=32, block_size_k=64, group_size_m=1)
DEQUANT = ("vllm-project_vllm/44340/e0", "ids weight_packed weight_scale")
F32_F16 = F32 + F16

NEWER = {
    "relu2": (RELU2, "x grad_output", relu2, {}, F32_F16, None, None),
    "relu2+": (RELU2, "x grad_output", [T("M", "N"), T("M", "N")], {}, F32, None, None),  # any value and size
    "xent": (XENT, "_input target", xent, {}, F32, None, None),
    "xent_smooth": (XENT, "_input target", xent, {"label_smoothing": 0.1}, F32, None, None),
    "xent+": (XENT, "_input target", lambda s: xent(s, 20.0), {}, F32, None, None),
    "sinkhorn": (
        SINKHORN, "H_res grad_out", lambda s: sinkhorn(s, True), {"n": 4, "iters": 20, "recompute": True}, F32, None, sinkhorn_reference),
    "sinkhorn+": (  # any gradient
        SINKHORN, "H_res grad_out", sinkhorn, {"n": 4, "iters": 20, "recompute": True}, F32, None, sinkhorn_reference),
    "sinkhorn_kept+": (  # the same, with every step kept instead of computed again
        SINKHORN, "H_res grad_out", sinkhorn, {"n": 4, "iters": 20, "recompute": False}, F32, None, sinkhorn_reference),
    "grouped_bias": (GROUPED, "dy scales bias offsets", grouped_bias, {}, F32_F16, grouped_bias_args, grouped_bias_reference),
    "grouped_bias+": (
        GROUPED, "dy scales bias offsets", lambda s: grouped_bias(s, True), {}, F32_F16, grouped_bias_args, grouped_bias_reference),
    "mrope": (MROPE, MROPE_ARGS, mrope, SECTIONS, F32_F16, mrope_args, None),
    "mrope+": (MROPE, MROPE_ARGS, lambda s: mrope(s, True), SECTIONS, F32, mrope_args, None),
    "mamba": (MAMBA, MAMBA_ARGS, mamba, {}, F32_F16, mamba_args, None),
    "mamba+": (MAMBA, MAMBA_ARGS, lambda s: mamba(s, True), {}, F32, mamba_args, None),  # requests in any row
    "pack_qkv": ("sgl-project_sglang/26318/e0", "q k v indices", pack_qkv, {}, F16, None, None),
    "pack_qkv+": ("sgl-project_sglang/26318/e0", "q k v indices", lambda s: pack_qkv(s, True), {}, F16, None, None),
    "unpack": ("sgl-project_sglang/26318/e1", "out_unpad indices", unpack, {"batch_size": 3, "seqlen": 50}, F16, unpack_args, None),
    "gated_norm": (
        "sgl-project_sglang/26733/e1", "x gate weight", gated_norm, {"group_size": 25, "eps": 1e-6}, F32_F16, None, gated_norm_reference),
    "gated_norm+": (  # a mean well away from 0, other group sizes
        "sgl-project_sglang/26733/e1", "x gate weight", lambda s: gated_norm(s, 50.0, hidden=600), {"group_size": 200, "eps": 1e-6}, F32,
        None, gated_norm_reference),
    "moe_lora": (
        "vllm-project_vllm/21229/e0", "hidden_states lora_a_stacked lora_b_stacked topk_ids token_lora_mapping", moe_lora, LORA, BF16,
        moe_lora_args, None),
    "pack_ids": ("vllm-project_vllm/42527/e0", "topk_ids topk_weights", pack_ids, {}, F32, None, None),
    "dequant4": (*DEQUANT, dequant, {"hidden": 1000, "num_bits": 4}, F32_F16, None, None),
    "dequant2": (*DEQUANT, lambda s: dequant(s, 2), {"hidden": 1000, "num_bits": 2}, F32, None, None),
    "dequant8_groups": (*DEQUANT, lambda s: dequant(s, 8, 5), {"hidden": 1000, "num_bits": 8}, F32, None, None),
}  # fmt: skip

BF16_ONLY = ("moe_lora", "pack_ids")
