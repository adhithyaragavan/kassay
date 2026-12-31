"""The CUDA C++ tasks marked for newer GPUs that build for a T4, in the form of more_tasks.py. They need nvcc (cuda_home.sh).

The exception is awq_marlin4 and awq_marlin8, whose kernel uses cp.async: sm80 and later only.
"""

import torch
from more_tasks import F16, F32, I32, RMS, _gen, _lengths, _ptr, _wide

BF16, U8 = [torch.bfloat16], torch.uint8


def _apart(g, rows, n, step, middle=0.0):
    """Rows of n different values, `step` apart and in a random order: a top-k without ties, in fp16 too."""
    return (torch.stack([torch.randperm(n, generator=g) for _ in range(rows)]) - n // 2) * step + middle


def _x(g):
    return lambda *s: torch.randn(*s, generator=g)


def route(seed, middle=0.0, tokens=300, experts=67):
    """In the workloads the logits are 0, 1, 2, ... in a random order. Here half of them are negative, or all of them."""
    return [_apart(_gen(seed)[0], tokens, experts, 0.125, middle)]


def route_reference(router_logits, top_k):
    top = _wide(router_logits).topk(top_k, -1)
    return top.indices.to(I32), torch.softmax(top.values, -1)


def route2_reference(router_logits, top_k):  # this one takes the softmax over all the experts, then the largest
    top = torch.softmax(_wide(router_logits), -1).topk(top_k, -1)
    return top.indices.to(I32), top.values


def top_sigmoid(seed, middle=0.0, tokens=33, experts=64):
    g, _ = _gen(seed)
    return [torch.zeros(tokens, 8), _apart(g, tokens, experts, 0.0625, middle)]


def top_sigmoid_reference(hidden_states, gating_output, topk, renormalize):
    top = _wide(gating_output).topk(topk, -1)
    weights, tokens = torch.sigmoid(top.values), len(gating_output)
    if renormalize:
        weights = weights / weights.sum(-1, keepdim=True)
    at = torch.arange(topk, dtype=I32) * tokens + torch.arange(tokens, dtype=I32)[:, None]
    return weights, top.indices.to(I32), at.to(gating_output.device)


def fp4_scale(seed, b=2, rows=60, n=1280):
    g, r = _gen(seed)
    counts = torch.tensor(_lengths(r, b // 2, rows, 20), dtype=I32)
    return [_x(g)(b, rows, n) * torch.rand(b, rows, 1, generator=g), counts]


def fp4_scale_reference(input_tensor, tokens_per_batch, real_token_num):
    return (448 * 6) / _wide(input_tensor).abs().amax(-1, keepdim=True)[:, :real_token_num]


def helix(seed, spread=1.0, ranks=5, tokens=9, heads=3, rank=64):
    """spread: how far apart the ranks' largest logits are. The workloads' are all just below 1."""
    g, _ = _gen(seed)
    stats = torch.stack([spread * _x(g)(ranks, tokens, heads), 1 + 60 * torch.rand(ranks, tokens, heads, generator=g)], -1)
    return [2 * torch.rand(ranks, tokens, heads * rank, generator=g) - 1, stats]


def helix_args(a):  # the statistics are fp32 in the task
    return dict(a, gathered_stats=_wide(a["gathered_stats"]))


def helix_reference(gathered_o, gathered_stats, kv_lora_rank):
    top, total = _wide(gathered_stats).unbind(-1)
    share = total * torch.exp(top - top.amax(0))
    out = _wide(gathered_o).unflatten(-1, (-1, kv_lora_rank)) * (share / share.sum(0))[..., None]
    return out.sum(0).flatten(1).to(gathered_o.dtype)


def helix2_args(a):  # the same, with the ranks third
    o = a["gathered_o"]
    ranks, tokens, heads = a["gathered_stats"].shape[:3]
    return dict(
        gathered_o=o.view(ranks, tokens, heads, -1).permute(1, 2, 0, 3).contiguous(),
        gathered_stats=_wide(a["gathered_stats"]).permute(1, 2, 0, 3).contiguous(),
    )


def helix2_reference(gathered_o, gathered_stats, scale, cp_dim):
    o, stats = gathered_o.permute(2, 0, 1, 3), gathered_stats.permute(2, 0, 1, 3)
    return helix_reference(_wide(o).flatten(2) * scale, stats, o.shape[-1]).to(gathered_o.dtype)


def index_cache(seed, blocks=20, block=16, tokens=150):
    """Tokens in any slot (in the workloads they fill the blocks in order), and a cache with bytes in it already."""
    g, _ = _gen(seed)
    byte = lambda *s: torch.randint(0, 256, s, generator=g, dtype=U8)  # noqa: E731
    slot = torch.randperm(blocks * block, generator=g)[:tokens]
    start, inside = slot // block * block * 132, slot % block
    return [byte(tokens, 128), byte(tokens, 4), byte(blocks, block, 1, 132), start + inside * 128, start + block * 128 + inside * 4]


def index_cache_args(a):  # one layer of a pool that holds three
    cache = a["k_cache"]
    pool = torch.zeros(len(cache), 3, cache[0].numel(), dtype=U8, device=cache.device)
    return dict(a, k_cache=pool[:, 1].view(cache.shape).copy_(cache))


H, W, START, LENGTH = 272, 200, 777, 40001


def shard(seed):
    return [2 * torch.rand(LENGTH, generator=_gen(seed)[0]) - 1]


def fp8_cast(seed, top=448.0):
    g, _ = _gen(seed)
    return [*shard(seed), top * (0.3 + 0.7 * torch.rand(3, 4, generator=g))]


def fp8_cast_args(a):
    return dict(a, output_buffer=torch.zeros(H * W, dtype=U8, device=a["scale"].device))


def fp8_cast_reference(master_weight, output_buffer, scale, h, w, start_offset, e5m2):
    """The product in fp32, as the task has it: the answer is a code, so in a higher precision it could be another one."""
    at = torch.arange(start_offset, start_offset + master_weight.numel(), device=scale.device)
    scaled = master_weight.float() * scale.float()[at // w // 128, at % w // 128]
    return scaled.to(torch.float8_e5m2 if e5m2 else torch.float8_e4m3fn).view(U8)


def amax_args(a):  # a view into a longer buffer, as in the task. The largest of fp32 values is exact, so fp32 will do for the reference
    weight = a["master_weight"].float()
    return dict(master_weight=weight, amax=torch.zeros(3, 4, dtype=torch.float32, device=weight.device)[:, :2])


def split_qkv_args(a):
    return dict(zip(("query_layer", "key_layer", "value_layer"), a["mixed"].split(128, -1)))


def rmsnorm_args(a):  # only read for an fp8 output, but it has to be a tensor
    return dict(a, scale=torch.ones(1, device=a["x"].device))


def rmsnorm_reference(x, gamma, eps, out_dtype, scale):
    v = _wide(x)
    rsigma = torch.rsqrt(v.square().mean(-1) + eps)
    return (v * rsigma[:, None] * _wide(gamma)).to(x.dtype), rsigma


def layernorm(seed, mean=0.0, rows=33, hidden=1000):
    x = _x(_gen(seed)[0])
    return [x(rows, hidden) + mean, x(hidden), x(hidden)]


def layernorm_args(a):
    return dict(a, gemma=_wide(a["gemma"]), beta=_wide(a["beta"]))


def layernorm_reference(input, gemma, beta, eps):
    return torch.nn.functional.layer_norm(_wide(input), input.shape[-1:], gemma, beta, eps).to(input.dtype)


def fp4_cache(seed, rows=33, width=96):
    g, _ = _gen(seed)
    u8 = lambda lo, hi, *s: torch.randint(lo, hi, s, generator=g, dtype=U8)  # noqa: E731
    return [u8(0, 256, rows, width // 2), u8(1, 120, rows, width // 16), 0.01 + 2 * torch.rand(1, generator=g)]


def _pointers(weights, experts):  # the first expert of each slice, then one expert's bytes further each time
    step = torch.arange(experts, device=weights[0].device)
    return torch.stack([w.data_ptr() + step * w.stride(1) * w.element_size() for w in weights])


def shrink(seed, tokens=9, k=4, experts=8, loras=3, rank=16, hidden=768):
    """Pairs in expert order, as the names say. In the workloads they are in token order."""
    g, _ = _gen(seed)
    x, pick = _x(g), lambda lo, hi, n: torch.randint(lo, hi, (n,), generator=g)  # noqa: E731
    order = torch.randperm(tokens * k, generator=g) // k
    return [x(tokens, hidden), 0.1 * x(2, loras, experts, rank, hidden), order, pick(0, experts, tokens * k), pick(-1, loras, tokens)]


def shrink_args(a):
    weights = list(a["lora_a_weights"])
    return dict(a, lora_a_weights=weights, w_ptr=_pointers(weights, 8), lora_stride=weights[0].stride(0))


def shrink_reference(x, lora_a_weights, sorted_token_ids, expert_ids, lora_indices, **_):
    lora = lora_indices[sorted_token_ids]
    out = [torch.einsum("ph,prh->pr", _wide(x)[sorted_token_ids], _wide(w)[lora, expert_ids]) for w in lora_a_weights]
    return (torch.stack(out) * (lora >= 0)[:, None]).to(x.dtype)


def expand(seed, tokens=9, k=4, experts=8, loras=3, rank=16, hidden=768):
    g, _ = _gen(seed)
    x, pick = _x(g), lambda lo, hi, n: torch.randint(lo, hi, (n,), generator=g)  # noqa: E731
    order = torch.randperm(tokens * k, generator=g) // k
    weights = torch.rand(tokens * k, generator=g)
    return [
        x(2, tokens * k, rank),
        x(2, loras, experts, hidden, rank),
        order,
        pick(0, experts, tokens * k),
        weights,
        pick(-1, loras, tokens),
    ]


def expand_args(a):
    weights = list(a["lora_b_weights"])
    return dict(
        a,
        lora_b_weights=weights,
        topk_weights=_wide(a["topk_weights"]),
        slice_start_loc=torch.tensor([0, 768], device=weights[0].device),
        w_ptr=_pointers(weights, 8),
        lora_stride=weights[0].stride(0),
    )


def expand_reference(shrink_out, lora_b_weights, sorted_token_ids, expert_ids, topk_weights, lora_indices, num_tokens, **_):
    lora = lora_indices[sorted_token_ids]
    parts = [torch.einsum("pr,phr->ph", _wide(s), _wide(w)[lora, expert_ids]) for s, w in zip(shrink_out, lora_b_weights)]
    parts = torch.cat(parts, -1) * (_wide(topk_weights) * (lora >= 0))[:, None]
    return torch.zeros(num_tokens, parts.shape[1], dtype=parts.dtype, device=parts.device).index_add_(0, sorted_token_ids, parts)


def mhc_post(seed, tokens=33, hidden=1000):
    x = _x(_gen(seed)[0])
    return [x(tokens, hidden), x(tokens, 4, hidden), x(tokens, 4), x(tokens, 4, 4)]


def mhc_post_args(a):
    return dict(a, post_layer_mix=_wide(a["post_layer_mix"]), comb_res_mix=_wide(a["comb_res_mix"]))


def mhc_post_reference(x, residual, post_layer_mix, comb_res_mix):
    mixed = torch.einsum("tij,tih->tjh", comb_res_mix, _wide(residual))
    return (_wide(x)[:, None] * post_layer_mix[..., None] + mixed).to(x.dtype)


def mhc_pre(seed, splits=1, tokens=33, hidden=1000):
    """The mixes are of order 1 here. In the workloads they are of order 0.1, where every weight is about the same."""
    g, _ = _gen(seed)
    x, s = _x(g), (splits, tokens) if splits > 1 else (tokens,)
    return [x(*s, 24), (0.1 + torch.rand(*s, generator=g)) * 4 * hidden / splits, x(tokens, 4, hidden), x(3), x(24)]


def mhc_pre_args(a):
    return {k: v if k == "residual" else _wide(v) for k, v in a.items()}


def mhc_pre_reference(
    dot_mix, sqrsum, residual, mhc_scale, mhc_base, k, num_splits, rms_eps, mhc_pre_eps, mhc_sinkhorn_eps, mhc_post_mult_value, sinkhorn_repeat
):  # fmt: skip
    if num_splits > 1:
        dot_mix, sqrsum = dot_mix.sum(0), sqrsum.sum(0)
    mixes = dot_mix * torch.rsqrt(sqrsum[:, None] / k + rms_eps)
    pre, post, comb = (mixes * mhc_scale.repeat_interleave(torch.tensor([4, 4, 16], device=mixes.device)) + mhc_base).split([4, 4, 16], -1)
    eps, c = mhc_sinkhorn_eps, torch.softmax(comb.unflatten(-1, (4, 4)), -1) + mhc_sinkhorn_eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_repeat - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    layer_input = ((torch.sigmoid(pre) + mhc_pre_eps)[..., None] * _wide(residual)).sum(1).to(residual.dtype)
    return (torch.sigmoid(post) * mhc_post_mult_value)[..., None], c, layer_input


def tinygemm(seed, tiles=5, wide=3, inner=4):
    return [torch.randint(-(2**31), 2**31, (tiles, wide, 32, inner // 2), generator=_gen(seed)[0], dtype=I32)]


def store_cache(seed, tokens=77, width=98, slots=500):
    g, _ = _gen(seed)
    return [*(_x(g)(n, width) for n in (tokens, tokens, slots, slots)), torch.randperm(slots, generator=g)[:tokens]]


def store_cache_args(a):
    return dict(a, k_cache=a["k_cache"].clone(), v_cache=a["v_cache"].clone())


def store_cache_reference(k, v, k_cache, v_cache, indices):  # the source makes a CUDA stream when it is imported
    return k_cache.index_copy(0, indices, k), v_cache.index_copy(0, indices, v)


def lora(seed, n_in, n_out, b=9, loras=4, layers=3):
    """y holds random values. In the workloads of the first one it is 0, and there is one layer."""
    g, _ = _gen(seed)
    x = _x(g)
    return [x(b, n_out), x(b, n_in), x(loras, layers, n_out, n_in), torch.randint(0, loras, (b,), generator=g)]


def lora_reference(y, x, w_t_all, indicies, layer_idx, scale):
    return (_wide(y) + scale * torch.einsum("bi,boi->bo", _wide(x), _wide(w_t_all)[indicies, layer_idx])).to(y.dtype)


def poly(seed, hidden=1000):
    x = _x(_gen(seed)[0])
    return [x(3, 11, hidden), x(3), x(1)]


def poly_reference(x, weight, bias, eps):
    v, w = _wide(x), _wide(weight)
    norm = lambda t: t / torch.sqrt(t.square().mean(-1, keepdim=True) + eps)  # noqa: E731
    return (w[0] * norm(v**3) + w[1] * norm(v**2) + w[2] * norm(v) + _wide(bias)).to(x.dtype)


def mla_gather(seed, blocks=40, block=64, b=4):
    g, r = _gen(seed)
    lens = _lengths(r, b // 2, 300)
    codes = torch.randint(0, 127, (blocks, block, 512), generator=g, dtype=U8) + 128 * torch.randint(
        0, 2, (blocks, block, 512), generator=g, dtype=U8
    )
    scales, tail = 0.001 + torch.rand(blocks, block, 4, generator=g), _x(g)(blocks, block, 64).bfloat16()
    table = torch.stack([torch.randperm(blocks, generator=g)[:5] for _ in range(b)]).to(I32)
    return [torch.cat([codes, scales.view(U8), tail.view(U8)], -1), table, torch.tensor(lens, dtype=I32), _ptr(lens)[:-1].clone()]


def mla_gather_args(a):
    return dict(a, dst=torch.zeros(int(a["seq_lens"].sum()), 576, dtype=torch.bfloat16, device=a["seq_lens"].device))


def paged_store(seed, tokens=42, heads=5, dim=112, block=16, blocks=30):
    g, _ = _gen(seed)
    x = _x(g)
    return [x(tokens, 3, heads, dim), x(blocks, 2, block, heads, dim), torch.randperm(block * blocks, generator=g)[:tokens]]


def paged_store_args(a):
    cache = a["cache"].clone()
    return dict(key=a["qkv"][:, 1], value=a["qkv"][:, 2], k_cache=cache[:, 0], v_cache=cache[:, 1], slot_mapping=a["slot_mapping"])


def awq_pack(seed, bits, rows=128, cols=192):
    return [torch.randint(-(2**31), 2**31, (rows, cols * bits // 32), generator=_gen(seed)[0], dtype=I32)]


ROUTE, ROUTE2 = "NVIDIA_TensorRT-LLM/4955/e0", "NVIDIA_TensorRT-LLM/6818/e0"
CAST = ("NVIDIA_TransformerEngine/1641/e2", "master_weight scale")
SHARD = {"h": H, "w": W, "start_offset": START}
HELIX, HELIX2, STATS = "NVIDIA_TensorRT-LLM/8104/e0", "NVIDIA_TensorRT-LLM/9924/e0", "gathered_o gathered_stats"
LN = ("flashinfer-ai_flashinfer/1926/e0", "input gemma beta")
MOE = "sorted_token_ids expert_ids"
PRE = ("flashinfer-ai_flashinfer/3285/e1", "dot_mix sqrsum residual mhc_scale mhc_base")
PRE_ARGS = dict(rms_eps=1e-6, mhc_pre_eps=1e-6, mhc_sinkhorn_eps=1e-6, mhc_post_mult_value=1.0, sinkhorn_repeat=20, k=4000)
LORA, TOP = "y x w_t_all indicies", ("vllm-project_vllm/31246/e0", "hidden_states gating_output")
AWQ = ("vllm-project_vllm/6612/e1", "b_q_weight")

NEWER_CUDA = {
    "route": (ROUTE, "router_logits", route, {"top_k": 8}, F32 + F16, None, route_reference),
    "route+": (ROUTE, "router_logits", lambda s: route(s, -30.0), {"top_k": 2}, F32 + F16, None, route_reference),
    "route2": (ROUTE2, "router_logits", route, {"top_k": 8}, F32 + F16, None, route2_reference),
    "route2+": (ROUTE2, "router_logits", lambda s: route(s, -30.0), {"top_k": 2}, F32 + F16, None, route2_reference),
    "top_sigmoid": (*TOP, top_sigmoid, {"topk": 4, "renormalize": True}, F32 + F16, None, top_sigmoid_reference),
    "top_sigmoid+": (  # logits around -8; not a power of two
        *TOP, lambda s: top_sigmoid(s, -8.0, experts=60), {"topk": 4, "renormalize": True}, F32, None, top_sigmoid_reference),
    "fp4_scale": (
        "NVIDIA_TensorRT-LLM/7126/e0", "input_tensor tokens_per_batch", fp4_scale, {"real_token_num": 20}, F16, None, fp4_scale_reference),
    "helix": (HELIX, STATS, helix, {"kv_lora_rank": 64}, F16, helix_args, helix_reference),
    "helix+": (HELIX, STATS, lambda s: helix(s, 20.0), {"kv_lora_rank": 64}, F16, helix_args, helix_reference),
    "helix2": (HELIX2, STATS, helix, {"scale": 0.5, "cp_dim": 2}, F16, helix2_args, helix2_reference),
    "helix2+": (HELIX2, STATS, lambda s: helix(s, 20.0), {"scale": 0.5, "cp_dim": 2}, F16, helix2_args, helix2_reference),
    "index_cache": (
        "NVIDIA_TensorRT-LLM/8960/e0", "k_fp8_bytes k_scale_bytes k_cache slot_mapping_fp8 slot_mapping_scale", index_cache, {}, F32,
        index_cache_args, None),
    "fp8_cast": (*CAST, fp8_cast, {**SHARD, "e5m2": False}, F32, fp8_cast_args, fp8_cast_reference),
    "fp8_cast_e5m2": (*CAST, lambda s: fp8_cast(s, 57344.0), {**SHARD, "e5m2": True}, F32, fp8_cast_args, fp8_cast_reference),
    "block_amax": ("NVIDIA_TransformerEngine/1641/e3", "master_weight", shard, {**SHARD, "block_len": 128}, F32, amax_args, None),
    "split_qkv": (
        "NVIDIA_TransformerEngine/166/e0", "mixed", lambda s: [_x(_gen(s)[0])(50, 3, 5, 384)], {}, F16, split_qkv_args, None),
    "rmsnorm": (
        "NVIDIA_TransformerEngine/45/e0", "x gamma", [RMS[0], RMS[3]], {"eps": 1e-5, "out_dtype": "float32"}, F32, rmsnorm_args,
        rmsnorm_reference),
    "rmsnorm_fp16": (
        "NVIDIA_TransformerEngine/45/e0", "x gamma", [RMS[0], RMS[3]], {"eps": 1e-5, "out_dtype": "float16"}, F16, rmsnorm_args,
        rmsnorm_reference),
    "layernorm": (*LN, layernorm, {"eps": 1e-6}, BF16, layernorm_args, layernorm_reference),
    "layernorm+": (*LN, lambda s: layernorm(s, 50.0), {"eps": 1e-6}, BF16, layernorm_args, layernorm_reference),  # a mean of 50
    "fp4_cache": (
        "flashinfer-ai_flashinfer/2757/e0", "fp4_data block_scales global_scale", fp4_cache, {"output_dtype": torch.float16}, F32, None, None),
    "shrink": (
        "flashinfer-ai_flashinfer/3249/e0", f"x lora_a_weights {MOE} lora_indices", shrink, {"num_experts": 8, "rank": 16}, F16, shrink_args,
        shrink_reference),
    "expand": (
        "flashinfer-ai_flashinfer/3249/e1", f"shrink_out lora_b_weights {MOE} topk_weights lora_indices", expand, {"num_tokens": 9}, F16,
        expand_args, expand_reference),
    "mhc_post": (
        "flashinfer-ai_flashinfer/3285/e0", "x residual post_layer_mix comb_res_mix", mhc_post, {}, BF16, mhc_post_args, mhc_post_reference),
    "mhc_post4096": (  # a size it has a path of its own for
        "flashinfer-ai_flashinfer/3285/e0", "x residual post_layer_mix comb_res_mix", lambda s: mhc_post(s, hidden=4096), {}, BF16,
        mhc_post_args, mhc_post_reference),
    "mhc_pre": (*PRE, mhc_pre, {**PRE_ARGS, "num_splits": 1}, BF16, mhc_pre_args, mhc_pre_reference),
    "mhc_pre_split": (*PRE, lambda s: mhc_pre(s, 4), {**PRE_ARGS, "num_splits": 4}, BF16, mhc_pre_args, mhc_pre_reference),
    "tinygemm": ("pytorch_ao/415/e1", "packed_w", tinygemm, {"inner_k_tiles": 4}, F32, None, None),
    "store_cache": (
        "sgl-project_sglang/16273/e0", "k v k_cache v_cache indices", store_cache, {}, F16, store_cache_args, store_cache_reference),
    "store_cache256": (
        "sgl-project_sglang/16273/e0", "k v k_cache v_cache indices", lambda s: store_cache(s, width=256), {}, F16, store_cache_args,
        store_cache_reference),
    "lora_down": (
        "vllm-project_vllm/1804/e0", LORA, lambda s: lora(s, 4096, 8), {"layer_idx": 1, "scale": 0.5}, F16,
        lambda a: dict(a, y=_wide(a["y"]).clone()), lora_reference),
    "lora_up": (
        "vllm-project_vllm/1804/e1", LORA, lambda s: lora(s, 8, 1024), {"layer_idx": 1, "scale": 0.5}, F16,
        lambda a: dict(a, y=a["y"].clone(), x=_wide(a["x"])), lora_reference),
    "poly": ("vllm-project_vllm/23414/e0", "x weight bias", poly, {"eps": 1e-6}, F32 + F16, None, poly_reference),
    "poly_odd": ("vllm-project_vllm/23414/e0", "x weight bias", lambda s: poly(s, 1003), {"eps": 1e-6}, F16, None, poly_reference),
    "mla_gather": (
        "vllm-project_vllm/27532/e0", "src_cache block_table seq_lens workspace_starts", mla_gather, {"batch_size": 4}, F32, mla_gather_args,
        None),
    "paged_store": ("vllm-project_vllm/4353/e0", "qkv cache slot_mapping", paged_store, {}, F32 + F16, paged_store_args, None),
    "awq_marlin4": (*AWQ, lambda s: awq_pack(s, 4), {"size_k": 128, "size_n": 192, "num_bits": 4}, F32, None, None),
    "awq_marlin8": (*AWQ, lambda s: awq_pack(s, 8), {"size_k": 128, "size_n": 192, "num_bits": 8}, F32, None, None),
}  # fmt: skip

SM80 = ("awq_marlin4", "awq_marlin8")
