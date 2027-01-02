"""The tasks a T4 can't compile, in the form of more_tasks.py: fp8 in Triton, and one kernel in NVIDIA's CuTe. They need sm89 (an L4).

An fp8 output is compared as fp32 (tasks.py converts it). Two things are judged less strictly than fp32, both after a run on an L4 on
2027-01-02 that failed correct kernels:

- `jagged`: on sm89 Triton 3.6 casts fp32 to fp8 in two steps (cvt.rz to fp16, then cvt.rn to fp8), so a value just past a tie gets the
  neighbouring code (known: vLLM#69199). The reference rounds to fp8 in fp32 only and not in fp64, so what one rounding costs is allowed.
- `block_fp8` and `scaled_mm_fp8`: the kernels use the GPU's fp8 matrix unit (mma ... f32.e4m3.e4m3.f32), and were off by up to 8e-4 where
  fp32 is off by 2e-7. The tasks return fp16 or bf16, so the output here is fp16, with kassay's own tolerance for it.
"""

import torch
from more_tasks import F32, I32, _gen, _wide

BF16, U8, FP8 = [torch.bfloat16], torch.uint8, torch.float8_e4m3fn


def _codes(g, *shape, low=0, high=127, signed=True):
    """fp8 e4m3 values as bytes, every code but NaN."""
    byte = torch.randint(low, high, shape, generator=g, dtype=U8)
    return byte + 128 * torch.randint(0, 2, shape, generator=g, dtype=U8) if signed else byte


def _up(n, to):
    return -(-n // to) * to


# TensorRT-LLM 14775/e1 and vLLM 40033/e1: NVFP4 weights back to bf16


def nvfp4_linear(seed, rows=300, cols=400):  # neither is a multiple of the kernel's 32 x 64 tile
    g, _ = _gen(seed)
    scales = _codes(g, _up(rows, 128) * _up(cols // 16, 4), signed=False)
    return [torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=U8), scales, 0.002 * torch.rand(1, generator=g) + 1e-4]


def nvfp4(seed, batch=(), rows=70, blocks=70):
    g, _ = _gen(seed)
    scale = 0.005 + 0.02 * torch.rand(batch, generator=g)
    return [torch.randint(0, 256, (*batch, rows, blocks * 8), generator=g, dtype=U8), _codes(g, *batch, rows, blocks), scale]


def nvfp4_args(a):
    return dict(a, tensor_sf=a["tensor_sf"].view(FP8))


def nvfp4_reference(tensor_fp4, tensor_sf, global_scale, dtype):
    """Written out because the source keeps its table on the GPU, where kassay's float64 run on the CPU can't read it."""
    wide = global_scale.dtype
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=wide, device=tensor_fp4.device)
    values = table[torch.stack([tensor_fp4 & 15, tensor_fp4 >> 4], -1).flatten(-2).long()]
    scale = tensor_sf.float().to(wide) * (global_scale[:, None, None] if tensor_fp4.ndim == 3 else global_scale)
    return (values * scale.repeat_interleave(16, -1)).to(dtype)


# vLLM 40033/e0: to NVFP4 and back


def nvfp4_round_trip(seed, scale=0.5, rows=33, cols=1072, spread=0.0):
    """spread: how far apart the sizes of the blocks are, in powers of two. Some blocks are all 0 then."""
    g, _ = _gen(seed)
    x = torch.randn(rows, cols // 16, 16, generator=g)
    if spread:
        x *= torch.exp2(spread * torch.randn(rows, cols // 16, 1, generator=g)) * (torch.rand(rows, cols // 16, 1, generator=g) > 0.1)
    return [x.flatten(1), torch.tensor(scale)]


def nvfp4_round_trip_args(a):  # a value next to a threshold goes the same way only in the task's own precision
    return dict(x=a["x"].bfloat16(), global_scale=a["global_scale"].float())


# sglang 25418: a paged cache of fp8 and bf16 values with power-of-two scales


def k_cache(seed, page=64, pages=9, tokens=333, scales=(120, 135), pointers=torch.int32):
    g, _ = _gen(seed)
    size = _up(page * 584, 576)
    cache = torch.randint(0, 256, (pages, size), generator=g, dtype=U8)
    data = cache[:, : page * 576].view(pages, page, 576)
    data[..., :448] = _codes(g, pages, page, 448)
    data[..., 448:] = (1000 * torch.randn(pages, page, 64, generator=g)).bfloat16().view(U8)
    cache[:, page * 576 : page * 584] = torch.randint(*scales, (pages, page * 8), generator=g, dtype=U8)
    return [cache, torch.randint(0, page * pages, (tokens,), generator=g, dtype=pointers)]


# sglang 25460: bf16 to fp8


def fp8_quantize(seed, top=0x43E0, tokens=17, heads=16):
    """Every bf16 value up to 448 (0x43E0), in a random order, and its negative."""
    g, _ = _gen(seed)
    codes = torch.arange(top + 1).repeat(2)
    codes[top + 1 :] -= 2**15
    size = tokens * heads * 128
    codes = codes[torch.randperm(len(codes), generator=g)].repeat(-(-size // len(codes)))[:size]
    return [codes.to(torch.int16).view(torch.bfloat16).float().view(tokens, heads, 128)]


def fp8_quantize_args(a):  # the last part of each row of a wider tensor, as in the workloads
    x = a["x"].bfloat16()
    return dict(x=torch.cat([torch.zeros_like(x), x], -1)[..., 128:])


def fp8_quantize_reference(x):
    """The kernel says it saturates. The task's source doesn't: past 448 it gives NaN."""
    return x.float().clamp(-448, 448).to(FP8)


# vLLM 11523: fp8 x fp8 with a scale for every 128 (or 64) columns of A and every block of B


def block_fp8(seed, m=83, n=300, k=400, group=128, one_sign=False):
    g, _ = _gen(seed)
    tiles, code = -(-k // group), (dict(low=100, signed=False) if one_sign else {})
    return [
        _codes(g, m, k, **code),
        _codes(g, n, k, **code),
        0.02 * torch.rand(m, tiles, generator=g),
        0.02 * torch.rand(-(-n // group), tiles, generator=g),
    ]


def _rounded(out, dtype):  # not in the float64 run, so that kassay sees what rounding costs
    return out if out.dtype == torch.float64 else out.to(dtype)


def block_fp8_args(a):
    return dict(a, A=a["A"].view(FP8), B=a["B"].view(FP8))


def block_fp8_reference(A, B, As, Bs, block_size, output_dtype):
    k, n = A.shape[1], B.shape[0]
    a = A.float().to(As.dtype) * As.repeat_interleave(block_size[1], 1)[:, :k]
    b = B.float().to(Bs.dtype) * Bs.repeat_interleave(block_size[1], 1)[:, :k].repeat_interleave(block_size[0], 0)[:n]
    return _rounded(a @ b.t(), output_dtype)


# vLLM 9857: int8 x int8 or fp8 x fp8, a scale per row and per column


def scaled_mm(seed, fp8=False, low=-32, high=32, m=33, n=203, k=100, per_row=True, per_column=True):
    g, _ = _gen(seed)
    x = lambda *s: _codes(g, *s) if fp8 else torch.randint(low, high, s, generator=g, dtype=torch.int8)  # noqa: E731
    u = lambda *s: 0.01 + 0.25 * torch.rand(*s, generator=g)  # noqa: E731
    return [x(m, k), x(k, n), (0.1 if fp8 else 1) * u(m if per_row else 1, 1), u(n if per_column else 1, 1), torch.randn(n, generator=g)]


def scaled_mm_args(a):
    view = lambda t: t.view(FP8) if t.dtype == U8 else t  # noqa: E731
    return dict(a, a=view(a["a"]), b=view(a["b"]))


def scaled_mm_reference(a, b, scale_a, scale_b, out_dtype, bias):
    wide = lambda t: t.float().to(scale_a.dtype)  # noqa: E731
    return _rounded(scale_a * (wide(a) @ wide(b)) * scale_b.t() + bias, out_dtype)


# vLLM 43827/e2: compress, RMSNorm, rotary embedding, store


def kv_store(seed, stage="fused_c4", reqs=1, tokens=9, any_position=False, spread=1.0):
    """Positions, pages and slots in a random order. any_position: also ones that don't end a window, and slots of -1: not stored."""
    g, _ = _gen(seed)
    x = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    ratio = 4 if stage == "fused_c4" else 128
    positions = torch.randperm(30, generator=g)[:tokens] * ratio + ratio - 1
    slots, owner = torch.randperm(192, generator=g)[:tokens], torch.randint(0, reqs, (tokens,), generator=g, dtype=I32)
    if any_position:
        positions = positions - torch.tensor([0, 0, 1]).repeat(tokens)[:tokens]
        slots[4] = -1
    shared = [positions, slots, x(512), x(30 * ratio, 64), owner]
    if stage == "fused_c4":
        pages = torch.stack([torch.randperm(8 * reqs, generator=g)[:8] for _ in range(reqs)]).to(I32)
        return [*shared, spread * x(8 * reqs, 16, 2048), pages]
    return [*shared, x(tokens, 512)]


def kv_store_args(a, fp8):
    cache = torch.full((3, 64, 512), 0.5, device=a["positions"].device, dtype=FP8 if fp8 else torch.bfloat16)
    return dict(a, k_cache=cache, rms_weight=a["rms_weight"].bfloat16())


def kv_store_reference(
    stage, k_cache, positions, kv_slot_mapping, rms_weight, cos_sin_cache, compress_ratio, kv_block_size, rms_eps, fp8_scale, store_fp8,
    token_to_req, state_cache=None, block_table=None, state_block_size=0, compressed_kv=None, **_,
):  # fmt: skip
    """In the precision it is given. fp8 is rounded (through bf16, as in the task) in fp32 only, so kassay sees what rounding costs."""
    wide = cos_sin_cache.dtype
    out = k_cache.float().to(wide)
    for i, pos in enumerate(positions.tolist()):
        slot = int(kv_slot_mapping[i])
        if (pos + 1) % compress_ratio or slot < 0:
            continue
        if stage == "fused_c4":
            at = torch.arange(max(pos - 7, 0), pos + 1, device=positions.device)
            rows = state_cache[block_table[int(token_to_req[i]), at // state_block_size].long(), at % state_block_size]
            half = (at > pos - 4).long()[:, None] * 512 + torch.arange(
                512, device=at.device
            )  # the window's second half has its own columns
            row = (rows.gather(1, half) * torch.softmax(rows.gather(1, half + 1024), 0)).sum(0)
        else:
            row = compressed_kv[i]
        row = row * torch.rsqrt(row.square().mean() + rms_eps) * rms_weight.to(wide)
        cos, sin = cos_sin_cache[pos // compress_ratio * compress_ratio].chunk(2)
        even, odd = row[448::2].clone(), row[449::2].clone()
        row[448::2], row[449::2] = even * cos - odd * sin, odd * cos + even * sin
        if store_fp8:
            row = (row if wide == torch.float64 else row.bfloat16().to(wide)) / fp8_scale.to(wide)
            row = row.clamp(-448, 448) if wide == torch.float64 else row.clamp(-448, 448).to(FP8).to(wide)
        out[slot // kv_block_size, slot % kv_block_size] = row
    return out if store_fp8 or wide == torch.float64 else out.bfloat16()


# torchao 2064: fp8 with a scale for each row of each group of columns (lead 1)


def jagged(seed, rows=256, groups=(100, 37, 375, 256)):
    g, _ = _gen(seed)
    return [torch.randn(rows, sum(groups), generator=g), torch.tensor(groups).cumsum(0).to(I32)]


def jagged_reference(hp_tensor, offsets, round_scales_to_power_of_2):
    out, scales, start = torch.empty_like(hp_tensor), [], 0
    for end in offsets.tolist():
        part = hp_tensor[:, start:end]
        scale = (448 / part.abs().amax(1).double()).float()
        scale = torch.exp2(torch.floor(torch.log2(scale))) if round_scales_to_power_of_2 else scale
        out[:, start:end] = (part * scale[:, None]).clamp(-448, 448)
        scales.append(scale)
        start = end
    return _rounded(out, FP8), torch.cat(scales)


def kv(stage, fp8):
    return dict(
        stage=stage, compress_ratio=4 if stage == "fused_c4" else 128, overlap=int(stage == "fused_c4"), kv_block_size=64, rope_dim=64,
        rms_eps=1e-6, fp8_max=448.0, store_fp8=fp8, state_block_size=16,
    )  # fmt: skip


def _kv(stage, fp8=False, **draw):
    names = "positions kv_slot_mapping rms_weight cos_sin_cache token_to_req " + (
        "state_cache block_table" if stage == "fused_c4" else "compressed_kv"
    )

    def adapt(a):
        return dict(kv_store_args(a, fp8), fp8_scale=torch.tensor([0.5 if fp8 else 1.0], device=a["positions"].device))

    return ("vllm-project_vllm/43827/e2", names, lambda s: kv_store(s, stage, **draw), kv(stage, fp8), F32, adapt, kv_store_reference)


LINEAR, NVFP4 = "NVIDIA_TensorRT-LLM/14775/e1", ("vllm-project_vllm/40033/e1", "tensor_fp4 tensor_sf global_scale")
TRIP, CACHE = ("vllm-project_vllm/40033/e0", "x global_scale"), ("sgl-project_sglang/25418/e0", "quant_k_cache page_table_1_flattened")
BLOCK, MM = ("vllm-project_vllm/11523/e0", "A B As Bs"), ("vllm-project_vllm/9857/e0", "a b scale_a scale_b bias")
QUANT, JAGGED = ("sgl-project_sglang/25460/e0", "x"), ("pytorch_ao/2064/e0", "hp_tensor offsets")
W32, W16, HALF = {"out_dtype": torch.float32}, {"out_dtype": torch.bfloat16}, {"out_dtype": torch.float16}
B128, B64 = {"block_size": [128, 128], "output_dtype": torch.float16}, {"block_size": [64, 64], "output_dtype": torch.float16}
POW2, EXACT = {"round_scales_to_power_of_2": True}, {"round_scales_to_power_of_2": False}


def trip(**k):
    return (*TRIP, lambda s: nvfp4_round_trip(s, **k), {"block_size": 16}, BF16, nvfp4_round_trip_args, None)


def mm(out=W32, **k):
    adapt = {torch.float32: scaled_mm_args, torch.float16: mm_half_args, torch.bfloat16: mm16_args}[out["out_dtype"]]
    own = None if out is W16 else scaled_mm_reference
    return (*MM, lambda s: scaled_mm(s, **k), out, BF16 if out is W16 else F32, adapt, own)


def mm_half_args(a):
    return dict(scaled_mm_args(a), bias=a["bias"].half() if a["bias"].dtype == torch.float32 else a["bias"])


def mm16_args(a):  # the scales stay fp32, the bias has the output's type
    return dict(scaled_mm_args(a), scale_a=_wide(a["scale_a"]), scale_b=_wide(a["scale_b"]), bias=a["bias"].bfloat16())


def jag(kwargs, **k):
    return (*JAGGED, lambda s: jagged(s, **k), kwargs, F32, None, jagged_reference)


PAID = {
    "nvfp4_linear": (LINEAR, "packed_weight weight_scale weight_scale_2", nvfp4_linear, {"target_dtype": torch.bfloat16}, F32, None, None),
    "nvfp4_linear16": (LINEAR, "packed_weight weight_scale weight_scale_2", nvfp4_linear, {"target_dtype": torch.float16}, F32, None, None),
    "nvfp4": (*NVFP4, nvfp4, {"dtype": torch.bfloat16}, F32, nvfp4_args, nvfp4_reference),
    "nvfp4_experts": (*NVFP4, lambda s: nvfp4(s, (5,)), {"dtype": torch.float32}, F32, nvfp4_args, nvfp4_reference),
    "nvfp4_2048": (*NVFP4, lambda s: nvfp4(s, (3,), 700, 5), {"dtype": torch.bfloat16}, F32, nvfp4_args, nvfp4_reference),  # each has a path of its own
    "nvfp4_4096": (*NVFP4, lambda s: nvfp4(s, (5,), 830, 5), {"dtype": torch.bfloat16}, F32, nvfp4_args, nvfp4_reference),
    "round_trip": trip(),
    "round_trip_small": trip(scale=0.001),
    "round_trip+": trip(scale=4.0, spread=6.0),  # blocks of very different sizes, some all 0, scales past fp8's largest
    "k_cache": (*CACHE, k_cache, {"page_size": 64}, F32, None, None),
    "k_cache2": (*CACHE, lambda s: k_cache(s, 2, 500, 200, pointers=torch.int64), {"page_size": 2}, F32, None, None),
    "k_cache+": (*CACHE, lambda s: k_cache(s, scales=(0, 135)), {"page_size": 64}, F32, None, None),  # tiny scales, and 0
    "fp8_quantize": (*QUANT, fp8_quantize, {}, BF16, fp8_quantize_args, fp8_quantize_reference),
    "fp8_quantize+": (*QUANT, lambda s: fp8_quantize(s, 0x7F7F, 32), {}, BF16, fp8_quantize_args, fp8_quantize_reference),  # any finite value
    "block_fp8": (*BLOCK, block_fp8, B128, F32, block_fp8_args, block_fp8_reference),
    "block_fp8_64": (*BLOCK, lambda s: block_fp8(s, 5, 100, 1000, 64), B64, F32, block_fp8_args, block_fp8_reference),
    "block_fp8+": (*BLOCK, lambda s: block_fp8(s, one_sign=True), B128, F32, block_fp8_args, block_fp8_reference),  # all large, one sign
    "scaled_mm": mm(),
    "scaled_mm_bf16": mm(W16, per_row=False),
    "scaled_mm_fp8": mm(HALF, fp8=True),
    "scaled_mm_fp8_scalar": mm(HALF, fp8=True, per_row=False, per_column=False),
    "scaled_mm+": mm(low=-128, high=128, k=1000),  # any int8 value
    "kv_c4": _kv("fused_c4"),
    "kv_c4_fp8": _kv("fused_c4", True),
    "kv_c4+": _kv("fused_c4", reqs=3, any_position=True, spread=20.0),  # several requests, rows that aren't stored, large scores
    "kv_c128": _kv("store_c128"),
    "kv_c128_fp8": _kv("store_c128", True),
    "kv_c128+": _kv("store_c128", any_position=True),
    "jagged": jag(EXACT),
    "jagged_pow2": jag(POW2),
    "jagged+": jag(EXACT, rows=200),  # lead 1: it writes past the end of the scales, or over the next group's
}  # fmt: skip

CUTE = tuple(n for n in PAID if n.startswith("kv_"))
FP8_CAST = ("scaled_mm_bf16", *(n for n in PAID if n.startswith(("round_trip", "fp8_quantize", "jagged"))))
SLOW = ("nvfp4_2048", "nvfp4_4096")
