"""SWE-kernel-bench's own target kernels on inputs its workloads don't have. No kassay in here.

    git clone https://github.com/IBM/SWE-kernel-bench && git -C SWE-kernel-bench checkout e6b2c74
    python leads.py SWE-kernel-bench                      # on an NVIDIA GPU
    TRITON_INTERPRET=1 python leads.py SWE-kernel-bench   # Triton's CPU interpreter: no GPU, any OS with a triton wheel

Each case also runs an input the workloads do cover, which must come out right. Buffers the kernels allocate for
their scales sit between guard zones, so a write past the end is counted instead of landing in someone's memory.

Triton has no fp8 e4m3 on a T4. There the torchao kernels run with that output type replaced by float16 in their source, which
changes the format of the quantized output but not how the scales are stored, and only the scales are checked. FP8=float16 forces it.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import torch
import triton.language as tl

CPU = os.environ.get("TRITON_INTERPRET") == "1"
DEV = "cpu" if CPU else "cuda"
ENTRIES = Path(sys.argv[1]).resolve() / "src/swe_kernel_bench/entries"
SENTINEL, GUARD = -12345.0, 4096
NO_FP8 = os.environ.get("FP8") == "float16" or (not CPU and torch.cuda.get_device_capability() < (8, 9))
FP8_MAX = torch.finfo(torch.float16 if NO_FP8 else torch.float8_e4m3fn).max  # what the jagged kernels scale to
guards = []


def load(task, which="target"):
    path = ENTRIES / task / f"{which}.py"
    if NO_FP8 and "float8_e4m3fn" in path.read_text():
        edited = Path(tempfile.mkdtemp()) / path.name  # a real file: Triton reads a kernel's source from disk
        edited.write_text(path.read_text().replace("torch.float8_e4m3fn: tl.float8e4nv,", "").replace("float8_e4m3fn", "float16"))
        path = edited
    spec = importlib.util.spec_from_file_location(f"{task}_{which}".replace("/", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if CPU and hasattr(mod, "rsqrt"):  # the interpreter can't call libdevice; Triton's own rsqrt is the same function
        mod.rsqrt = lambda v: tl.rsqrt(v)
    return mod


def guarded(n):
    buf = torch.full((n + 2 * GUARD,), SENTINEL, device=DEV)
    guards.append((buf, n))
    return buf


class guard_allocations:
    """torch.empty and Tensor.new_empty give guarded fp32 buffers, filled with NaN, while this is active."""

    def __enter__(self):
        guards.clear()
        self.empty, self.new_empty, self.as_strided = torch.empty, torch.Tensor.new_empty, torch.Tensor.as_strided

        def make(shape):
            n = int(torch.Size(shape).numel())
            view = guarded(n)[GUARD : GUARD + n]
            return view.fill_(float("nan")).view(*shape)

        def shape_of(a):
            return tuple(a[0]) if len(a) == 1 and isinstance(a[0], (tuple, list)) else a

        def empty(*a, **k):
            return make(shape_of(a)) if k.get("dtype") is torch.float32 else self.empty(*a, **k)

        def new_empty(t, *a, **k):
            return make(shape_of(a)) if k.get("dtype") is torch.float32 else self.new_empty(t, *a, **k)

        def as_strided(t, size, stride, offset=None):  # keep a guarded view's own offset
            return self.as_strided(t, size, stride, t.storage_offset() if offset is None else offset)

        torch.empty, torch.Tensor.new_empty, torch.Tensor.as_strided = empty, new_empty, as_strided

    def __exit__(self, *_):
        torch.empty, torch.Tensor.new_empty, torch.Tensor.as_strided = self.empty, self.new_empty, self.as_strided


def stray_writes():
    return sum(int((b[:GUARD] != SENTINEL).sum() + (b[GUARD + n :] != SENTINEL).sum()) for b, n in guards)


def pin(kernel, **want):  # one autotune config, so the block size is known
    kernel.configs = [c for c in kernel.configs if all(c.kwargs[k] == v for k, v in want.items())][:1]
    assert kernel.configs


def report(name, got, want, rtol, atol, stray=None):
    got, want = got.double(), want.double()
    bad = int((~torch.isclose(got, want, rtol=rtol, atol=atol)).sum())
    extra = "" if stray is None else f", {stray} writes outside the buffer"
    print(f"  {name}: {bad}/{want.numel()} wrong, {int((~got.isfinite()).sum())} not finite{extra}", flush=True)


def jagged_scales():
    """torchao #2064, #2668: is the row past the end of a group masked when its scale is stored?"""
    cases = [
        ("pytorch_ao/2064/e0", "_triton_fp8_row_major_jagged_rowwise_scales", {"BLOCK_SIZE_ROWS": 128}, 0),
        ("pytorch_ao/2668/e0", "_triton_fp8_row_major_jagged_rowwise_scales", {"BLOCK_SIZE": 32}, 0),
        ("pytorch_ao/2668/e1", "_triton_fp8_col_major_jagged_colwise_scales", {"BLOCK_SIZE": 32}, 1),
    ]
    offsets = torch.tensor([128, 256], dtype=torch.int32, device=DEV)
    for task, kernel, config, dim in cases:
        mod = load(task)
        pin(getattr(mod, kernel), **config)
        for rows in (256, 200):
            x = torch.randn((rows, 256) if dim == 0 else (256, rows), device=DEV)
            with guard_allocations():
                scales = mod.optimized_impl(hp_tensor=x, offsets=offsets)[1]
            by_row = (x if dim == 0 else x.t()).double()
            want = torch.cat([FP8_MAX / by_row[:, a:b].abs().amax(1) for a, b in ((0, 128), (128, 256))])
            report(f"{task}, {rows} rows, blocks of {next(iter(config.values()))}", scales, want, 1e-6, 0, stray_writes())
    # more groups, so that there is something after each one to write over; which write lands last can change from run to run
    mod = load("pytorch_ao/2064/e0")
    pin(mod._triton_fp8_row_major_jagged_rowwise_scales, BLOCK_SIZE_ROWS=128)
    x = torch.randn(200, 4096, device=DEV)
    want = (FP8_MAX / x.double().view(200, 16, 256).abs().amax(-1)).t().flatten()
    ends, wrong = torch.arange(256, 4097, 256, dtype=torch.int32, device=DEV), []
    for _ in range(3 if CPU else 50):
        with guard_allocations():  # the last group writes past the end
            scales = mod.optimized_impl(hp_tensor=x, offsets=ends)[1].double()
        wrong.append(int((~torch.isclose(scales, want, rtol=1e-6, atol=0)).sum()))
    print(f"  {cases[0][0]}, 200 rows, 16 groups: {max(wrong)}/3200 wrong at worst, in {sum(w > 0 for w in wrong)} of {len(wrong)} runs")


def blockwise_scales():
    """torchao #2827/e0: the scales store has no mask at all."""
    for groups in (2, 16, 128):
        mod = load("pytorch_ao/2827/e0")
        pin(mod.fp8_blockwise_act_quant_lhs_kernel, NUM_GROUPS=groups)
        for rows in (256, 201):
            x = torch.randn(rows, 256, device=DEV)
            with guard_allocations():
                scales = mod.optimized_impl(x=x, block_size=128)[1]
            want = x.double().view(rows, 2, 128).abs().amax(-1) / 448
            report(f"pytorch_ao/2827/e0, {rows} rows, NUM_GROUPS={groups}", scales, want, 1e-6, 0, stray_writes())


def layer_norm():
    """Liger #169: the variance sums (0 - mean)^2 over the padding too, when the width isn't a power of two."""
    mod = load("linkedin_Liger-Kernel/169/e0")
    for width in (1024, 768, 3072):
        for mean in (0, 1):
            x = torch.randn(16, width, device=DEV) + mean
            w, b = torch.ones(width, device=DEV), torch.zeros(width, device=DEV)
            want = torch.nn.functional.layer_norm(x.double(), (width,), w.double(), b.double(), 1e-6)
            got = mod.LigerLayerNormFunction.apply(x, w, b, 1e-6)
            report(f"Liger-Kernel/169/e0, width {width}, input mean {mean}", got, want, 1e-4, 1e-4)
            report("  torch's layer_norm in fp32, same input", torch.nn.functional.layer_norm(x, (width,), w, b, 1e-6), want, 1e-4, 1e-4)


def group_norm():
    """Liger #1112: the variance is E[x^2] - E[x]^2 in fp32."""
    mod = load("linkedin_Liger-Kernel/1112/e0")
    for mean in (0, 10, 100, 1000):
        x = torch.randn(2, 8, 512, device=DEV) + mean
        w, b = torch.randn(8, device=DEV), torch.randn(8, device=DEV)
        want = torch.nn.functional.group_norm(x.double(), 2, w.double(), b.double(), 1e-6)
        got = mod.optimized_impl(X=x, W=w, B=b, num_channels=8, num_groups=2, eps=1e-6)[0]
        report(f"Liger-Kernel/1112/e0, input mean {mean}", got, want, 1e-4, 1e-4)
        report("  torch's group_norm in fp32, same input", torch.nn.functional.group_norm(x, 2, w, b, 1e-6), want, 1e-4, 1e-4)


def hash_topk():
    """sglang #24728: softplus as max(x, 0) + log(1 + exp(-|x|)), which is 0 in fp32 below about -17."""
    target, source = load("sgl-project_sglang/24728/e0"), load("sgl-project_sglang/24728/e0", "source")
    table = torch.stack([torch.randperm(256)[:8] for _ in range(1000)]).int().to(DEV)
    ids = torch.randint(0, 1000, (64,), device=DEV)
    for centre in (0, -5, -10, -12, -15, -18):
        logits = torch.randn(64, 256, device=DEV) + centre
        args = dict(
            router_logits=logits,
            input_ids=ids,
            tid2eid=table,
            num_routed_experts=256,
            num_fused_shared_experts=1,
            routed_scaling_factor=1.5,
        )
        weight = torch.nn.functional.softplus(logits.double()).sqrt().gather(1, table[ids].long())
        want = weight / weight.sum(-1, keepdim=True)
        report(f"sglang/24728/e0, logits around {centre}", target.optimized_impl(**args)[0][:, :8], want, 1e-4, 1e-4)
        report("  the task's PyTorch source, same input", source.source_impl(**args)[0][:, :8], want, 1e-4, 1e-4)


def multimodal_rope():
    """Liger #384: cos and sin are read as (3, 1, seq, dim), whatever their batch size is."""
    target, source = load("linkedin_Liger-Kernel/384/e0"), load("linkedin_Liger-Kernel/384/e0", "source")
    freqs = 1e4 ** (-torch.arange(0, 64, 2).float() / 64)
    for batch, note in ((1, "shared by the batch"), (2, "one set per sequence")):
        angles = torch.randint(0, 500, (3, batch, 7, 1)).float() * torch.cat([freqs, freqs])
        q, k, dq, dk = (torch.randn(2, 7, heads, 64, device=DEV).transpose(1, 2) for heads in (4, 2, 4, 2))
        args = dict(q=q, k=k, cos=angles.cos().to(DEV), sin=angles.sin().to(DEV), dq=dq, dk=dk, mrope_section=[8, 12, 12])
        want = source.source_impl(**{n: v.double() if torch.is_tensor(v) else v for n, v in args.items()})[0]
        report(f"Liger-Kernel/384/e0, 2 sequences, positions {note}", target.optimized_impl(**args)[0], want, 1e-4, 1e-4)
        report("  the task's PyTorch source, same input", source.source_impl(**args)[0], want, 1e-4, 1e-4)


def cross_entropy():
    """TransformerEngine #1456: rows are taken to be stride(-2) apart, so (seq, batch, vocab) logits seen as (batch, seq, vocab) go wrong."""
    target, source = load("NVIDIA_TransformerEngine/1456/e0"), load("NVIDIA_TransformerEngine/1456/e0", "source")
    b, seq, vocab = 2, 5, 1000
    n, labels = b * seq * vocab, torch.randint(0, vocab, (b, seq), device=DEV)
    for transposed in (False, True):
        buf = torch.full((3 * n,), SENTINEL, device=DEV)  # the kernel writes the gradient over the logits: room to count strays
        logits = buf[:n].view(seq, b, vocab).transpose(0, 1) if transposed else buf[:n].view(b, seq, vocab)
        logits.copy_(torch.randn(b, seq, vocab, device=DEV))
        want = source.source_impl(_input=logits.double(), target=labels)
        fp32 = source.source_impl(_input=logits, target=labels)
        loss, grad = target.cross_entropy_forward(logits, labels.reshape(-1), 0.0)
        name = f"TransformerEngine/1456/e0, {'transposed' if transposed else 'contiguous'} logits"
        stray = int((buf[n:] != SENTINEL).sum())
        report(f"{name}, loss {float(loss):.2f} for {float(want[0]):.2f}, gradient", grad, want[1], 1e-4, 1e-6, stray)
        report("  the task's PyTorch source, same input", fp32[1], want[1], 1e-4, 1e-6)


def ragged_offsets():
    """FlashInfer #1025: (row_start + i) * dim is int32 when the row pointers are, so it wraps past 2^31 elements."""
    for bits, before in ((32, 2), (32, 0), (64, 0)):  # in a process of its own: a wrapped read can take the process down
        cmd = [sys.executable, __file__, sys.argv[1], "--ragged", str(bits), str(before)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        said = r.stdout.strip() or f"no result, exit {r.returncode}: {(r.stderr.strip().splitlines() or ['killed'])[-1][:200]}"
        print(f"  flashinfer/1025/e1, int{bits} pointers, a row {'just below' if before else 'at'} element 2^31: {said}", flush=True)


def one_ragged_row(bits, before, dim=16384):
    start, dtype = 2**31 // dim - before, getattr(torch, f"int{bits}")
    padded = torch.zeros(2**31 // dim + 2, dim, dtype=torch.uint8, device=DEV)  # 2 GB
    padded[start : start + 2] = 7
    ptr = [torch.tensor([a, a + 2], dtype=dtype, device=DEV) for a in (start, 0)]
    out = load("flashinfer-ai_flashinfer/1025/e1").optimized_impl(padded_tensor=padded, padded_indptr=ptr[0], original_indptr=ptr[1])
    print(f"{int((out != 7).sum())}/{out.numel()} wrong")


def nvfp4_offsets():
    """vLLM #40033/e1: row * blocks * 16 is int32, so it would wrap past 2^31 elements. Needs fp8 and about 7 GB."""
    if CPU or NO_FP8 or torch.cuda.mem_get_info()[0] < 9e9:
        return print("  not run: it needs a GPU with fp8 (sm89 or later) and 9 GB free")
    for rows in (2**16, 2**16 + 64):  # of 2^15 elements each: up to 2^31, and 64 rows past it
        cmd = [sys.executable, __file__, sys.argv[1], "--nvfp4", str(rows)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        said = r.stdout.strip() or f"no result, exit {r.returncode}: {(r.stderr.strip().splitlines() or ['killed'])[-1][:200]}"
        print(f"  vllm/40033/e1, {rows} rows of 32768 ({'up to' if rows == 2**16 else '64 rows past'} element 2^31): {said}", flush=True)


def one_nvfp4(rows, k=2**15, experts=64):
    shape = (experts, rows // experts)
    packed = torch.full((*shape, k // 2), 0x22, dtype=torch.uint8, device=DEV)  # every value is 1.0
    packed[-1, -1] = 0x77  # and 6.0 in the last row
    scales = torch.ones(*shape, k // 16, device=DEV).to(torch.float8_e4m3fn)
    args = dict(tensor_fp4=packed, tensor_sf=scales, global_scale=torch.ones(experts, device=DEV), dtype=torch.bfloat16, block_size=16)
    out = load("vllm-project_vllm/40033/e1").optimized_impl(**args).view(rows, k)
    want = torch.ones(rows, dtype=torch.bfloat16, device=DEV)
    want[-1] = 6
    print(f"{sum(int((out[i : i + 1024] != want[i : i + 1024, None]).any(1).sum()) for i in range(0, rows, 1024))}/{rows} rows wrong")


if __name__ == "__main__":
    if sys.argv[2:3] == ["--nvfp4"]:
        sys.exit(one_nvfp4(int(sys.argv[3])))
    if sys.argv[2:3] == ["--ragged"]:
        sys.exit(one_ragged_row(*map(int, sys.argv[3:5])))
    print("Triton's CPU interpreter" if CPU else torch.cuda.get_device_name())
    print("torchao kernels:", "float16 output in place of fp8 e4m3" if NO_FP8 else "as written")
    failed = 0
    for case in (
        jagged_scales,
        blockwise_scales,
        layer_norm,
        group_norm,
        hash_topk,
        multimodal_rope,
        cross_entropy,
        ragged_offsets,
        nvfp4_offsets,
    ):
        torch.manual_seed(0)  # per check, so that adding one leaves the others' numbers alone
        print(f"{case.__name__}: {case.__doc__}", flush=True)
        try:
            case()
        except Exception:
            failed = 1
            traceback.print_exc(limit=-2)
    sys.exit(failed)
