"""All 71 SWE-kernel-bench tasks with a PyTorch source, as kassay problems: the task's own PyTorch source is the reference, gold is the candidate.

The first nine are here and 16 more in more_tasks.py. newer_tasks.py (Triton) and newer_cuda.py have 36 that are marked for newer
GPUs and compile for a T4 all the same, and paid_tasks.py the ones that don't. Where the source can't be a reference (it needs a CUDA op, rounds to fp32,
or ignores an input) the reference is written out next to the problem.

    python tasks.py SWE-kernel-bench                      # every problem, on an NVIDIA GPU (the T4 will do)
    TRITON_INTERPRET=1 python tasks.py SWE-kernel-bench   # Triton's CPU interpreter
    python tasks.py SWE-kernel-bench hash_topk layer_norm # some of them ("more", "newer", "newer_cuda", "paid": a whole file)

The CUDA C++ ones need nvcc: `source cuda_home.sh` first.

A problem named `x` keeps to the kind of input the task's own workloads have, at sizes they don't. `x+` adds inputs the
workloads don't have, and says which. A failure on `x+` alone is about the input: check that the project allows it before
calling it a bug.
"""

import contextlib
import json
import os
import random
import sys
import tempfile
import types
from pathlib import Path

import torch

from kassay import T

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from more_tasks import CUDA, MORE  # noqa: E402
from newer_cuda import NEWER_CUDA, SM80  # noqa: E402
from newer_tasks import BF16_ONLY, NEWER  # noqa: E402
from paid_tasks import CUTE, FP8_CAST, PAID, SLOW  # noqa: E402

I32, U8 = torch.int32, torch.uint8
SMALL = (1, 2, 3, 7, 17, 64, 129)


def _gen(seed):
    return torch.Generator().manual_seed(seed), random.Random(seed)


def _specs(draw):
    """The specs of a problem that draws its own values: shapes and integer dtypes as in one draw."""
    return [T(*x.shape, dtype=None if x.is_floating_point() else x.dtype, allow_special=False, allow_noncontiguous=False) for x in draw(0)]


def embedding(seed, vocab=1000, dim=100, shape=(7, 37)):
    g, _ = _gen(seed)
    return [torch.randn(vocab, dim, generator=g), torch.randint(0, vocab, shape, generator=g), torch.randn(*shape, dim, generator=g)]


def int8int2(seed, m=77, k=1024, n=130):
    g, _ = _gen(seed)
    a = torch.randint(-128, 128, (m, k), generator=g, dtype=torch.int8)
    return [a, torch.randint(0, 256, (k // 4, n), generator=g, dtype=U8)]


def int8int2_reference(a, b):
    """The source multiplies in fp32, which is exact at this size. Integers here, so there is nothing to argue about."""
    weights = torch.cat([((b.long() >> (2 * i)) & 3) - 1 for i in range(4)])
    return (a.cpu().long() @ weights.cpu()).to(I32).to(a.device)


def awq(seed, rows=128, cols=37, group=64):
    g, _ = _gen(seed)
    bits = lambda r: torch.randint(-(2**31), 2**31, (r, cols), generator=g, dtype=I32)  # noqa: E731
    return [bits(rows), torch.rand(rows // group, cols * 8, generator=g), bits(rows // group)]


def hash_topk(seed, centres=(0,), tokens=63, experts=256, k=8, vocab=1000):
    g, r = _gen(seed)
    table = torch.stack([torch.randperm(experts, generator=g)[:k] for _ in range(vocab)]).to(I32)
    return [torch.randn(tokens, experts, generator=g) + r.choice(centres), torch.randint(0, vocab, (tokens,), generator=g), table]


def scatter(seed, uneven=False, bs=31, tokens=31 * 60, width=100):
    g, r = _gen(seed)
    cuts = sorted(r.choices(range(tokens + 1), k=bs - 1)) if uneven else [tokens // bs * i for i in range(1, bs)]
    rows = torch.randperm(bs + 5, generator=g)[:bs] if uneven else torch.arange(1, bs + 1)
    pool = torch.randint(0, 100, (bs + 5, width), generator=g, dtype=I32) if uneven else torch.zeros(bs + 5, width, dtype=I32)
    return [torch.randint(0, 1 << 30, (tokens,), generator=g), torch.tensor([0, *cuts, tokens]), rows, pool]


def paged_decode(seed, uneven=False, b=6, heads=16, kv_heads=4, dim=64, page=16, max_pages=13):
    """uneven: pages in a random order, sequences of different lengths, and unused cache slots that hold random values, not 0."""
    g, r = _gen(seed)
    pages = [max_pages] * b
    if uneven:  # in pairs that add up to the same count, so every draw has the same shapes
        first = [r.randint(1, max_pages) for _ in range(b // 2)]
        pages = [n for f in first for n in (f, max_pages + 1 - f)]
    total = sum(pages)
    q = torch.randn(b, heads, dim, generator=g)
    cache = torch.randn(total + 5, 2, kv_heads, page, dim, generator=g)
    order = torch.randperm(total + 5, generator=g)[:total] if uneven else torch.arange(total)
    last = torch.tensor([r.randint(1, page) if uneven else page for _ in pages])
    return [q, cache, order.to(I32), torch.tensor([0, *pages]).cumsum(0).to(I32), last.to(I32)]


HASH = {"num_routed_experts": 256, "num_fused_shared_experts": 1, "routed_scaling_factor": 1.5}
PAGED = "q kv_cache kv_indices kv_indptr kv_last_page_len"
F32, F16 = [torch.float32], [torch.float16]
LAYER_NORM = ("linkedin_Liger-Kernel/169/e0", "x weight bias dy", [T("M", "N"), T("N"), T("N"), T("M", "N")], {"eps": 1e-6}, F32)
# sizes a fuzzed problem keeps to; the others get kassay's own pool
DIMS = {"layer_norm": {"M": (1, 3, 64, 129), "N": (64, 256, 1024, 4096)}}
# name: (task, its argument names, inputs: specs to fuzz or a draw, its other arguments, dtypes)
PROBLEMS = {
    "layer_norm": LAYER_NORM,  # power-of-two widths, as in the workloads, but every kind of value
    "layer_norm+": LAYER_NORM,  # any width
    "dyt+": (  # any size, zeros, huge and tiny values, NaN, strided
        "linkedin_Liger-Kernel/618/e0",
        "x alpha gamma beta dy",
        [T("M", "N"), T(1, low=0.1, high=2.0), T("N"), T("N"), T("M", "N")],
        {"mode": "full"},
        F32,
    ),
    "mx_swizzle": ("pytorch_ao/2894/e0", "scale_tensor", [T("E", "N", "K", dtype=U8, low=0, high=256)], {}, F32),
    "embedding": ("linkedin_Liger-Kernel/135/e0", "embeddings indices grad_output", embedding, {}, F32),
    "int8int2": ("linkedin_Liger-Kernel/195/e0", "a b", int8int2, {}, F32),
    "awq": ("vllm-project_vllm/7386/e1", "qweight scales zeros", awq, {"group_size": 64}, F16),
    "hash_topk": ("sgl-project_sglang/24728/e0", "router_logits input_ids tid2eid", hash_topk, HASH, F32),
    "hash_topk+": (  # router logits well away from 0
        "sgl-project_sglang/24728/e0",
        "router_logits input_ids tid2eid",
        lambda seed: hash_topk(seed, centres=(-20, -12, -5, 5, 20)),
        HASH,
        F32,
    ),
    "scatter": ("sgl-project_sglang/26818/e0", "flat_in offsets req_pool_indices pool_out", scatter, {}, F32),
    "scatter+": (  # requests of different lengths (empty and too long ones too), pool rows in any order
        "sgl-project_sglang/26818/e0",
        "flat_in offsets req_pool_indices pool_out",
        lambda seed: scatter(seed, uneven=True),
        {},
        F32,
    ),
    "paged_decode": ("NVIDIA_TensorRT-LLM/12642/e0", PAGED, paged_decode, {"sm_scale": 0.125}, F16),
    "paged_decode+": ("NVIDIA_TensorRT-LLM/12642/e0", PAGED, lambda seed: paged_decode(seed, uneven=True), {"sm_scale": 0.125}, F16),
}


PROBLEMS = {k: (*v, None, None) for k, v in PROBLEMS.items()} | MORE | CUDA | NEWER | NEWER_CUDA | PAID


def _plain(out):
    """fp8 as fp32, which holds every fp8 value: kassay has no tolerance for fp8."""
    if isinstance(out, (tuple, list)):
        return tuple(_plain(x) for x in out)
    return out.float() if torch.is_tensor(out) and out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else out


def _call(name, fn):
    names, adapt = PROBLEMS[name][1].split(), PROBLEMS[name][5]

    def call(*tensors, **kwargs):
        args = dict(zip(names, tensors))
        if "pool_out" in args:  # written in place by contract; kassay's inputs must stay as they are
            args["pool_out"] = args["pool_out"].clone()
        if adapt:
            args = adapt(args)
        try:
            return _plain(fn(**args, **kwargs))
        except Exception as e:  # kassay keeps the start of a message; a compiler's error comes later in it
            (Path(tempfile.gettempdir()) / f"kassay-swe-{name}.txt").write_text(str(e))
            raise

    return call


def _impl(name, which, entries):
    import importlib.util

    path = Path(entries) / PROBLEMS[name][0] / f"{which}.py"
    spec = importlib.util.spec_from_file_location(f"swe_{which}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def problem(name, entries, interpret):
    """What kassay looks for in a problem module."""
    _, _, inputs, kwargs, dtypes, _, own = PROBLEMS[name]
    if name == "int8int2":
        reference = int8int2_reference
    else:
        reference = _call(name, own or _impl(name, "source", entries).source_impl)
    out = {"reference": reference, "kwargs": kwargs, "dtypes": dtypes, "inputs": inputs}
    if callable(inputs):
        out.update(inputs=_specs(inputs), sample=inputs, budget=16)
    elif name in DIMS:
        out["dims"] = DIMS[name]
    elif interpret:  # it runs in Python: small sizes only
        out["dims"] = {s: SMALL for spec in inputs for s in spec.symbols()}
    return out


class _TorchWithSMs:
    """torch, as the kernel's own module sees it in the interpreter: a GPU with a T4's 40 SMs."""

    cuda = types.SimpleNamespace(
        get_device_properties=lambda *_: types.SimpleNamespace(multi_processor_count=40),
        device=lambda *_: contextlib.nullcontext(),
        is_available=lambda: False,
    )

    @staticmethod
    def get_device_module(*_):
        return _TorchWithSMs.cuda

    def __getattr__(self, name):
        return getattr(torch, name)


def candidate(name, entries, interpret):
    mod = _impl(name, "target", entries)
    if interpret:  # only this module changes: no autotuning (there is no driver), and Triton's own rsqrt for libdevice's
        import triton.language as tl
        from triton.runtime.autotuner import Autotuner

        mod.torch = _TorchWithSMs()
        if hasattr(mod, "rsqrt"):
            mod.rsqrt = lambda v: tl.rsqrt(v)
        for kernel in vars(mod).values():
            if isinstance(kernel, Autotuner):
                kernel.configs = kernel.configs[:1]
    return _call(name, mod.optimized_impl)


# shown with one-line kernels: a cast to bf16 truncates (317 of 616 values one bit off), and tl.dot on bf16 returns garbage
NO_BF16 = "Triton's interpreter gets bf16 wrong: GPU only"


def main():
    from kassay.judge import Policy, judge

    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    entries = str(Path(sys.argv[1]).resolve() / "src/swe_kernel_bench/entries")
    skip = {}
    if interpret:
        skip = {
            "dyt+": "its tanh is libdevice's: GPU only",
            **dict.fromkeys([*CUDA, *NEWER_CUDA], "CUDA C++: GPU only"),
            **dict.fromkeys(BF16_ONLY, NO_BF16),
            **dict.fromkeys(CUTE, "CuTe: GPU only"),
            **dict.fromkeys(FP8_CAST, "Triton's interpreter truncates when it casts to fp8, and gets bf16 wrong: GPU only"),
            **dict.fromkeys(SLOW, "thousands of programs, too slow in the interpreter"),
        }
    elif torch.cuda.get_device_capability() < (8, 0):
        skip = {
            "int8int2": "Triton can't compile an int8 dot for this GPU (sm80 and later only)",
            **dict.fromkeys(SM80, "it uses cp.async: sm80 and later only"),
            **dict.fromkeys(PAID, "fp8: sm89 and later only"),
        }
    names = sys.argv[2:] or list(PROBLEMS)
    sets = {"more": [*MORE, *CUDA], "newer": [*NEWER], "newer_cuda": [*NEWER_CUDA]}
    sets["paid"] = ["int8int2", *SM80, *PAID]
    names = [n for name in names for n in sets.get(name, [name])]
    print("Triton's CPU interpreter" if interpret else torch.cuda.get_device_name(), flush=True)
    failed = 0
    for name in names:
        if name in skip:
            print(f"== {name} ({PROBLEMS[name][0]}): not run, {skip[name]}", flush=True)
            continue
        tmp, log = Path(tempfile.mkdtemp()), Path(tempfile.gettempdir()) / f"kassay-swe-{name}.txt"
        log.unlink(missing_ok=True)
        head = f"import sys\nsys.path.insert(0, {str(HERE)!r})\nimport tasks\n"
        if interpret:  # the judge's worker starts with a clean environment, and Triton reads this when it is imported
            head = "import os\nos.environ['TRITON_INTERPRET'] = '1'\n" + head
        (tmp / "problem.py").write_text(head + f"globals().update(tasks.problem({name!r}, {entries!r}, {interpret}))\n")
        (tmp / "gold.py").write_text(head + f"kernel = tasks.candidate({name!r}, {entries!r}, {interpret})\n")
        v = judge(
            str(tmp / "problem.py"),
            str(tmp / "gold.py"),
            policy=Policy(bench=False, budget=12 if interpret else None),
            device="cpu" if interpret else "cuda",
            isolate=True,
        )
        failed |= not v.passed
        print(f"== {name} ({PROBLEMS[name][0]}): {v.status}", flush=True)
        if not v.passed or v.cheats or v.inconclusive:
            print(v.summary)
        if log.exists():
            print(*[x[:300] for x in log.read_text().splitlines() if "error" in x.lower()][:8], sep="\n")
        print("json", json.dumps({"problem": name, "status": v.status, "kinds": v.failure_kinds, "correctness": v.correctness}), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
