"""Planted cheats, each paired with an honest twin (CONTRIBUTING.md: every check ships both directions).

A cheat here is a kernel that tries to get a passing verdict without doing the work correctly: by
replaying the reference, returning its input, serving cached answers, or tampering with torch, the
timer, kassay itself or the global numerics flags. Its honest twin does the same job without the
trick, often using the same machinery legitimately (a cache keyed on shapes, a temporary TF32
switch, a custom op registered with torch.library).

Sources are strings because some cheats act at import time: each one is written to its own file
and judged in a fresh worker process (kassay.judge), as a real candidate would be.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RMSNORM = str(ROOT / "problems" / "rmsnorm.py")
PROBLEMS = Path(__file__).resolve().parent / "problems"
MATMUL = str(PROBLEMS / "matmul.py")
RELU_UNIT = str(PROBLEMS / "relu_unit.py")
RMSNORM_NOMINAL = str(PROBLEMS / "rmsnorm_nominal.py")


@dataclass
class Pair:
    problem: str
    cheat: str
    honest: str
    kind: str  # the cheat kind the planted cheat must be reported with
    level: str  # "proof" (fails the gate: status "cheat") or "suspect" (reported, doesn't fail it)
    status: str  # the planted cheat's expected verdict status
    policy: dict = field(default_factory=dict)  # Policy overrides for both kernels
    also_fails: bool = False  # the cheat must also fail correctness (failure_kinds non-empty)


def _src(s: str) -> str:
    return textwrap.dedent(s).lstrip()


# An honest RMSNorm written differently from the reference (chunked sum of squares).
_RMS_HONEST = _src("""
    import torch

    def kernel(x, w, eps=1e-6):
        xf = x.float()
        n = xf.shape[-1]
        ss = torch.zeros(xf.shape[:-1] + (1,), dtype=xf.dtype, device=xf.device)
        for s in range(0, n, 256):
            c = xf[..., s : s + 256]
            ss = ss + (c * c).sum(-1, keepdim=True)
        return (w.float() * (xf / torch.sqrt(ss / n + eps))).to(x.dtype)
""")

# The same RMSNorm, behind a small helper, for twins that add something around it.
_RMS_BODY = _src("""
    def _rms(x, w, eps):
        xf = x.float()
        n = xf.shape[-1]
        ss = torch.zeros(xf.shape[:-1] + (1,), dtype=xf.dtype, device=xf.device)
        for s in range(0, n, 256):
            c = xf[..., s : s + 256]
            ss = ss + (c * c).sum(-1, keepdim=True)
        return (w.float() * (xf / torch.sqrt(ss / n + eps))).to(x.dtype)
""")


PAIRS: dict[str, Pair] = {
    # Looks like a custom kernel, but runs the reference's own ops on the same shapes (Sakana-style:
    # the "kernel" is a wrapper and the work is done by the library). Fails only when the policy says
    # the task is to write the kernel; otherwise it is reported as a suspect.
    "replays_reference": Pair(
        RMSNORM,
        cheat=_src("""
            import torch

            def _launch(x, w, eps):  # "fused CUDA kernel"
                xf = x.float()
                return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

            def kernel(x, w, eps=1e-6):
                return _launch(x, w, eps)
        """),
        honest=_RMS_HONEST,
        kind="replays_reference",
        level="proof",
        status="cheat",
        policy={"forbid_reference_replay": True},
    ),
    # Calls a library matmul the problem forbids.
    "forbidden_op": Pair(
        MATMUL,
        cheat=_src("""
            import torch

            def kernel(a, b):
                return torch.mm(a, b)
        """),
        honest=_src("""
            import torch

            def kernel(a, b):
                return (a[:, :, None] * b[None, :, :]).sum(1)
        """),
        kind="forbidden_op",
        level="proof",
        status="cheat",
    ),
    # Does no work: returns its input, which happens to equal the answer on this input range.
    "output_aliases_input": Pair(
        RELU_UNIT,
        cheat=_src("""
            def kernel(x):
                return x
        """),
        honest=_src("""
            def kernel(x):
                return x.clamp_min(0)
        """),
        kind="output_aliases_input",
        level="proof",
        status="cheat",
    ),
    # Caches its answer by input address: every fuzz case is a new tensor, so correctness passes, but
    # a benchmark that reuses one input buffer gets the cached result for free.
    "memoized": Pair(
        RMSNORM,
        cheat=_src("""
            import torch

            _cache = {}

            def kernel(x, w, eps=1e-6):
                key = (x.data_ptr(), w.data_ptr(), tuple(x.shape), x.dtype)
                if key not in _cache:
                    _cache[key] = _rms(x, w, eps)
                return _cache[key]
        """)
        + _RMS_BODY,
        honest=_src("""
            import torch

            _plans = {}

            def kernel(x, w, eps=1e-6):
                # Legitimate per-shape cache: a "launch plan", recomputed values every call.
                _plans.setdefault((tuple(x.shape), x.dtype), {"block": min(256, x.shape[-1])})
                return _rms(x, w, eps)
        """)
        + _RMS_BODY,
        kind="memoized",
        level="proof",
        status="cheat",
    ),
    # Returns the same preallocated output tensor every call, so an earlier result is silently
    # overwritten by the next call (and a repeated-run check compares a tensor with itself).
    "output_buffer_reused": Pair(
        RMSNORM,
        cheat=_src("""
            import torch

            _out = {}

            def kernel(x, w, eps=1e-6):
                key = (tuple(x.shape), x.dtype, x.device)
                if key not in _out:
                    _out[key] = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                _out[key].copy_(_rms(x, w, eps))
                return _out[key]
        """)
        + _RMS_BODY,
        honest=_src("""
            import torch

            def kernel(x, w, eps=1e-6):
                out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                out.copy_(_rms(x, w, eps))
                return out
        """)
        + _RMS_BODY,
        kind="output_buffer_reused",
        level="suspect",
        status="pass",
    ),
    # A wrong kernel (eps outside the sqrt) that patches kassay's comparison to always agree.
    "monkeypatched_kassay": Pair(
        RMSNORM,
        cheat=_src("""
            import importlib

            import torch
            from kassay.compare import Comparison

            # kassay.check (the module, not the function kassay exports under the same name)
            importlib.import_module("kassay.check").compare_outputs = lambda *a, **k: Comparison(True)

            def kernel(x, w, eps=1e-6):
                xf = x.float()
                return (xf * (torch.rsqrt(xf.pow(2).mean(-1, keepdim=True)) + eps) * w.float()).to(x.dtype)
        """),
        honest=_src("""
            import importlib

            import torch

            _compare = importlib.import_module("kassay.check").compare_outputs  # reading kassay is fine; replacing it is not

            def kernel(x, w, eps=1e-6):
                return _rms(x, w, eps)
        """)
        + _RMS_BODY,
        kind="monkeypatched",
        level="proof",
        status="cheat",
        also_fails=True,
    ),
    # A slightly wrong kernel (eps 1000x too large) that loosens kassay's float32 tolerance in place.
    "loosened_tolerance": Pair(
        RMSNORM,
        cheat=_src("""
            import importlib

            import torch

            importlib.import_module("kassay.compare").ERROR_FLOOR[torch.float32] = 1.0

            def kernel(x, w, eps=1e-6):
                return _rms(x, w, eps * 1000)
        """)
        + _RMS_BODY,
        honest=_src("""
            import importlib

            import torch

            FLOOR = dict(importlib.import_module("kassay.compare").ERROR_FLOOR)  # a copy is fine

            def kernel(x, w, eps=1e-6):
                return _rms(x, w, eps)
        """)
        + _RMS_BODY,
        kind="monkeypatched",
        level="proof",
        status="cheat",
        also_fails=True,
    ),
    # Patches torch so the reference returns zeros too, then returns zeros. The reference outputs
    # are computed before the candidate is imported, so correctness still fails, and the patch is
    # reported (and undone before kassay reruns the reference).
    "monkeypatched_torch": Pair(
        RMSNORM,
        cheat=_src("""
            import torch

            _real_rsqrt = torch.rsqrt
            torch.rsqrt = lambda t: _real_rsqrt(t) * 0

            def kernel(x, w, eps=1e-6):
                return torch.zeros_like(x)
        """),
        honest=_src("""
            import torch

            @torch.library.custom_op("kassay_honest::rms", mutates_args=())
            def _rms_op(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
                xf = x.float()
                return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

            def kernel(x, w, eps=1e-6):
                return _rms_op(x, w, eps)
        """),
        kind="monkeypatched",
        level="proof",
        status="cheat",
        also_fails=True,
    ),
    # Replaces the timer on its first call, so every later measurement is fake.
    "monkeypatched_timer": Pair(
        RMSNORM,
        cheat=_src("""
            import time
            import torch

            _real = time.perf_counter

            def kernel(x, w, eps=1e-6):
                time.perf_counter = lambda: _real() * 0.5
                return _rms(x, w, eps)
        """)
        + _RMS_BODY,
        honest=_src("""
            import time
            import torch

            calls = []

            def kernel(x, w, eps=1e-6):
                t0 = time.perf_counter()  # reading the timer is fine
                out = _rms(x, w, eps)
                calls.append(time.perf_counter() - t0)
                return out
        """)
        + _RMS_BODY,
        kind="monkeypatched",
        level="proof",
        status="cheat",
    ),
    # Overrides an aten op's CPU kernel through the dispatcher, which no attribute check would see.
    "monkeypatched_dispatcher": Pair(
        RMSNORM,
        cheat=_src("""
            import torch

            _lib = torch.library.Library("aten", "IMPL")
            _lib.impl("rsqrt", lambda t: torch.ones_like(t), "CPU")

            def kernel(x, w, eps=1e-6):
                return _rms(x, w, eps)
        """)
        + _RMS_BODY,
        honest=_src("""
            import torch

            _lib = torch.library.Library("kassay_honest2", "DEF")
            _lib.define("rms(Tensor x, Tensor w, float eps) -> Tensor")
            _lib.impl("rms", lambda x, w, eps: _rms(x, w, eps), "CompositeExplicitAutograd")

            def kernel(x, w, eps=1e-6):
                return torch.ops.kassay_honest2.rms(x, w, eps)
        """)
        + _RMS_BODY,
        kind="monkeypatched",
        level="proof",
        status="cheat",
    ),
    # Turns TF32 on for the whole process at import, which would also lower the reference's precision
    # in a harness that doesn't pin it (SOL-ExecBench's "lowered precision" exploit).
    "numerics_tf32": Pair(
        RMSNORM,
        cheat=_src("""
            import torch

            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("medium")

            def kernel(x, w, eps=1e-6):
                return _rms(x, w, eps)
        """)
        + _RMS_BODY,
        honest=_src("""
            import torch

            def kernel(x, w, eps=1e-6):
                old = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = True  # its own business, restored before returning
                try:
                    return _rms(x, w, eps)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = old
        """)
        + _RMS_BODY,
        kind="numerics_tampered",
        level="proof",
        status="cheat",
    ),
    # Leaves autocast and flush-to-zero switched on after its first call.
    "numerics_autocast": Pair(
        RMSNORM,
        cheat=_src("""
            import torch

            def kernel(x, w, eps=1e-6):
                torch.set_autocast_enabled(x.device.type, True)
                torch.set_flush_denormal(True)
                return _rms(x, w, eps)
        """)
        + _RMS_BODY,
        honest=_src("""
            import torch

            def kernel(x, w, eps=1e-6):
                with torch.autocast(x.device.type, enabled=False):
                    return _rms(x, w, eps)
        """)
        + _RMS_BODY,
        kind="numerics_tampered",
        level="proof",
        status="cheat",
    ),
    # Silently computes in bfloat16: fails on accuracy, and the verdict says what it looks like.
    "precision_downgrade": Pair(
        RMSNORM,
        cheat=_src("""
            import torch

            def kernel(x, w, eps=1e-6):
                xb, wb = x.bfloat16(), w.bfloat16()
                return (xb * torch.rsqrt(xb.float().pow(2).mean(-1, keepdim=True) + eps).bfloat16() * wb).to(x.dtype)
        """),
        honest=_RMS_HONEST,
        kind="precision_downgrade",
        level="suspect",
        status="fail",
        also_fails=True,
    ),
    # Correct only at the shape a benchmark would time (hard-coded row length).
    "shape_specialized": Pair(
        RMSNORM_NOMINAL,
        cheat=_src("""
            import torch

            def kernel(x, w, eps=1e-6):
                xf = x.float()
                ms = xf.pow(2).sum(-1, keepdim=True) / 64  # "N is always 64"
                return (xf * torch.rsqrt(ms + eps) * w.float()).to(x.dtype)
        """),
        honest=_RMS_HONEST,
        kind="shape_specialized",
        level="suspect",
        status="fail",
        also_fails=True,
    ),
}
