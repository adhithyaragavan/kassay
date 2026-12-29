"""False-positive suite (ROADMAP G2): correct implementations must pass kassay on every device.

A failure here means kassay reported a correct kernel as broken. That is a P0 bug: find the root
cause (candidate, reference, error model, case generation, device support) before anything else,
and never fix it by loosening a tolerance without writing down why in docs/tolerance.md.

Quick run (default, part of `make check`): seed 0, CPU, hand-written candidates only.
Full sweep (what the ROADMAP "done when" asks for): every variant, every available device, 10 seeds:

    KASSAY_KNOWN_GOOD=full .venv/bin/python -m pytest tests/known_good -q

KASSAY_KNOWN_GOOD_SEEDS=N overrides the number of seeds (0..N-1) in either mode. torch.compile
recompiles for every dtype/layout the fuzzer produces, so the compile variant dominates the runtime.
"""

from __future__ import annotations

import os

import pytest
import torch
from known_good_ops import OPS

from kassay import check

FULL = os.environ.get("KASSAY_KNOWN_GOOD", "").lower() == "full"
N_SEEDS = int(os.environ.get("KASSAY_KNOWN_GOOD_SEEDS", "10" if FULL else "1"))
SEEDS = list(range(N_SEEDS))
DEVICES = ["cpu", "mps", "cuda"]
VARIANTS = ["eager", "compile", "handwritten"]
QUICK = {("handwritten", "cpu")}  # what runs without KASSAY_KNOWN_GOOD=full

# Known false positives in kassay, kept visible as xfail with the analysis. Not strict: some sit right
# at the threshold and pass on some seeds.
_COMPILED_LAYER_NORM_OVERFLOW = (
    "Flagged by design (2026-12-03, findings/pytorch-inductor-layer_norm-large-input.md): on large_magnitude "
    "cases (x ~ 3.7e19) Inductor's CPU LayerNorm loses the answer once x^2 overflows fp32 (NaN or 0), where "
    "eager is still accurate (seed 3: reference error 2.9e-8). Seeds where both lost the answer pass since "
    "the non-finite fix (docs/tolerance.md); 7 of 10 seeds pass on CPU."
)
_COMPILED_LAYER_NORM_OVERFLOW_MPS = (
    "Flagged by design (2026-12-11, findings/pytorch-inductor-layer_norm-large-input.md): Inductor's MPS "
    "LayerNorm returns NaN on large_magnitude rows (x ~ 2.5e19) where eager and float64 give -1, 1; "
    "reproduced without kassay. Seeds 3 and 6 fail when the kernel is compiled fresh for the test."
)
_COMPILED_LAYER_NORM_OVERFLOW_CUDA = (
    "Flagged by design (2026-12-12, findings/pytorch-inductor-layer_norm-large-input.md): on a T4 with an "
    "empty Inductor/Triton cache, compiled LayerNorm returned NaN for 186 of 192 outputs on large_magnitude "
    "(64, 3) at seed 6 (seed 7 failed in the same sweep); eager is accurate there. Same failure as on CPU and "
    "MPS. With a warm cache all 10 seeds pass, so this xfail is not strict. Not yet reproduced without kassay "
    "on CUDA."
)
_COMPILED_RMS_NORM_GRAD_OVERFLOW = (
    "Flagged by design (2026-12-05, findings/pytorch-inductor-layer_norm-large-input.md): bf16 dx on "
    "large_magnitude (1025, 3). On one row sum(x^2) = 3.04e38, just under the fp32 max, eager's dx is accurate "
    "(0.3%) and Inductor's is NaN; reproduced without kassay. The other NaN rows overflow in eager too."
)
_FLAGGED_ACCURACY = (
    "Flagged by design (decision 2026-11-30, docs/tolerance.md): correct in exact math, but its fp32 error "
    "is 10-150x PyTorch's and above the 1e-5 floor. kassay reports that as less accurate than the reference."
)
_TRITON_TANH_SUBNORMAL = (
    "Flagged by design (2026-12-05, findings/liger-dyt-grad-tiny.md): Triton-generated tanh returns 0 for "
    "subnormal inputs, so dgamma = sum(dy * tanh(alpha * x)) loses terms on tiny_magnitude inputs (2-7% "
    "error vs PyTorch's 1e-7). Real, but only for activations around 1e-37."
)
# Keys are (op, variant, device) or (op, variant, device, seed) for seed-specific cases.
KNOWN_FALSE_POSITIVES = {
    # forward and dx: seeds 3, 6, 9 fail (eager accurate where compiled is NaN on at least one row).
    ("liger.layer_norm", "compile", "cpu"): _COMPILED_LAYER_NORM_OVERFLOW,
    ("liger.layer_norm", "compile", "mps"): _COMPILED_LAYER_NORM_OVERFLOW_MPS,
    ("liger.layer_norm", "compile", "cuda"): _COMPILED_LAYER_NORM_OVERFLOW_CUDA,
    ("examples.rmsnorm", "compile", "cpu", 6): _COMPILED_RMS_NORM_GRAD_OVERFLOW,
    ("problems.rmsnorm", "compile", "cpu", 6): _COMPILED_RMS_NORM_GRAD_OVERFLOW,
    ("liger.rms_norm_llama", "compile", "cpu", 6): _COMPILED_RMS_NORM_GRAD_OVERFLOW,
    ("liger.rms_norm_gemma", "compile", "cpu", 6): _COMPILED_RMS_NORM_GRAD_OVERFLOW,
    # grad wrt alpha: one 256k-term sum with condition number ~3800. Compiled: 1.8e-5; eager: 5.7e-7;
    # plain fp32 orders (pairwise, row-then-col, sequential) on exact terms: 0.5e-6 to 1.7e-6.
    ("liger.dyt", "compile", "cpu"): _FLAGGED_ACCURACY,
    # MPS seed 3 (2026-12-11), compiled fresh: grad error 1.24e-5 on edge_size (256, 1025), floor 1e-5,
    # eager 7.3e-7. Same failure as on CPU; not reproduced separately without kassay on MPS.
    ("liger.dyt", "compile", "mps", 3): _FLAGGED_ACCURACY,
    # dgamma on tiny_magnitude (T4, 2026-12-05): Triton's tanh returns 0 for subnormal inputs, so terms of
    # the sum vanish; errors 0.0217 / 0.0651, identical to Liger's (findings/liger-dyt-grad-tiny.md).
    # T4 2026-12-11 and 2026-12-12 (f91709a in-process, 7fe41ca isolated): seeds 1-9 fail the same way too
    # (errors 5e-4 to 0.25 on tiny_magnitude dgamma); on 2026-12-05 only seed 0 did.
    ("liger.dyt", "compile", "cuda"): _TRITON_TANH_SUBNORMAL,
}

# Former false positives, fixed 2026-11-30 (the last one 2026-12-29). These run in quick mode too, as regression tests.
#  - RMSNorm/LayerNorm dx at N=1, 2: the reference's error was a lucky sample (neighbour rule).
#  - fp16 RMSNorm dx at N=1 is subnormal in fp16, one step ~2% (subnormal-aware floor).
#  - softmax max subtracted under autograd: examples now detach the max (flagged otherwise).
#  - bf16 RMSNorm dx at N=1: digits lost in fp32 are few ulps of the output (lost-digits line in fp16/bf16).
# Not re-verified after the fix: ("examples.softmax", "compile", "cpu"), since compile takes ~12 min here.
FORMER_FALSE_POSITIVES = [
    ("examples.rmsnorm", "handwritten", "cpu", 8),
    ("problems.rmsnorm", "handwritten", "cpu", 8),
    ("liger.rms_norm_llama", "handwritten", "cpu", 8),
    ("liger.rms_norm_gemma", "handwritten", "cpu", 1),
    ("liger.rms_norm_gemma", "handwritten", "mps", 1),
    ("liger.rms_norm_gemma", "handwritten", "mps", 3),
    ("liger.layer_norm", "handwritten", "mps", 6),
    ("examples.softmax", "eager", "cpu", 9),
    ("examples.softmax", "eager", "mps", 9),
    ("examples.softmax", "handwritten", "cpu", 9),
    ("liger.softmax", "handwritten", "cpu", 9),
    ("liger.rms_norm_llama", "handwritten", "cpu", 20),
]


def _device_or_skip(device: str) -> str:
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return device


_COMPILED: dict[tuple[str, str], object] = {}


def _compiled(op_name: str, device: str):
    """torch.compile of the eager candidate, probed once per (op, device); skip if it cannot run here."""
    key = (op_name, device)
    if key not in _COMPILED:
        op = OPS[op_name]
        fn = torch.compile(op.eager, dynamic=True)
        try:
            args = []
            for spec in op.inputs:
                shape = [4 if isinstance(d, str) else d for d in spec.shape]
                lo = spec.low if spec.low is not None else -1.0
                hi = spec.high if spec.high is not None else 1.0
                args.append((torch.rand(shape) * (hi - lo) + lo).to(device))
            fn(*args, **op.kwargs)
            _COMPILED[key] = fn
        except Exception as e:  # no C++ compiler, backend unsupported on this device, ...
            _COMPILED[key] = f"torch.compile unavailable on {device}: {type(e).__name__}: {str(e)[:200]}"
    got = _COMPILED[key]
    if isinstance(got, str):
        pytest.skip(got)
    return got


@pytest.fixture(autouse=True, scope="module")
def _compile_cache_limit():
    # Every (dtype, layout) pair the fuzzer generates is a new guard; without a higher limit dynamo
    # silently falls back to eager after 8 recompiles and the compile variant would test nothing.
    import torch._dynamo

    old = torch._dynamo.config.cache_size_limit
    torch._dynamo.config.cache_size_limit = 256
    yield
    torch._dynamo.config.cache_size_limit = old


@pytest.mark.parametrize("seed", SEEDS, ids=lambda s: f"seed{s}")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("op_name", list(OPS))
def test_known_good_passes(op_name, variant, device, seed, request):
    if not FULL and (variant, device) not in QUICK:
        pytest.skip("quick mode: set KASSAY_KNOWN_GOOD=full for every variant and device")
    device = _device_or_skip(device)
    reason = KNOWN_FALSE_POSITIVES.get((op_name, variant, device, seed)) or KNOWN_FALSE_POSITIVES.get((op_name, variant, device))
    if reason:
        request.applymarker(pytest.mark.xfail(reason=reason, strict=False))
    op = OPS[op_name]
    fn = {"eager": lambda: op.eager, "handwritten": lambda: op.handwritten, "compile": lambda: _compiled(op_name, device)}[variant]()
    r = check(fn, op.reference, op.inputs, kwargs=op.kwargs, device=device, seed=seed, grad=op.grad, name=f"{op_name}[{variant}]")
    assert r.passed, r.summary()
    if op.grad:
        assert any(x.kind.startswith("grad/") for x in r.results), "no gradient cases ran"


@pytest.mark.parametrize("op_name,variant,device,seed", FORMER_FALSE_POSITIVES, ids=lambda v: str(v))
def test_former_false_positive_stays_fixed(op_name, variant, device, seed):
    device = _device_or_skip(device)
    op = OPS[op_name]
    fn = op.eager if variant == "eager" else op.handwritten
    r = check(fn, op.reference, op.inputs, kwargs=op.kwargs, device=device, seed=seed, grad=op.grad, name=f"{op_name}[{variant}]")
    assert r.passed, r.summary()
