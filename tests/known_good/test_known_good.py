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

# Known false positives in kassay, kept visible as xfail with the analysis. Each is a P0 waiting on an
# owner decision, because fixing it changes what compare.py accepts (error model or fp32 floor).
# Not strict: some sit right at the threshold and pass on some seeds.
_NONFINITE = (
    "kassay false positive, compare.py non-finite rule: on large_magnitude cases (x, w ~ 3.7e19) the "
    "candidate overflows to NaN, as PyTorch's own CPU F.layer_norm does, but the reference here stays "
    "finite with normwise error ~1 (no correct digits). kassay fails any NaN where the reference is "
    "finite without asking whether that finite reference is accurate."
)
_FP32_FLOOR = (
    "kassay false positive, fp32 floor 1e-5 in compare.py: the candidate is correct and its error is "
    "ordinary rounding, but the reference happens to be ~100x more accurate, so 4x its error is below the floor."
)
_N1_GRAD = (
    "kassay false positive, RMSNorm/LayerNorm grads at N=1 (and LayerNorm at N=2), see findings/liger-layer_norm-grad-n1.md. "
    "dx = w*g*eps/(x^2+eps)^1.5 is a cancellation with condition x^2/eps ~ 1e5-3e6, so every correct fp32 "
    "formulation carries 0.1-0.5% rounding error: on seed 8's (7, 1) case x/sqrt(.) gives 0.0056 and x*rsqrt(.) "
    "(the reference) 0.00133. 4x slack over one noise sample fails the former. Note the planned "
    "'not judged when the reference error >= 0.25' rule does not cover these (reference error 1e-5..1e-3)."
)
_SOFTMAX_MAX_GRAD = (
    _FP32_FLOOR + " Softmax that subtracts the max under autograd: the argmax element receives -sum(dz), exactly "
    "0 in exact math, whose rounding residual alone exceeds 1e-5 normwise on tiny_magnitude fp32 (255, 4097). "
    "This hits examples/softmax.py's own softmax_stable."
)
# Keys are (op, variant, device) or (op, variant, device, seed) for seed-specific cases.
KNOWN_FALSE_POSITIVES = {
    **{
        k: _N1_GRAD
        for k in [
            ("examples.rmsnorm", "handwritten", "cpu", 8),
            ("problems.rmsnorm", "handwritten", "cpu", 8),
            ("liger.rms_norm_llama", "handwritten", "cpu", 8),
            ("liger.rms_norm_gemma", "handwritten", "cpu", 1),
            ("liger.rms_norm_gemma", "handwritten", "mps", 1),
            ("liger.rms_norm_gemma", "handwritten", "mps", 3),
            ("liger.layer_norm", "handwritten", "mps", 6),  # N=2: xhat = +-1 for any x, same cancellation
        ]
    },
    **{
        k: _SOFTMAX_MAX_GRAD
        for k in [
            ("examples.softmax", "eager", "cpu", 9),
            ("examples.softmax", "eager", "mps", 9),
            ("examples.softmax", "handwritten", "cpu", 9),
            ("liger.softmax", "handwritten", "cpu", 9),
        ]
    },
    # forward: the compiled kernel's variance overflows to NaN; CPU F.layer_norm returns b (error 0.94).
    ("liger.layer_norm", "compile", "cpu"): _NONFINITE,
    # grad, tiny_magnitude fp32: autograd through x - x.amax() puts -sum(dz) (exactly 0 in exact math) on
    # the argmax element; its rounding residual is 4.6e-8 vs max |dx| 4.3e-3, i.e. error 1.06e-5.
    # Detaching the max gives 7.7e-8. torch.softmax's backward has no such path (error 1e-7).
    ("examples.softmax", "compile", "cpu"): _FP32_FLOOR,
    # grad wrt alpha: one 256k-term sum with condition number ~3800. Compiled: 1.8e-5; eager: 5.7e-7;
    # plain fp32 orders (pairwise, row-then-col, sequential) on exact terms: 0.5e-6 to 1.7e-6.
    ("liger.dyt", "compile", "cpu"): _FP32_FLOOR,
}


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
