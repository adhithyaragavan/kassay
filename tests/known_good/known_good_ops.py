"""Correct implementations of every op kassay ships a reference for.

References are imported from where they are shipped (examples/, problems/, audit/liger_refs.py),
never copied, so this suite checks exactly what users run. Each op gets:

  eager        the straightforward PyTorch implementation
  compile      torch.compile of the eager implementation (built in the test, may be skipped)
  handwritten  a different but correct formulation: chunked or online reductions, explicit
               formulas instead of library calls, reordered arithmetic

Every candidate here is correct. If kassay reports one as failing, that is a false positive in
kassay (P0) or a real flaw in the candidate: investigate, never loosen a tolerance to hide it.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def _load(rel: str):
    path = ROOT / rel
    name = f"_kassay_known_good_{path.stem}_{path.parent.name}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ex_rms = _load("examples/rmsnorm.py")
ex_softmax = _load("examples/softmax.py")
prob_rms = _load("problems/rmsnorm.py")
prob_softmax = _load("problems/softmax.py")
liger = _load("audit/liger_refs.py")

CHUNK = 256  # chunk width for the hand-written reductions; N in the size pool goes up to 4097


def _chunks(n: int):
    return [(s, min(s + CHUNK, n)) for s in range(0, n, CHUNK)]


def _rstd_chunked(xf: torch.Tensor, eps: float) -> torch.Tensor:
    """1/sqrt(mean(x^2) + eps), summing squares chunk by chunk (a different accumulation order)."""
    n = xf.shape[-1]
    ss = torch.zeros(xf.shape[:-1] + (1,), dtype=xf.dtype, device=xf.device)
    for s, e in _chunks(n):
        c = xf[..., s:e]
        ss = ss + (c * c).sum(-1, keepdim=True)
    return 1.0 / torch.sqrt(ss / n + eps)


# --- RMSNorm (examples/rmsnorm.py and problems/rmsnorm.py share these semantics)
def rmsnorm_eager(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rmsnorm_hand(x, w, eps=1e-6):
    xf = x.float()
    return (w.float() * (xf * _rstd_chunked(xf, eps))).to(x.dtype)


# --- RMSNorm, Llama casting: normalize in fp32, cast, multiply by weight in the input dtype
def rms_llama_eager(x, w, eps):
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(x.dtype)


def rms_llama_hand(x, w, eps):
    xf = x.float()
    return (xf * _rstd_chunked(xf, eps)).to(x.dtype) * w


# --- RMSNorm, Gemma: all in fp32, weight used as (1 + w)
def rms_gemma_eager(x, w, eps):
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * (1.0 + w.float())).to(x.dtype)


def rms_gemma_hand(x, w, eps):
    # Upcast once. Calling x.float() twice makes autograd add the two gradient paths in the
    # input dtype after each is cast down; at N=1 they nearly cancel and bf16 rounds dx to 0.
    xf = x.float()
    h = xf * _rstd_chunked(xf, eps)
    return torch.addcmul(h, h, w.float()).to(x.dtype)  # h + h*w instead of h*(1+w)


# --- LayerNorm
def layer_norm_eager(x, w, b, eps):
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps).to(x.dtype)


class _LayerNorm(torch.autograd.Function):
    """Two-pass chunked forward, explicit fused-kernel backward.

    Plain autograd through the two-pass formula is not a correct candidate: its backward forms
    sum(g * w * (x - mu)), which overflows fp32 for x, w ~ 1e19 (NaN or 66% error where PyTorch's
    native backward is accurate; kassay flags it, rightly). The standard fused backward works on
    xhat = (x - mu) * rstd, which is O(1), instead.
    """

    @staticmethod
    def forward(ctx, x, w, b, eps):
        xf = x.float()
        n = xf.shape[-1]
        s = torch.zeros(xf.shape[:-1] + (1,), dtype=xf.dtype, device=xf.device)
        for a, e in _chunks(n):
            s = s + xf[..., a:e].sum(-1, keepdim=True)
        xc = xf - s / n
        ss = torch.zeros_like(s)
        for a, e in _chunks(n):
            c = xc[..., a:e]
            ss = ss + (c * c).sum(-1, keepdim=True)
        rstd = torch.rsqrt(ss / n + eps)
        xhat = xc * rstd
        ctx.save_for_backward(xhat, rstd, w)
        ctx.dtypes = (x.dtype, w.dtype, b.dtype)
        return (xhat * w.float() + b.float()).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        xhat, rstd, w = ctx.saved_tensors
        gf = g.float()
        wg = gf * w.float()
        dx = rstd * (wg - wg.mean(-1, keepdim=True) - xhat * (wg * xhat).mean(-1, keepdim=True))
        lead = tuple(range(gf.dim() - 1))
        dw, db = (gf * xhat).sum(lead), gf.sum(lead)
        return dx.to(ctx.dtypes[0]), dw.to(ctx.dtypes[1]), db.to(ctx.dtypes[2]), None


def layer_norm_hand(x, w, b, eps):
    return _LayerNorm.apply(x, w, b, eps)


# --- SwiGLU
def swiglu_eager(a, b):
    return (F.silu(a.float()) * b.float()).to(a.dtype)


class _SwiGLU(torch.autograd.Function):
    """Fused-kernel style: fp32 math, explicit backward.

    Plain autograd through a * sigmoid(a) * b is not a correct candidate: its backward forms
    (g * b * a) * sigmoid'(a), which is inf * 0 = NaN at |a|, |b| ~ 1e19, where the true
    gradient is finite. kassay flags that, rightly, so the hand-written version groups silu'(a) first.
    """

    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        af = a.float()
        return (af * torch.sigmoid(af) * b.float()).to(a.dtype)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        af, bf, gf = a.float(), b.float(), g.float()
        sig = torch.sigmoid(af)
        dsilu = sig * (1.0 + af * (1.0 - sig))
        return (gf * bf * dsilu).to(a.dtype), (gf * af * sig).to(b.dtype)


def swiglu_hand(a, b):
    return _SwiGLU.apply(a, b)


# --- GeGLU (tanh approximation)
def geglu_eager(a, b):
    return (F.gelu(a.float(), approximate="tanh") * b.float()).to(a.dtype)


_K, _C = math.sqrt(2.0 / math.pi), 0.044715


def _gelu_tanh(af):
    return 0.5 * af * (1.0 + torch.tanh(_K * (af + _C * af * af * af)))


class _GeGLU(torch.autograd.Function):
    """Explicit tanh-GELU formula with a hand-written backward.

    Plain autograd through the formula multiplies (1 - tanh^2) = 0 by an overflowed a^2 or
    g * b * a term (NaN at |a| ~ 1e19, see _SwiGLU). The derivative's second term is below
    1e-30 for |a| > 10, so it is evaluated at a clamped to [-10, 10].
    """

    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return (_gelu_tanh(a.float()) * b.float()).to(a.dtype)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        af, bf, gf = a.float(), b.float(), g.float()
        ac = af.clamp(-10.0, 10.0)
        t = torch.tanh(_K * (ac + _C * ac * ac * ac))
        dgelu = 0.5 * (1.0 + t) + 0.5 * ac * (1.0 - t * t) * _K * (1.0 + 3.0 * _C * ac * ac)
        return (gf * bf * dgelu).to(a.dtype), (gf * _gelu_tanh(af)).to(b.dtype)


def geglu_hand(a, b):
    return _GeGLU.apply(a, b)


# --- Softmax over the last dim
def softmax_eager(x):
    return torch.softmax(x.float(), dim=-1).to(x.dtype)


def softmax_online(x):
    """Online (flash-style) softmax: running max and rescaled running sum over chunks."""
    xf = x.float()
    m = torch.full(xf.shape[:-1] + (1,), float("-inf"), dtype=xf.dtype, device=xf.device)
    s = torch.zeros_like(m)
    for a, e in _chunks(xf.shape[-1]):
        c = xf[..., a:e]
        # Detached: the result doesn't depend on the max, so its true gradient is exactly 0 (see
        # examples/softmax.py). An early draft that masked ties without detaching got wrong gradients.
        m_new = torch.maximum(m, c.amax(-1, keepdim=True)).detach()
        # m == m_new == -inf (row all -inf so far) would give exp(nan); the running sum is 0 there anyway.
        s = s * torch.exp(torch.where(m == float("-inf"), torch.zeros_like(m), m - m_new)) + torch.exp(c - m_new).sum(-1, keepdim=True)
        m = m_new
    return (torch.exp(xf - m) / s).to(x.dtype)


# --- ReLU^2
def relu_squared_eager(x):
    return F.relu(x.float()).pow(2).to(x.dtype)


def relu_squared_hand(x):
    r = x.float().clamp_min(0)
    return (r * r).to(x.dtype)


# --- DyT
def dyt_eager(x, alpha, gamma, beta):
    return (gamma.float() * torch.tanh(alpha.float() * x.float()) + beta.float()).to(x.dtype)


def dyt_hand(x, alpha, gamma, beta):
    return torch.addcmul(beta.float(), gamma.float(), torch.tanh(x.float() * alpha.float())).to(x.dtype)


@dataclass
class Op:
    reference: Callable
    inputs: list
    eager: Callable
    handwritten: Callable
    kwargs: dict = field(default_factory=dict)
    grad: bool = True  # every op here is differentiable


OPS: dict[str, Op] = {
    # examples/
    "examples.rmsnorm": Op(ex_rms.reference, ex_rms.SPEC["inputs"], ex_rms.rmsnorm_correct, rmsnorm_hand, ex_rms.SPEC["kwargs"]),
    "examples.softmax": Op(ex_softmax.reference, [liger.X], ex_softmax.softmax_stable, softmax_online),
    # problems/
    "problems.rmsnorm": Op(prob_rms.reference, prob_rms.inputs, rmsnorm_eager, rmsnorm_hand, prob_rms.kwargs),
    "problems.softmax": Op(prob_softmax.reference, prob_softmax.inputs, softmax_eager, softmax_online),
    # audit/liger_refs.py
    "liger.rms_norm_llama": Op(liger.ref_rms_llama, [liger.X, liger.W], rms_llama_eager, rms_llama_hand, {"eps": liger.EPS}),
    "liger.rms_norm_gemma": Op(liger.ref_rms_gemma, [liger.X, liger.W], rms_gemma_eager, rms_gemma_hand, {"eps": liger.EPS}),
    "liger.layer_norm": Op(liger.ref_layer_norm, [liger.X, liger.W, liger.W], layer_norm_eager, layer_norm_hand, {"eps": liger.EPS}),
    "liger.swiglu": Op(liger.ref_swiglu, [liger.X, liger.X], swiglu_eager, swiglu_hand),
    "liger.geglu": Op(liger.ref_geglu, [liger.X, liger.X], geglu_eager, geglu_hand),
    "liger.softmax": Op(liger.ref_softmax, [liger.X], softmax_eager, softmax_online),
    "liger.relu_squared": Op(liger.ref_relu_squared, [liger.X], relu_squared_eager, relu_squared_hand),
    "liger.dyt": Op(liger.ref_dyt, liger.DYT_INPUTS, dyt_eager, dyt_hand),
}

# Candidates handed to judge() by test_known_good_judge.py, keyed by (op, variant, device): judge()
# loads a candidate from a file, and the shim it loads looks the function up here.
CANDIDATES: dict = {}
