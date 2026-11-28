"""Check Liger-Kernel's Triton ops (forward and backward) against PyTorch references.

Needs an NVIDIA GPU:
    pip install liger-kernel
    kassay run audit/liger.py --grad --dtypes float32,float16 --json-out liger.json

References follow the Hugging Face implementations that Liger patches in.
A failure here is a lead, not a verdict: read the report, reproduce the case by hand,
and check whether the op documents the behaviour before reporting it upstream.
"""

import torch
import torch.nn.functional as F
from liger_kernel.transformers.functional import (
    liger_dyt,
    liger_geglu,
    liger_layer_norm,
    liger_relu_squared,
    liger_rms_norm,
    liger_softmax,
    liger_swiglu,
)

from kassay import T, upcast, verify

EPS = 1e-6
X, W = T("B", "N"), T("N")


# --- RMSNorm, Llama semantics: normalize in fp32, cast to input dtype, then multiply by weight.
def ref_rms_llama(x, w, eps):
    h = upcast(x)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(x.dtype)


@verify(reference=ref_rms_llama, inputs=[X, W], kwargs={"eps": EPS})
def rms_norm_llama(x, w, eps):
    return liger_rms_norm(x, w, eps, offset=0.0, casting_mode="llama", in_place=False)


# --- RMSNorm, Gemma semantics: everything in fp32, weight is used as (1 + w).
def ref_rms_gemma(x, w, eps):
    h = upcast(x)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * (1.0 + upcast(w))).to(x.dtype)


@verify(reference=ref_rms_gemma, inputs=[X, W], kwargs={"eps": EPS})
def rms_norm_gemma(x, w, eps):
    return liger_rms_norm(x, w, eps, offset=1.0, casting_mode="gemma", in_place=False)


# --- LayerNorm
def ref_layer_norm(x, w, b, eps):
    return F.layer_norm(upcast(x), (x.shape[-1],), upcast(w), upcast(b), eps).to(x.dtype)


@verify(reference=ref_layer_norm, inputs=[X, W, W], kwargs={"eps": EPS})
def layer_norm(x, w, b, eps):
    return liger_layer_norm(x, w, b, eps)


# --- SwiGLU / GeGLU (gated MLP activations)
def ref_swiglu(a, b):
    return (F.silu(upcast(a)) * upcast(b)).to(a.dtype)


@verify(reference=ref_swiglu, inputs=[X, X])
def swiglu(a, b):
    return liger_swiglu(a, b)


def ref_geglu(a, b):
    return (F.gelu(upcast(a), approximate="tanh") * upcast(b)).to(a.dtype)


@verify(reference=ref_geglu, inputs=[X, X])
def geglu(a, b):
    return liger_geglu(a, b)


# --- Softmax over the last dim
def ref_softmax(x):
    return torch.softmax(upcast(x), dim=-1).to(x.dtype)


@verify(reference=ref_softmax, inputs=[X])
def softmax(x):
    return liger_softmax(x)


# --- ReLU^2
def ref_relu_squared(x):
    return F.relu(upcast(x)).pow(2).to(x.dtype)


@verify(reference=ref_relu_squared, inputs=[X])
def relu_squared(x):
    return liger_relu_squared(x)


# --- Dynamic Tanh (DyT): gamma * tanh(alpha * x) + beta
def ref_dyt(x, alpha, gamma, beta):
    return (upcast(gamma) * torch.tanh(upcast(alpha) * upcast(x)) + upcast(beta)).to(x.dtype)


@verify(reference=ref_dyt, inputs=[X, T(1, low=0.1, high=1.0, allow_special=False), W, W])
def dyt(x, alpha, gamma, beta):
    return liger_dyt(x, alpha, gamma, beta)
