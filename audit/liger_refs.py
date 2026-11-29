"""PyTorch references for the ops in audit/liger.py, importable without liger-kernel installed.

They live here (not in liger.py) so tests/known_good/ checks correct implementations against
exactly the references the audit uses. References follow the Hugging Face implementations that
Liger patches in.
"""

import torch
import torch.nn.functional as F

from kassay import T, upcast

EPS = 1e-6
X, W = T("B", "N"), T("N")
DYT_INPUTS = [X, T(1, low=0.1, high=1.0, allow_special=False), W, W]


# --- RMSNorm, Llama semantics: normalize in fp32, cast to input dtype, then multiply by weight.
def ref_rms_llama(x, w, eps):
    h = upcast(x)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(x.dtype)


# --- RMSNorm, Gemma semantics: everything in fp32, weight is used as (1 + w).
def ref_rms_gemma(x, w, eps):
    h = upcast(x)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * (1.0 + upcast(w))).to(x.dtype)


# --- LayerNorm
def ref_layer_norm(x, w, b, eps):
    return F.layer_norm(upcast(x), (x.shape[-1],), upcast(w), upcast(b), eps).to(x.dtype)


# --- SwiGLU / GeGLU (gated MLP activations)
def ref_swiglu(a, b):
    return (F.silu(upcast(a)) * upcast(b)).to(a.dtype)


def ref_geglu(a, b):
    return (F.gelu(upcast(a), approximate="tanh") * upcast(b)).to(a.dtype)


# --- Softmax over the last dim
def ref_softmax(x):
    return torch.softmax(upcast(x), dim=-1).to(x.dtype)


# --- ReLU^2
def ref_relu_squared(x):
    return F.relu(upcast(x)).pow(2).to(x.dtype)


# --- Dynamic Tanh (DyT): gamma * tanh(alpha * x) + beta
def ref_dyt(x, alpha, gamma, beta):
    return (upcast(gamma) * torch.tanh(upcast(alpha) * upcast(x)) + upcast(beta)).to(x.dtype)
