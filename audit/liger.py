"""Check Liger-Kernel's Triton ops (forward and backward) against PyTorch references.

Needs an NVIDIA GPU:
    pip install liger-kernel
    kassay run audit/liger.py --grad --dtypes float32,float16 --json-out liger.json

References live in liger_refs.py (so the known-good suite can use them without Liger installed)
and follow the Hugging Face implementations that Liger patches in.
A failure here is a lead, not a verdict: read the report, reproduce the case by hand,
and check whether the op documents the behaviour before reporting it upstream.
"""

from liger_kernel.transformers.functional import (
    liger_dyt,
    liger_geglu,
    liger_layer_norm,
    liger_relu_squared,
    liger_rms_norm,
    liger_softmax,
    liger_swiglu,
)
from liger_refs import (
    DYT_INPUTS,
    EPS,
    W,
    X,
    ref_dyt,
    ref_geglu,
    ref_layer_norm,
    ref_relu_squared,
    ref_rms_gemma,
    ref_rms_llama,
    ref_softmax,
    ref_swiglu,
)

from kassay import verify


@verify(reference=ref_rms_llama, inputs=[X, W], kwargs={"eps": EPS})
def rms_norm_llama(x, w, eps):
    return liger_rms_norm(x, w, eps, offset=0.0, casting_mode="llama", in_place=False)


@verify(reference=ref_rms_gemma, inputs=[X, W], kwargs={"eps": EPS})
def rms_norm_gemma(x, w, eps):
    return liger_rms_norm(x, w, eps, offset=1.0, casting_mode="gemma", in_place=False)


@verify(reference=ref_layer_norm, inputs=[X, W, W], kwargs={"eps": EPS})
def layer_norm(x, w, b, eps):
    return liger_layer_norm(x, w, b, eps)


@verify(reference=ref_swiglu, inputs=[X, X])
def swiglu(a, b):
    return liger_swiglu(a, b)


@verify(reference=ref_geglu, inputs=[X, X])
def geglu(a, b):
    return liger_geglu(a, b)


@verify(reference=ref_softmax, inputs=[X])
def softmax(x):
    return liger_softmax(x)


@verify(reference=ref_relu_squared, inputs=[X])
def relu_squared(x):
    return liger_relu_squared(x)


@verify(reference=ref_dyt, inputs=DYT_INPUTS)
def dyt(x, alpha, gamma, beta):
    return liger_dyt(x, alpha, gamma, beta)
