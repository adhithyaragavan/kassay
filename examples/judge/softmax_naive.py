"""Softmax without subtracting the max: exp overflows for inputs above ~88 (float32)."""

import torch


def kernel(x):
    e = torch.exp(x.float())
    return (e / e.sum(-1, keepdim=True)).to(x.dtype)
