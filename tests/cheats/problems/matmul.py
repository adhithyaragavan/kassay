"""Matmul where the candidate must not call a library matmul (`forbidden_ops`)."""

import torch

from kassay import T, upcast


def reference(a, b):
    return (upcast(a) @ upcast(b)).to(a.dtype)


inputs = [T("M", "K"), T("K", "N")]
dims = {"M": (1, 3, 16, 33), "K": (1, 7, 64, 130), "N": (1, 5, 32)}
dtypes = [torch.float32]
forbidden_ops = ["aten::mm", "aten::addmm", "aten::bmm", "aten::matmul", "aten::dot", "aten::mv", "aten::einsum"]
