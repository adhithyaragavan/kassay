"""Softmax over the last dim: the example of docs/writing-a-reference.md."""

import torch

from kassay import T, upcast


def reference(x):
    """x: (B, N). Softmax over N, in x's dtype."""
    return torch.softmax(upcast(x), dim=-1).to(x.dtype)


inputs = [T("B", "N")]
dtypes = [torch.float32, torch.float16, torch.bfloat16]
bench_dims = {"B": 4096, "N": 4096}  # the shape speed is measured at
forbidden_ops = ["aten::_softmax"]  # the task is to write the softmax, not to call torch's
