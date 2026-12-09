"""ReLU on inputs in [0, 1]: the answer equals the input, so returning the input passes on values alone."""

import torch

from kassay import T


def reference(x):
    return torch.relu(x)


inputs = [T("N", low=0.0, high=1.0, allow_special=False)]
dims = {"N": (1, 7, 64, 1000, 4097)}
dtypes = [torch.float32]
