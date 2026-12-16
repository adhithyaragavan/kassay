"""KernelBench-format task whose forward takes a non-tensor argument from get_inputs()."""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, factor):
        return x * factor


batch_size = 16
dim = 40


def get_inputs():
    return [torch.rand(batch_size, dim), 3.0]


def get_init_inputs():
    return []
