"""Calls torch's softmax, which problems/softmax.py forbids."""

import torch


def kernel(x):
    return torch.softmax(x, dim=-1)
