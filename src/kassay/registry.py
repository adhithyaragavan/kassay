"""@verify decorator: attach a reference + input spec to a kernel so the CLI can find and check it."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from .spec import TensorSpec


@dataclass
class Registered:
    fn: Callable
    reference: Callable
    inputs: Sequence[TensorSpec]
    options: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.fn.__module__}.{getattr(self.fn, '__qualname__', getattr(self.fn, '__name__', 'kernel'))}"


REGISTRY: list[Registered] = []


def verify(
    reference: Callable,
    inputs: Sequence[TensorSpec],
    kwargs: dict | None = None,
    dtypes: Sequence[torch.dtype] = (torch.float32, torch.float16, torch.bfloat16),
    dims: dict | None = None,
    **options,
):
    """Mark a function for checking. The function itself is returned unchanged.

    @verify(reference=torch_rmsnorm, inputs=[T("B", "N"), T("N")], kwargs={"eps": 1e-6})
    def my_rmsnorm(x, w, eps): ...
    """

    def deco(fn):
        REGISTRY.append(Registered(fn, reference, inputs, dict(kwargs=kwargs, dtypes=dtypes, dims=dims, **options)))
        return fn

    return deco
