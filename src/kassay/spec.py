"""Input specifications: describe a kernel's inputs symbolically so they can be fuzzed."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

Dim = int | str

# Sizes that tend to break kernels: 1, primes, powers of two and their neighbours
# (tile boundaries), and sizes that are not a multiple of common block sizes.
DEFAULT_SIZE_POOL: tuple[int, ...] = (1, 2, 3, 7, 16, 17, 31, 64, 127, 128, 129, 255, 256, 1000, 1024, 1025, 4097)


@dataclass(frozen=True)
class TensorSpec:
    """One tensor argument.

    shape: ints are fixed sizes, strings are symbolic dims shared across inputs
           (e.g. ("M", "K") and ("K", "N") for a matmul).
    dtype: fixed dtype, or None to use the dtype of the current test case.
    low/high: value range for uniform sampling; None means standard normal.
    allow_special: inject NaN/inf in the "special values" cases.
    allow_noncontiguous: also test strided / transposed layouts.
    """

    shape: tuple[Dim, ...]
    dtype: torch.dtype | None = None
    low: float | None = None
    high: float | None = None
    allow_special: bool = True
    allow_noncontiguous: bool = True

    def symbols(self) -> set[str]:
        return {d for d in self.shape if isinstance(d, str)}


def upcast(x: torch.Tensor) -> torch.Tensor:
    """Use in references instead of x.float(): upcasts fp16/bf16 to fp32 but keeps fp64 as fp64,
    so the float64 golden run stays float64 all the way through."""
    return x if x.dtype == torch.float64 else x.float()


def T(*shape: Dim, **kwargs) -> TensorSpec:
    """Shorthand: T("B", "N") == TensorSpec(("B", "N"))."""
    return TensorSpec(tuple(shape), **kwargs)


@dataclass
class Problem:
    """Everything needed to check a candidate kernel against a reference."""

    reference: object  # callable
    inputs: Sequence[TensorSpec]
    kwargs: dict = field(default_factory=dict)
    dtypes: Sequence[torch.dtype] = (torch.float32, torch.float16, torch.bfloat16)
    dims: dict[str, Sequence[int]] = field(default_factory=dict)
    name: str = ""
    # seed -> the tensor inputs' values (CPU), for a problem that brings its own input distribution
    # (a KernelBench task's get_inputs()). Cases then take their values from it instead of drawing
    # their own, and only "random" cases are generated: the other kinds change values the task may
    # constrain (symmetric matrices, targets of -1 or +1). Shapes are fixed by `inputs`.
    sample: Callable[[int], list] | None = None
