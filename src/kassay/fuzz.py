"""Generate adversarial test cases from a Problem."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from .spec import DEFAULT_SIZE_POOL, Problem, TensorSpec

KINDS = ("random", "edge_size", "noncontiguous", "special_values", "large_magnitude", "tiny_magnitude", "zeros")


@dataclass
class Case:
    kind: str
    dtype: torch.dtype
    dims: dict[str, int]
    args: list  # CPU tensors (possibly non-contiguous views)

    def describe(self) -> str:
        shapes = ", ".join(
            f"{tuple(a.shape)}{'' if a.is_contiguous() else ' strided'}" for a in self.args if isinstance(a, torch.Tensor)
        )
        return f"{self.kind} {str(self.dtype).replace('torch.', '')} [{shapes}]"


def _numel(problem: Problem, dims: dict[str, int]) -> int:
    total = 0
    for spec in problem.inputs:
        total += math.prod(dims[d] if isinstance(d, str) else d for d in spec.shape)
    return total


def _sample_dims(problem: Problem, rng: random.Random, max_numel: int, force: dict[str, int] | None = None) -> dict[str, int]:
    symbols = sorted({s for spec in problem.inputs for s in spec.symbols()})
    for _ in range(200):
        dims = {s: rng.choice(list(problem.dims.get(s, DEFAULT_SIZE_POOL))) for s in symbols}
        if force:
            dims.update(force)
        if _numel(problem, dims) <= max_numel:
            return dims
    # Fall back to the smallest sizes.
    dims = {s: min(problem.dims.get(s, DEFAULT_SIZE_POOL)) for s in symbols}
    if force:
        dims.update(force)
    return dims


def _make_tensor(spec: TensorSpec, dims: dict[str, int], dtype: torch.dtype, kind: str, gen: torch.Generator) -> torch.Tensor:
    dtype = spec.dtype or dtype
    shape = [dims[d] if isinstance(d, str) else d for d in spec.shape]

    if not dtype.is_floating_point:
        lo = int(spec.low) if spec.low is not None else -100
        hi = int(spec.high) if spec.high is not None else 100
        if dtype == torch.bool:
            return torch.randint(0, 2, shape, generator=gen).bool()
        return torch.randint(lo, hi, shape, generator=gen, dtype=torch.int64).to(dtype)

    noncontig = kind == "noncontiguous" and spec.allow_noncontiguous and len(shape) >= 1
    alloc_shape = list(shape)
    if noncontig:
        alloc_shape[-1] *= 2  # we will take every other element

    if kind == "zeros":
        x = torch.zeros(alloc_shape, dtype=torch.float64)
    elif spec.low is not None and spec.high is not None:
        x = torch.rand(alloc_shape, generator=gen, dtype=torch.float64) * (spec.high - spec.low) + spec.low
    else:
        x = torch.randn(alloc_shape, generator=gen, dtype=torch.float64)

    finfo = torch.finfo(dtype)
    if kind == "large_magnitude" and spec.low is None:
        # Large enough that squaring in the input dtype overflows (x^2 > max),
        # small enough that the values themselves are representable.
        x = x * (math.sqrt(finfo.max) * 2)
    elif kind == "tiny_magnitude" and spec.low is None:
        x = x * (finfo.tiny * 16)

    x = x.to(dtype)

    if kind == "special_values" and spec.allow_special and x.numel() > 0:
        flat = x.view(-1)
        n = max(1, flat.numel() // 64)
        idx = torch.randint(0, flat.numel(), (3 * n,), generator=gen)
        flat[idx[:n]] = float("nan")
        flat[idx[n : 2 * n]] = float("inf")
        flat[idx[2 * n :]] = float("-inf")

    if noncontig:
        x = x[..., ::2]
    return x


def generate_cases(problem: Problem, budget: int = 64, seed: int = 0, max_numel: int = 1 << 22) -> list[Case]:
    """Deterministically generate about `budget` cases spread across dtypes and kinds."""
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    symbols = sorted({s for spec in problem.inputs for s in spec.symbols()})

    plan: list[tuple[str, dict[str, int] | None]] = []
    # Every edge size for every symbol at least once.
    for s in symbols:
        for size in problem.dims.get(s, DEFAULT_SIZE_POOL):
            plan.append(("edge_size", {s: size}))
    for kind in ("noncontiguous", "special_values", "large_magnitude", "tiny_magnitude", "zeros"):
        plan += [(kind, None)] * 2

    per_dtype = max(len(plan), budget // max(1, len(problem.dtypes)))
    plan += [("random", None)] * max(4, per_dtype - len(plan))

    cases = []
    for dtype in problem.dtypes:
        for kind, force in plan:
            dims = _sample_dims(problem, rng, max_numel, force)
            args = [_make_tensor(spec, dims, dtype, kind, gen) for spec in problem.inputs]
            cases.append(Case(kind, dtype, dims, args))
    return cases
