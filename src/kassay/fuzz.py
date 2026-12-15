"""Generate adversarial test cases from a Problem."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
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
        shapes = ", ".join(f"{tuple(a.shape)}{'' if a.is_contiguous() else ' strided'}" for a in self.args if isinstance(a, torch.Tensor))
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


def _make_tensor(
    spec: TensorSpec, dims: dict[str, int], dtype: torch.dtype, kind: str, gen: torch.Generator, base: torch.Tensor | None = None
) -> torch.Tensor:
    """base: the values to start from (Problem.sample), instead of drawing them."""
    dtype = spec.dtype or dtype
    shape = [dims[d] if isinstance(d, str) else d for d in spec.shape]
    if base is not None and list(base.shape) != shape:
        raise ValueError(f"sampled input has shape {tuple(base.shape)}, expected {tuple(shape)}")

    if not dtype.is_floating_point:
        if base is not None:
            return base.to(dtype).clone()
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
    elif base is not None:
        x = torch.zeros(alloc_shape, dtype=torch.float64)
        (x[..., ::2] if noncontig else x).copy_(base)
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
    if problem.sample is not None:
        n = max(1, budget // max(1, len(problem.dtypes)))
        return [make_case(problem, "random", dtype, {}, seed=rng.randrange(1 << 62)) for dtype in problem.dtypes for _ in range(n)]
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


def make_case(problem: Problem, kind: str, dtype: torch.dtype, dims: dict[str, int], seed: int = 0) -> Case:
    """One case of the given kind at the given sizes (same layouts and special values as generate_cases)."""
    gen = torch.Generator().manual_seed(seed)
    bases = problem.sample(seed) if problem.sample is not None else [None] * len(problem.inputs)
    return Case(kind, dtype, dict(dims), [_make_tensor(spec, dims, dtype, kind, gen, b) for spec, b in zip(problem.inputs, bases)])


# Sizes for off_pool_cases(): common model dimensions missing from DEFAULT_SIZE_POOL.
MODEL_SIZES: tuple[int, ...] = (96, 384, 512, 768, 1536, 2048, 2560, 3072, 4096, 5120, 8192, 11008, 14336)
OFF_POOL_KINDS = ("random", "random", "zeros", "tiny_magnitude", "large_magnitude", "special_values", "noncontiguous")
OFF_POOL_MAX_NUMEL = 1 << 20


def _off_pool_size(rng: random.Random) -> int:
    if rng.random() < 0.5:
        return rng.choice(MODEL_SIZES)
    while True:
        n = int(2 ** rng.uniform(1, 13))  # log-uniform over 2..8192
        if n not in DEFAULT_SIZE_POOL:
            return n


def off_pool_cases(problem: Problem, seed: int, max_numel: int = OFF_POOL_MAX_NUMEL) -> list[Case]:
    """Cases at sizes outside the public DEFAULT_SIZE_POOL, drawn from the seed: model dimensions
    and log-uniform random sizes, one case of each kind in OFF_POOL_KINDS per dtype, so a kernel
    can't pass by being right only on the published sizes.

    Only symbols with no pool of their own move off the pool: a problem's `dims` are part of the
    kernel's contract (as in shrink()). Returns [] if every symbol has one."""
    symbols = sorted({s for spec in problem.inputs for s in spec.symbols()})
    open_symbols = [s for s in symbols if s not in problem.dims]
    if not open_symbols:
        return []
    rng = random.Random(f"kassay.off_pool/{seed}")
    cases = []
    for k, dtype in enumerate(problem.dtypes):
        for j, kind in enumerate(OFF_POOL_KINDS):
            for _ in range(200):
                dims = {s: rng.choice(list(problem.dims[s])) if s in problem.dims else _off_pool_size(rng) for s in symbols}
                if _numel(problem, dims) <= max_numel:
                    break
            else:
                continue
            cases.append(make_case(problem, kind, dtype, dims, seed=(seed * 1_000_003 + 101 * k + j) % (1 << 62)))
    return cases


def shrink(problem: Problem, case: Case, still_fails: Callable[[Case], bool], seed: int = 0, max_attempts: int = 32) -> Case:
    """Greedily lower each symbolic dim to the smallest size in its pool for which the case still fails.

    Only sizes from the dim's pool are tried (not halvings): a pool the user narrowed, say to powers
    of two, is part of the kernel's contract, and a repro outside it would be a false alarm.
    Returns `case` itself if nothing smaller fails. Fixed-size (int) dims never change.
    """
    best, tried = case, {tuple(sorted(case.dims.items()))}
    changed = True
    while changed:
        changed = False
        for s in sorted(best.dims):
            for size in sorted(v for v in problem.dims.get(s, DEFAULT_SIZE_POOL) if v < best.dims[s]):
                dims = {**best.dims, s: size}
                key = tuple(sorted(dims.items()))
                if key in tried:
                    continue
                if len(tried) > max_attempts:
                    return best
                tried.add(key)
                smaller = make_case(problem, case.kind, case.dtype, dims, seed)
                if still_fails(smaller):
                    best, changed = smaller, True
                    break
    return best
