"""Record the aten ops a function runs, to see whether a candidate just replays the reference.

A TorchDispatchMode sees every aten op with its tensor arguments. The reference's trace is recorded
before the candidate is imported; the candidate's on a fresh copy of the same inputs. If every
compute op of the reference appears in the candidate's trace, in order and with the same shapes and
dtypes, the candidate is doing the reference's work with the reference's ops.

Ops that move or reshape data (views, copies, casts, allocations) are left out of the reference's
trace: an honest kernel needs them too. Kernels that don't go through aten (Triton, CUDA via
load_inline) show only their allocations. A custom op is seen as one op, not what runs inside it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

# Ops that don't compute anything new: layout, copies, casts, allocation, scalar reads.
NON_COMPUTE = frozenset(
    "aten::" + n
    for n in (
        "_to_copy to clone copy_ detach alias lift_fresh _local_scalar_dense item view _unsafe_view reshape _reshape_alias "
        "view_as expand expand_as t transpose permute unsqueeze squeeze slice select as_strided contiguous narrow flatten "
        "unflatten split split_with_sizes chunk unbind empty empty_like empty_strided new_empty new_empty_strided zeros "
        "zeros_like new_zeros ones ones_like new_ones full full_like new_full fill_ zero_ scalar_tensor resize_ "
        "_has_compatible_shallow_copy_type set_ _conj _neg_view resolve_conj resolve_neg"
    ).split()
)


@dataclass(frozen=True)
class OpCall:
    op: str  # e.g. "aten::mean.dim"
    args: tuple  # (shape, dtype) of every tensor argument, in order

    @property
    def packet(self) -> str:
        """The op without its overload: "aten::mean"."""
        return self.op.split(".")[0]

    def __str__(self) -> str:
        return f"{self.op}({', '.join(f'{list(s)}:{d}' for s, d in self.args)})"


class _Recorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls: list[OpCall] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        flat, _ = tree_flatten((args, kwargs))
        sig = tuple((tuple(a.shape), str(a.dtype).replace("torch.", "")) for a in flat if isinstance(a, torch.Tensor))
        self.calls.append(OpCall(func.name(), sig))
        return func(*args, **kwargs)


def record(fn, args, kwargs=None) -> tuple[list[OpCall], object]:
    """Run fn(*args, **kwargs) and return (the aten ops it ran, its output)."""
    rec = _Recorder()
    with rec:
        out = fn(*args, **(kwargs or {}))
    return rec.calls, out


def compute_ops(calls: list[OpCall]) -> list[OpCall]:
    return [c for c in calls if c.packet not in NON_COMPUTE]


def contains_in_order(needle: list[OpCall], haystack: list[OpCall]) -> bool:
    """True if every call of `needle` appears in `haystack`, in the same order (gaps allowed)."""
    it = iter(haystack)
    return all(any(c == h for h in it) for c in needle)


def forbidden(calls: list[OpCall], ops) -> list[str]:
    """The calls that run a forbidden op ("aten::mm" matches every overload, "aten::mm.out" only that one)."""
    ops = set(ops)
    return [str(c) for c in calls if c.op in ops or c.packet in ops]
