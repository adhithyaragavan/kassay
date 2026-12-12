"""Minimal, honest timing: warmup, device sync, median of repeats."""

from __future__ import annotations

import statistics
import time

import torch


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def time_fn(fn, args, kwargs, device: str, warmup: int = 10, reps: int = 50, before=None, after=None) -> float:
    """Median wall time in milliseconds of the `reps` calls after `warmup` calls.

    before(i) runs before call i (e.g. refilling the inputs) and after(i, out) after it (e.g. checking
    the output), both outside the timed region."""
    times = []
    for i in range(warmup + reps):
        if before is not None:
            before(i)
            _sync(device)
        if device.startswith("cuda"):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = fn(*args, **kwargs)
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
        else:
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            _sync(device)
            ms = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            times.append(ms)
        if after is not None:
            after(i, out)
    return statistics.median(times)
