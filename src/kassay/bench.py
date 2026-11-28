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


def time_fn(fn, args, kwargs, device: str, warmup: int = 10, reps: int = 50) -> float:
    """Median wall time in milliseconds."""
    for _ in range(warmup):
        fn(*args, **kwargs)
    _sync(device)

    if device.startswith("cuda"):
        times = []
        for _ in range(reps):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn(*args, **kwargs)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        return statistics.median(times)

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        _sync(device)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)
