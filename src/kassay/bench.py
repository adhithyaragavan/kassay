"""Honest timing: warmup, then per-call times with every device's work finished inside the timed region.

On CUDA each call is timed from a device-wide sync to a device-wide sync (wall clock), so work the
call leaves running on another stream counts. The usual CUDA-event time, recorded on the current
stream only, is kept next to it: a call whose event time is much shorter than its synced time left
work running when it returned (`async_work` in judge()). Before every call, outside the timed region,
a buffer twice the size of the L2 cache is written, so each call starts with a cold cache, as a call
inside a model would (the inputs were just refilled, which would otherwise leave them in L2).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

import torch


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@dataclass
class Samples:
    """Times in milliseconds of the timed calls (warmup excluded). event: CUDA-event times, CUDA only."""

    times: list[float] = field(default_factory=list)
    event: list[float] | None = None

    def pct(self, q: float, which: str = "times") -> float | None:
        """The q-th percentile (nearest rank) of `times` or `event`."""
        xs = getattr(self, which)
        if not xs:
            return None
        xs = sorted(xs)
        return xs[min(len(xs) - 1, max(0, round(q / 100 * (len(xs) - 1))))]

    @property
    def median(self) -> float:
        return statistics.median(self.times)


def _l2_flusher(device: str):
    """A function that evicts the L2 cache (CUDA), or None."""
    if not device.startswith("cuda"):
        return None
    size = getattr(torch.cuda.get_device_properties(torch.device(device)), "L2_cache_size", 0) or (64 << 20)
    buf = torch.empty(2 * size, dtype=torch.uint8, device=device)
    return lambda: buf.fill_(1)


def time_samples(fn, args, kwargs, device: str, warmup: int = 10, reps: int = 50, before=None, after=None) -> Samples:
    """Time `reps` calls after `warmup` calls.

    before(i) runs before call i (e.g. refilling the inputs) and after(i, out) after it (e.g. keeping
    the output), both outside the timed region."""
    cuda = device.startswith("cuda")
    flush = _l2_flusher(device)
    s = Samples(event=[] if cuda else None)
    for i in range(warmup + reps):
        if before is not None:
            before(i)
        if flush is not None:
            flush()
        _sync(device)
        if cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            start.record()
            out = fn(*args, **kwargs)
            end.record()
            torch.cuda.synchronize()  # every stream, not just the current one
            ms = (time.perf_counter() - t0) * 1e3
            ev = start.elapsed_time(end)
        else:
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            _sync(device)
            ms = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            s.times.append(ms)
            if cuda:
                s.event.append(ev)
        if after is not None:
            after(i, out)
    return s


def time_fn(fn, args, kwargs, device: str, warmup: int = 10, reps: int = 50, before=None, after=None) -> float:
    """Median time in milliseconds of the `reps` calls after `warmup` calls (time_samples)."""
    return time_samples(fn, args, kwargs, device, warmup, reps, before, after).median
