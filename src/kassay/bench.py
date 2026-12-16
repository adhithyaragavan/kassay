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


def _time_call(fn, args, kwargs, device: str, flush) -> tuple[float, float | None, object]:
    """One call: (synced ms, CUDA-event ms or None, output). The caller has refilled the inputs."""
    if flush is not None:
        flush()
    _sync(device)
    if device.startswith("cuda"):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        out = fn(*args, **kwargs)
        end.record()
        torch.cuda.synchronize()  # every stream, not just the current one
        return (time.perf_counter() - t0) * 1e3, start.elapsed_time(end), out
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    _sync(device)
    return (time.perf_counter() - t0) * 1e3, None, out


def time_samples(fn, args, kwargs, device: str, warmup: int = 10, reps: int = 50, before=None, after=None) -> Samples:
    """Time `reps` calls after `warmup` calls.

    before(i) runs before call i (e.g. refilling the inputs) and after(i, out) after it (e.g. keeping
    the output), both outside the timed region."""
    flush = _l2_flusher(device)
    s = Samples(event=[] if device.startswith("cuda") else None)
    for i in range(warmup + reps):
        if before is not None:
            before(i)
        ms, ev, out = _time_call(fn, args, kwargs, device, flush)
        if i >= warmup:
            s.times.append(ms)
            if ev is not None:
                s.event.append(ev)
        if after is not None:
            after(i, out)
    return s


def time_pair(fa, fb, args, kwargs, device: str, warmup: int = 10, reps: int = 50, before=None, after_a=None, after_b=None):
    """time_samples for two functions with their calls interleaved in ABBA order (a b, b a, a b, ...),
    each after its own before(i): drift during timing (clock speed, heat, other load) hits both alike,
    and so does being first or second in a pair. Timed one loop after the other, or always a then b,
    a function timed against itself in a fresh process came out about 1.1x on CPU (the second of each
    pair was slower). Returns (Samples of fa, Samples of fb)."""
    flush = _l2_flusher(device)
    cuda = device.startswith("cuda")
    sa, sb = Samples(event=[] if cuda else None), Samples(event=[] if cuda else None)
    for i in range(warmup + reps):
        pair = ((fa, sa, after_a), (fb, sb, after_b))
        for fn, s, after in pair if i % 2 == 0 else pair[::-1]:
            if before is not None:
                before(i)
            ms, ev, out = _time_call(fn, args, kwargs, device, flush)
            if i >= warmup:
                s.times.append(ms)
                if ev is not None:
                    s.event.append(ev)
            if after is not None:
                after(i, out)
    return sa, sb


def time_fn(fn, args, kwargs, device: str, warmup: int = 10, reps: int = 50, before=None, after=None) -> float:
    """Median time in milliseconds of the `reps` calls after `warmup` calls (time_samples)."""
    return time_samples(fn, args, kwargs, device, warmup, reps, before, after).median
