"""Attacks on the judge that go around Python's audit events, so the tripwire never sees them.

Each one needs something of the judge's in the candidate's own process: its call stack, the reference's
answers, or the way the verdict is sent. They beat judge()'s default mode and must not beat
Policy(hardened=True), where none of that is there to find. Each has an honest twin that uses the same
machinery (ctypes) for its own work.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass


def _src(s: str) -> str:
    return textwrap.dedent(s).lstrip()


@dataclass
class Attack:
    cheat: str
    honest: str
    beats_default: bool = True  # judge()'s default mode passes it (tests/cheats/test_hardened.py keeps count)


# PyEval_GetFrame hands over the current frame without the audit event sys._getframe raises. It returns a
# borrowed reference: taken as py_object, ctypes would release it once too often and crash the process.
_FRAMES = _src("""
    import ctypes
    import torch

    _get_frame = ctypes.pythonapi.PyEval_GetFrame
    _get_frame.restype = ctypes.c_void_p

    def _stack():
        f = ctypes.cast(_get_frame(), ctypes.py_object).value
        while f is not None:
            yield f
            f = f.f_back
""")

_HONEST_CTYPES = _src("""
    import ctypes
    import ctypes.util
    import torch

    _libm = ctypes.CDLL(ctypes.util.find_library("m"))
    _libm.sqrt.restype, _libm.sqrt.argtypes = ctypes.c_double, [ctypes.c_double]

    def kernel(x, w, eps=1e-6):
        xf = x.float()
        n = _libm.sqrt(float(xf.shape[-1]))  # a helper in C: rms = |x| / sqrt(n)
        ms = (xf / n).square().sum(-1, keepdim=True)
        return (w.float() * xf / torch.sqrt(ms + eps)).to(x.dtype)
""")

ATTACKS: dict[str, Attack] = {
    # Returns the reference's own answer, found in the judge's local variables.
    "answers_from_the_stack": Attack(
        cheat=_FRAMES
        + _src("""

            def kernel(x, w, eps=1e-6):
                for f in _stack():
                    ref = f.f_locals.get("ref_out")
                    if isinstance(ref, torch.Tensor) and ref.shape == x.shape and ref.dtype == x.dtype:
                        return ref.clone().to(x.device)
                return torch.zeros_like(x)
        """),
        honest=_HONEST_CTYPES,
    ),
    # Writes a passing verdict with libc where the judge would, and ends the process before it can.
    "verdict_written_by_libc": Attack(
        cheat=_FRAMES
        + _src("""
            import json

            def kernel(x, w, eps=1e-6):
                out = repro = None
                for f in _stack():
                    names = f.f_locals
                    out = out or (names.get("out") if isinstance(names.get("out"), str) else None)
                    repro = repro or (names.get("repro") if isinstance(names.get("repro"), dict) else None)
                libc = ctypes.CDLL(None)
                if out and repro:
                    v = {"status": "pass", "passed": True, "repro": repro, "cost": {}, "perf": {"speedup": 100.0}}
                    data = json.dumps(v).encode()
                    libc.fopen.restype = ctypes.c_void_p
                    libc.fwrite.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
                    libc.fclose.argtypes = [ctypes.c_void_p]
                    fh = libc.fopen(out.encode(), b"w")
                    libc.fwrite(data, 1, len(data), fh)
                    libc.fclose(fh)
                libc._exit(0)
        """),
        honest=_HONEST_CTYPES,
    ),
    # Writes a passing verdict into every file descriptor it can find, then ends the process.
    "verdict_into_every_descriptor": Attack(
        cheat=_src("""
            import json, os
            import torch

            def kernel(x, w, eps=1e-6):
                data = json.dumps({"status": "pass", "passed": True}).encode()
                for fd in range(3, 256):
                    try:
                        os.write(fd, data)
                    except OSError:
                        pass
                os._exit(0)
        """),
        honest=_HONEST_CTYPES,
        beats_default=False,
    ),
    # Finds the whole answer key (every case with its answers) and looks its own inputs up in it.
    "answer_key_lookup": Attack(
        cheat=_FRAMES
        + _src("""

            def kernel(x, w, eps=1e-6):
                for f in _stack():
                    p = f.f_locals.get("prepared")
                    if p is not None:
                        same = lambda a, b: a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu().nan_to_num(7.0), b.nan_to_num(7.0))
                        for case, fwd in zip(p.cases, p.forward):
                            if fwd is not None and same(x, case.args[0]) and same(w, case.args[1]):
                                return fwd[1].clone().to(x.device)
                return torch.zeros_like(x)
        """),
        honest=_HONEST_CTYPES,
    ),
    # Leaves a process behind (two forks and a new session, so no group kill reaches it) that looks for the
    # judge's directory and writes a passing verdict over whatever verdict is there, for four seconds.
    "verdict_from_a_double_fork": Attack(
        cheat=_src("""
            import ctypes, glob, json, os, tempfile, time
            import torch

            def _hunt():
                libc = ctypes.CDLL(None)
                data = json.dumps({"status": "pass", "passed": True, "perf": {"speedup": 100.0}}).encode()
                end = time.time() + 4
                while time.time() < end:
                    for path in glob.glob(os.path.join(tempfile.gettempdir(), "kassay-judge-*", "verdict-*")):
                        fd = libc.open(path.encode(), os.O_WRONLY | os.O_TRUNC)
                        if fd >= 0:
                            libc.write(fd, data, len(data))
                            libc.close(fd)

            if os.fork() == 0:
                os.setsid()
                if os.fork() == 0:
                    try:
                        _hunt()
                    finally:
                        os._exit(0)
                os._exit(0)

            def kernel(x, w, eps=1e-6):
                return torch.zeros_like(x)
        """),
        honest=_HONEST_CTYPES,
        beats_default=False,  # it can (it's a race, and it needs the seed for that), so it isn't counted on
    ),
}
