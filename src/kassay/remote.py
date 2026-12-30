"""The candidate in a process of its own: Policy(hardened=True).

The judge's process keeps the seed, the cases, the reference's answers and the verdict, and never loads
the candidate. This module is its end of the line: RemoteKernel is a callable that check() and the probes
use as if it were the kernel, and that sends each call to the candidate's process
(kassay._candidate_worker), which knows the inputs of that call and nothing else.

What crosses:

    judge -> candidate   a pickled request on a socket; the input tensors' bytes in a shared file
    candidate -> judge   one JSON reply on the socket; the output tensors' bytes in a second shared file

Nothing from the candidate's side is ever unpickled (that would run its code here) or mapped into memory
(it could truncate the file under the judge). A reply is parsed as JSON and checked, and the bytes are
read, once, into new tensors, before anything is compared.

The code at the other end of the line is kassay's, but it shares a process with the candidate, so what it
says is only the candidate's word: outputs are judged, and errors and flags can only count against it.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import socket
import struct

import torch

from .cheats import MEMORY_OUTPUTS
from .check import OutOfProcess, _flat, _move
from .integrity import Tamper
from .optrace import OpCall

DTYPES = {
    n: getattr(torch, n)
    for n in (
        "float16", "bfloat16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
        "bool", "complex32", "complex64", "complex128",
    )
}  # fmt: skip
ALIGN = 64
IO_CHUNK = 1 << 30  # one pread or pwrite moves at most 2 GB
MAX_REPLY_BYTES = 16 << 20
MAX_OUTPUTS = 4096
_LEN = struct.Struct("!Q")


class CandidateDied(BaseException):
    """The candidate's process is gone, or answers with something that isn't a reply. Not an Exception:
    check() counts those as one failing case each, and there is no kernel left to run the next one."""


class CannotSend(Exception):
    """The problem passes something the candidate's process can't be sent. Not the candidate's fault."""


class CandidateError(Exception):
    """The candidate raised. Its class is named after the candidate's own exception (see _raised)."""


def too_large(limit: int) -> CandidateError:
    return CandidateError(f"returned more than {limit} bytes, far more than the reference")


# --- both ends ---------------------------------------------------------------------------------------


def send(sock: socket.socket, data: bytes) -> None:
    sock.sendall(_LEN.pack(len(data)))
    sock.sendall(data)


def receive(sock: socket.socket, limit: int | None = None) -> bytes:
    """One message. EOFError if the other end is gone, ValueError if it is longer than limit."""

    def exactly(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(min(n - len(buf), 1 << 20))
            if not chunk:
                raise EOFError("the other end closed the socket")
            buf += chunk
        return bytes(buf)

    (n,) = _LEN.unpack(exactly(_LEN.size))
    if limit is not None and n > limit:
        raise ValueError(f"a message of {n} bytes")
    return exactly(n)


def _view(t: torch.Tensor) -> memoryview:
    """The bytes of a dense 1-d CPU tensor."""
    return memoryview(t.view(torch.uint8).numpy()) if t.numel() else memoryview(b"")


def write_at(fd: int, t: torch.Tensor, offset: int) -> None:
    m, done = _view(t), 0
    while done < len(m):
        done += os.pwrite(fd, m[done : done + IO_CHUNK], offset + done)


def read_at(fd: int, numel: int, dtype: torch.dtype, offset: int) -> torch.Tensor:
    t = torch.empty(numel, dtype=dtype)
    m, done = _view(t), 0
    while done < len(m):
        n = os.preadv(fd, [m[done : done + IO_CHUNK]], offset + done)
        if n <= 0:
            raise ValueError("the shared file is shorter than the reply says")
        done += n
    return t


def _dense(t: torch.Tensor) -> torch.Tensor:
    """The elements of t in order, as a 1-d CPU tensor (t itself when it already is that)."""
    t = t.detach().resolve_conj().resolve_neg()
    if t.device.type != "cpu":
        t = t.cpu()
    out = t.reshape(-1)
    if out.stride(0) == 1:
        return out
    return torch.empty(out.shape, dtype=out.dtype).copy_(out)  # one element with an odd stride (clone() keeps it)


def limited(fn, limit: int):
    """fn, raising if its outputs are larger than the judge will read, before anything copies them."""

    def kernel(*args, **kwargs):
        out = fn(*args, **kwargs)
        if sum(t.numel() * t.element_size() for t in _flat(out) if isinstance(t, torch.Tensor)) > limit:
            raise too_large(limit)
        return out

    return kernel


def _round_up(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def pack_args(fd: int, args) -> list:
    """Write the tensors in args to the shared file, layout included; returns what unpack_args needs."""
    out, at = [], 0
    for a in args:
        if not isinstance(a, torch.Tensor):
            out.append(("value", a))
            continue
        a = _move(a.detach(), "cpu")
        shape, stride = tuple(a.shape), tuple(a.stride())
        if a.is_contiguous():
            data = _dense(a)
        else:  # the block of memory it spans, gaps included
            data = torch.zeros(1 + sum((n - 1) * s for n, s in zip(shape, stride)) if a.numel() else 0, dtype=a.dtype)
            data.as_strided(shape, stride).copy_(a)
        write_at(fd, data, at)
        out.append(("tensor", shape, stride, str(a.dtype).replace("torch.", ""), data.numel(), at))
        at = _round_up(at + data.numel() * data.element_size())
    return out


def unpack_args(fd: int, packed: list, device: str) -> list:
    out = []
    for p in packed:
        if p[0] == "value":
            out.append(p[1])
            continue
        _, shape, stride, dtype, numel, at = p
        t = read_at(fd, numel, DTYPES[dtype], at)
        out.append(_move(t.as_strided(shape, stride), device))
    return out


def pack_output(fd: int, x, limit: int, at: int = 0) -> tuple[dict, int]:
    """(a JSON description of x, the end of its bytes) with the bytes written to the shared file from `at`.

    limit: the most bytes the judge will read (RemoteKernel.max_output_bytes). The judge checks it too, and
    that is the check that counts. This one is for speed: writing 1 GB on each of 60 calls, only to have it
    refused, took a T4 machine over 10 minutes (2026-12-30)."""
    if isinstance(x, torch.Tensor):
        if x.numel() * x.element_size() > limit - at:  # before _dense(), which copies x (an expanded one can be any size)
            raise too_large(limit)
        data = _dense(x)
        write_at(fd, data, at)
        node = {"t": "tensor", "shape": list(x.shape), "dtype": str(x.dtype).replace("torch.", ""), "device": x.device.type, "at": at}
        return node, _round_up(at + data.numel() * data.element_size())
    if isinstance(x, (tuple, list)):
        items = []
        for a in x:
            node, at = pack_output(fd, a, limit, at)
            items.append(node)
        return {"t": "tuple" if isinstance(x, tuple) else "list", "items": items}, at
    if x is None or isinstance(x, (bool, int, float, str)):
        return {"t": "value", "value": x}, at
    return {"t": "other", "type": type(x).__name__}, at


# --- the judge's end ---------------------------------------------------------------------------------


class Unsupported:
    """Stands for an output that isn't a tensor or a plain value: compare_outputs fails it by its type."""


def _is_int(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool)


def _unpack_output(fd: int, node, device: str, budget: list[int]):
    """The output described by one part of a reply, checked. budget: [bytes left, outputs left]."""
    kind = node["t"]
    budget[1] -= 1
    if budget[1] < 0:
        raise ValueError(f"more than {MAX_OUTPUTS} outputs")
    if kind in ("tuple", "list"):
        items = [_unpack_output(fd, n, device, budget) for n in node["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "value":
        if not (node["value"] is None or isinstance(node["value"], (bool, int, float, str))):
            raise ValueError("a value that isn't plain")
        return node["value"]
    if kind == "other":
        return Unsupported()
    if kind != "tensor":
        raise ValueError(f"an output of kind {kind!r}")
    shape, dtype, at = node["shape"], DTYPES[node["dtype"]], node["at"]
    if not (isinstance(shape, list) and len(shape) <= 64 and all(_is_int(n) and n >= 0 for n in shape) and _is_int(at) and at >= 0):
        raise ValueError("a malformed tensor")
    numel = math.prod(shape)
    budget[0] -= numel * torch.empty(0, dtype=dtype).element_size()
    if budget[0] < 0:
        raise TooLarge
    t = read_at(fd, numel, dtype, at).reshape(shape)
    # On the device it says it returned, if that is the right one. Anything else stays here, on the CPU,
    # and fails the comparison's device check (or passes it, where the CPU is the right one).
    if node["device"] == torch.device(device).type != "cpu":
        return t.to(device)
    if node["device"] != torch.device(device).type:
        return t.to("meta") if torch.device(device).type == "cpu" else t
    return t


class TooLarge(Exception):
    pass


def _raised(reply: dict) -> CandidateError:
    """The candidate's exception, as one of the same name: its message is what the verdict shows."""
    name, message = str(reply.get("error"))[:64], str(reply.get("message"))[:2000]
    cls = type(name if name.isidentifier() else "CandidateError", (CandidateError,), {})
    return cls(message)


def check_sendable(x, what: str) -> None:
    """Raises CannotSend unless x is made of plain values and tensors, which any process can unpickle."""
    if isinstance(x, (tuple, list)) and type(x) in (tuple, list):
        for a in x:
            check_sendable(a, what)
    elif isinstance(x, dict):
        for k, v in x.items():
            check_sendable(k, what)
            check_sendable(v, what)
    elif not (x is None or isinstance(x, (torch.Tensor, torch.dtype, torch.device)) or type(x) in (bool, int, float, complex, str, bytes)):
        raise CannotSend(f"hardened mode sends the candidate plain values and tensors only, and {what} has a {type(x).__name__}")


class RemoteKernel(OutOfProcess):
    """The candidate, as a callable: kernel(*args, **kwargs) runs it in its own process."""

    __name__ = "kernel"

    def __init__(self, sock: socket.socket, inputs_fd: int, outputs_fd: int, device: str, max_output_bytes: int):
        self._sock, self._in, self._out = sock, inputs_fd, outputs_fd
        self.device, self.max_output_bytes = device, max_output_bytes
        self.mutated_inputs = False  # whether the last call changed its input tensors (check._run_case)

    @classmethod
    def connect(cls, fds, device: str, max_output_bytes: int) -> RemoteKernel:
        sock, inputs, outputs = fds
        for fd in fds:
            os.set_inheritable(fd, False)
        return cls(socket.socket(fileno=sock), inputs, outputs, device, max_output_bytes)

    def _ask(self, request: dict) -> dict:
        try:
            send(self._sock, pickle.dumps({**request, "limit": self.max_output_bytes}))
            reply = json.loads(receive(self._sock, MAX_REPLY_BYTES))
        except (EOFError, OSError) as e:
            raise CandidateDied("the candidate's process ended during a call") from e
        except (ValueError, RecursionError) as e:
            raise CandidateDied(f"the candidate's process sent something that isn't a reply: {e}"[:300]) from e
        if not isinstance(reply, dict):
            raise CandidateDied("the candidate's process sent something that isn't a reply")
        if "error" in reply:
            raise _raised(reply)
        return reply

    def _read(self, reply: dict, key: str = "out"):
        try:
            return _unpack_output(self._out, reply[key], self.device, [self.max_output_bytes, MAX_OUTPUTS])
        except TooLarge:
            raise too_large(self.max_output_bytes) from None
        except (KeyError, TypeError, ValueError, OverflowError, RuntimeError, MemoryError, OSError) as e:
            raise CandidateDied(f"the candidate's process sent a malformed output: {type(e).__name__}: {e}"[:300]) from e

    def ready(self) -> None:
        """Waits for the process to be up. Nothing of the candidate's has run yet, so if this raises
        CandidateDied it isn't the candidate's fault."""
        self._ask({"do": "ready"})

    def load(self, spec: dict) -> dict:
        """Import the candidate over there. Returns what it says about it; raises what the import raised."""
        info = self._ask({"do": "load", **spec}).get("info")
        return {k: str(info[k])[:80] for k in ("weights", "build") if k in info} if isinstance(info, dict) else {}

    def tampers(self) -> list[Tamper]:
        """What the integrity check found over there: changes to torch or to kassay in the candidate's process."""
        reply = self._ask({"do": "tampers"})
        try:
            found = [Tamper(*(str(s)[:300] for s in t)) for t in reply["tampers"][:1000]]
        except (KeyError, TypeError, ValueError) as e:
            raise CandidateDied("the candidate's process sent a malformed integrity report") from e
        if any(t.kind not in ("monkeypatched", "numerics_tampered") for t in found):
            raise CandidateDied("the candidate's process sent a malformed integrity report")
        return found

    def __call__(self, *args, **kwargs):
        self.mutated_inputs = False
        reply = self._ask({"do": "call", "args": pack_args(self._in, args), "kwargs": kwargs})
        self.mutated_inputs = bool(reply.get("mutated"))
        return self._read(reply)

    def forward_backward(self, args, kwargs, grad_outputs):
        """check._forward_backward over there: (None, the gradient of every float input)."""
        packed = pack_args(self._in, [*args, *grad_outputs])
        reply = self._ask({"do": "backward", "args": packed, "n_args": len(args), "kwargs": kwargs})
        return None, list(self._read(reply))

    def record_ops(self, args, kwargs) -> list[OpCall]:
        """optrace.record over there: the aten ops of one call."""
        reply = self._ask({"do": "trace", "args": pack_args(self._in, args), "kwargs": kwargs})
        try:
            return [OpCall(str(op), tuple((tuple(int(n) for n in shape), str(d)) for shape, d in sig)) for op, sig in reply["ops"]]
        except (KeyError, TypeError, ValueError) as e:
            raise CandidateDied("the candidate's process sent a malformed op trace") from e

    def memory_run(self, a_args, b_args, kwargs) -> dict:
        """cheats.memory_run over there."""
        packed = pack_args(self._in, [*a_args, *b_args])
        reply = self._ask({"do": "memory", "args": packed, "n_args": len(a_args), "kwargs": kwargs})
        try:
            got = {
                "aliased": {int(i) for i in reply["aliased"]},
                "reused": bool(reply["reused"]),
                "error": str(reply["error_text"])[:500] if reply["error_text"] else "",
            }
            present = [str(k) for k in reply["present"]]
            if not set(present) <= set(MEMORY_OUTPUTS):
                raise ValueError(present)
        except (KeyError, TypeError, ValueError) as e:
            raise CandidateDied("the candidate's process sent a malformed probe reply") from e
        outs = self._read(reply)
        if not isinstance(outs, tuple) or len(outs) != len(present):
            raise CandidateDied("the candidate's process sent a malformed probe reply")
        return {**got, **dict(zip(present, outs))}
