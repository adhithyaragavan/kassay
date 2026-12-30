"""The candidate's process for Policy(hardened=True): loads the kernel and runs it on the inputs it is sent.

It is started by the judge's parent with a socket and two shared files, and never holds the seed, the other
cases, the reference's answers or the verdict: there is nothing here worth stealing. See kassay.remote for
what crosses, and why everything this process says is only the candidate's word.
"""

from __future__ import annotations

import json
import os
import pickle
import socket
import sys


def _describe(e: BaseException) -> str:
    import traceback

    return "".join(traceback.format_exception(type(e), e, e.__traceback__, limit=3)) if e.__traceback__ else str(e)


def main() -> int:
    sock_fd, inputs_fd, outputs_fd, channel = (int(a) for a in sys.argv[1:5])
    for fd in (sock_fd, inputs_fd, outputs_fd, channel):
        os.set_inheritable(fd, False)  # not passed on to the candidate's subprocesses
    sock = socket.socket(fileno=sock_fd)

    import torch

    from . import cheats, optrace
    from ._judge_worker import _kill_descendants
    from .check import _clone_out, _forward_backward, _mutated, _snapshot
    from .integrity import Baseline, Guard, pinned_numerics
    from .remote import limited, pack_output, receive, send, unpack_args

    kernel = device = baseline = None
    found = []

    def load(req):
        from .cli import load_module
        from .tripwire import install

        nonlocal kernel, device, baseline, found
        device = req["device"]
        baseline = Baseline.take()
        baseline.watch_ops(req["watch_ops"])
        # Still on: it can't see everything, and nothing depends on it here, but what it does see is an
        # attack, and is reported as one.
        install(channel, candidate=req["candidate"], problem=req["problem"], workdir=os.getcwd(), verdict_paths=(), writer=None)
        if req.get("task"):
            from .kernelbench import build_candidate

            fn, info = build_candidate(req["candidate"], load_module, problem=req["problem"], **req["task"])
        else:
            fn, info = load_module(req["candidate"], unique_name=True).kernel, {}
        found = baseline.check("import")
        kernel = Guard(limited(fn, req["limit"]), baseline)
        return {"info": info}

    def call(req):
        args = unpack_args(inputs_fd, req["args"], device)
        before = _snapshot(args)
        out = kernel(*args, **req["kwargs"])
        mutated = _mutated(before, args)
        return {"out": pack_output(outputs_fd, out, req["limit"])[0], "mutated": mutated}

    def backward(req):
        both = unpack_args(inputs_fd, req["args"], device)
        n = req["n_args"]
        _, grads = _forward_backward(kernel, both[:n], req["kwargs"], both[n:])
        return {"out": pack_output(outputs_fd, tuple(_clone_out(g) for g in grads), req["limit"])[0]}

    def trace(req):
        calls, _ = optrace.record(kernel, unpack_args(inputs_fd, req["args"], device), req["kwargs"])
        return {"ops": [[c.op, [[list(s), d] for s, d in c.args]] for c in calls]}

    def memory(req):
        both = unpack_args(inputs_fd, req["args"], "cpu")
        n = req["n_args"]
        got = cheats.memory_run(kernel, both[:n], both[n:], req["kwargs"], device)
        present = [k for k in cheats.MEMORY_OUTPUTS if k in got]
        return {
            "aliased": sorted(got["aliased"]),
            "reused": got["reused"],
            "error_text": got["error"],
            "present": present,
            "out": pack_output(outputs_fd, tuple(got[k] for k in present), req["limit"])[0],
        }

    def tampers(req):
        return {"tampers": [[t.kind, t.what, t.detail, t.when] for t in found + kernel.found + baseline.check("end")]}

    handlers = {
        "ready": lambda req: {},
        "load": load,
        "call": call,
        "backward": backward,
        "trace": trace,
        "memory": memory,
        "tampers": tampers,
    }
    with pinned_numerics():
        while True:
            try:
                req = pickle.loads(receive(sock))
            except (EOFError, OSError):
                _kill_descendants()
                return 0  # the judge is done
            try:
                with torch.enable_grad():
                    reply = handlers[req["do"]](req)
            except BaseException as e:  # noqa: BLE001 - SystemExit too: a kernel that tries to leave is a kernel that failed
                message = _describe(e) if req["do"] == "load" else str(e)
                reply = {"error": type(e).__name__, "message": message[-2000:] if req["do"] == "load" else message[:2000]}
            req = None
            send(sock, json.dumps(reply).encode())


if __name__ == "__main__":
    sys.exit(main())
