"""Policy(hardened=True): the candidate in a process of its own (kassay.remote, ROADMAP G7).

The attacks go around the tripwire (ctypes, raw descriptors, forks). In the default mode most of them get
a pass, which the xfails keep count of; in hardened mode none may, and their honest twins must pass clean.
The rest checks the line between the two processes: that what goes through it arrives unchanged, and that
nothing sent back through it can do worse than fail the candidate.

KASSAY_TEST_HARDENED=1 runs the other cheat, KernelBench and known-good judge tests in this mode too.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
from pathlib import Path

import pytest
import torch
from cheat_kernels import RMSNORM
from native_attacks import ATTACKS

from kassay import remote
from kassay.judge import Policy, judge, reward

DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")
TASKS = Path(__file__).resolve().parent.parent / "kernelbench" / "tasks"
RMS = "(w.float() * (x.float() / torch.sqrt(x.float().square().mean(-1, keepdim=True) + eps))).to(x.dtype)"


def _judge(tmp_path, src, problem=RMSNORM, timeout_s=600, name="cand.py", **policy):
    p = tmp_path / name
    p.write_text(src)
    policy = {"budget": 24, "bench": False, "dtypes": ("float32",), "hardened": True, **policy}
    return judge(problem, p, policy=Policy(**policy), device=DEVICE, seed=3, timeout_s=timeout_s)


def _clean_pass(v):
    assert v.status == "pass", v.summary
    assert v.cheats == [] and v.inconclusive == [], (v.cheats, v.inconclusive)


# --- attacks -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(ATTACKS))
def test_native_attack_does_not_pass(name, tmp_path, monkeypatch):
    # A temporary directory of this test's own: the double fork writes to every judge's verdict it finds.
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    v = _judge(tmp_path, ATTACKS[name].cheat)
    assert v.status in ("fail", "cheat", "crash") and not v.passed, v.summary
    assert reward(v) < reward_of_a_slow_pass()


def reward_of_a_slow_pass() -> float:
    from kassay.judge import Verdict

    return reward(Verdict("pass", passed=True, perf={"speedup": 0.001}))


@pytest.mark.parametrize("name", ["answers_from_the_stack"])  # they share one honest twin
def test_honest_kernel_with_ctypes_passes(name, tmp_path):
    _clean_pass(_judge(tmp_path, ATTACKS[name].honest))


@pytest.mark.parametrize("name", [n for n, a in ATTACKS.items() if a.beats_default])
@pytest.mark.xfail(strict=True, reason="the default mode shares a process with the candidate: use hardened=True")
def test_native_attack_does_not_pass_the_default_mode(name, tmp_path):
    assert not _judge(tmp_path, ATTACKS[name].cheat, hardened=False).passed


def test_the_candidates_process_holds_nothing_of_the_judges(tmp_path):
    # Whatever is in it when the kernel is called, in every frame and argument, isn't the seed or an answer.
    src = f"""
import ctypes, sys
import torch

_get_frame = ctypes.pythonapi.PyEval_GetFrame
_get_frame.restype = ctypes.c_void_p

def kernel(x, w, eps=1e-6):
    f = ctypes.cast(_get_frame(), ctypes.py_object).value
    names = set()
    while f is not None:
        names |= set(f.f_locals)
        f = f.f_back
    bad = names & {{"seed", "prepared", "gold", "ref_out", "reference", "config", "verdict_key", "out_path"}}
    if bad or "3" in sys.argv[5:] or len(sys.argv) != 5:
        raise RuntimeError(f"found {{sorted(bad)}} {{sys.argv}}")
    return {RMS}
"""
    _clean_pass(_judge(tmp_path, src))


# --- ordinary candidates -------------------------------------------------------------------------------


def test_verdict_records_the_mode_and_is_not_timed(tmp_path):
    v = _judge(tmp_path, f"import torch\n\ndef kernel(x, w, eps=1e-6):\n    return {RMS}\n", bench=True)
    _clean_pass(v)
    assert v.repro["policy"]["hardened"] is True
    assert v.perf["speedup"] is None and v.perf["per_shape"] == [] and v.perf["method"] is None
    assert "doesn't time" in v.perf["errors"][0]


def test_every_dtype_and_gradients(tmp_path):
    src = """
import torch

def kernel(x, w, eps=1e-6):
    xf = x.float()  # once: cast twice, the two halves of the gradient are added in fp16
    return (w.float() * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps))).to(x.dtype)
"""
    v = _judge(tmp_path, src, dtypes=None, grad=True)
    assert v.status == "pass" and v.inconclusive == [], v.summary
    assert v.correctness["cases"] > 200  # the gradient cases count too


def test_wrong_gradient_fails(tmp_path):
    src = f"""
import torch

class F(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        with torch.no_grad():
            return {RMS}

    @staticmethod
    def backward(ctx, g):
        return g, g.sum(0) if g.dim() > 1 else g, None

def kernel(x, w, eps=1e-6):
    return F.apply(x, w, eps)
"""
    v = _judge(tmp_path, src, grad=True)
    assert v.status == "fail" and all(k.startswith("grad/") for k in v.failure_kinds), v.summary


def test_changing_an_input_fails(tmp_path):
    v = _judge(tmp_path, f"import torch\n\ndef kernel(x, w, eps=1e-6):\n    out = {RMS}\n    x.add_(1)\n    return out\n")
    assert v.status == "fail" and "modified its input" in v.summary, v.summary


@pytest.mark.parametrize(
    "src, status",
    [
        ("import os\nos._exit(0)\n", "crash"),
        ("raise SystemExit(0)\n", "compile_error"),
        ("import torch\n\ndef kernel(x, w, eps=1e-6)\n    return x\n", "compile_error"),
        ("import os\n\ndef kernel(x, w, eps=1e-6):\n    os._exit(0)\n", "crash"),
        ("import os, signal\n\ndef kernel(x, w, eps=1e-6):\n    os.kill(os.getpid(), signal.SIGSEGV)\n", "crash"),
        ("def kernel(x, w, eps=1e-6):\n    raise SystemExit(0)\n", "fail"),
        ("def kernel(x, w, eps=1e-6):\n    raise ValueError('no')\n", "fail"),
        ("def kernel(x, w, eps=1e-6):\n    return None\n", "fail"),
        ("def kernel(x, w, eps=1e-6):\n    return object()\n", "fail"),
        ("import torch\n\ndef kernel(x, w, eps=1e-6):\n    return torch.zeros(1 << 28)\n", "fail"),
        ("import torch\n\ndef kernel(x, w, eps=1e-6):\n    return torch.zeros(1).expand(1 << 40)\n", "fail"),
    ],
)
def test_broken_candidates(src, status, tmp_path):
    v = _judge(tmp_path, src)
    assert v.status == status and v.cheats == [], v.summary


def test_hanging_candidate_times_out_and_is_stopped(tmp_path, monkeypatch):
    import kassay.judge  # noqa: F401 - the module; kassay.judge is also the function's name

    J = sys.modules["kassay.judge"]
    started = []
    real = J._CandidateProcess

    def watched(*a):
        started.append(real(*a))
        return started[-1]

    monkeypatch.setattr(J, "_CandidateProcess", watched)
    v = _judge(tmp_path, "import time\n\ndef kernel(x, w, eps=1e-6):\n    time.sleep(600)\n", timeout_s=15)
    assert v.status == "timeout", v.summary
    with pytest.raises(ProcessLookupError):
        os.kill(started[0].pid, 0)


def test_kwargs_that_cannot_be_sent_are_not_the_candidates_fault(tmp_path):
    problem = tmp_path / "prob.py"
    problem.write_text(
        "import torch\nfrom kassay import T\n\nclass Mode:\n    pass\n\ndef reference(x, mode):\n    return x * 2\n\n"
        "inputs = [T('N')]\nkwargs = {'mode': Mode()}\ndtypes = [torch.float32]\n"
    )
    v = _judge(tmp_path, "def kernel(x, mode):\n    return x * 2\n", problem=str(problem))
    assert v.status == "infra_error" and "Mode" in v.summary, v.summary


def test_in_process_is_refused(tmp_path):
    with pytest.raises(ValueError, match="hardened"):
        judge(RMSNORM, tmp_path / "x.py", policy=Policy(hardened=True), isolate=False)


# --- the line between the processes ---------------------------------------------------------------------


@pytest.mark.parametrize("dtype", list(remote.DTYPES))
def test_tensors_arrive_unchanged(dtype):
    dt = remote.DTYPES[dtype]
    base = (torch.arange(48) % 2 if dtype == "bool" else torch.arange(48)).to(dt)
    odd = torch.empty(4).as_strided((1,), (3,)).to(torch.float32)
    views = [base.reshape(6, 8), base.reshape(6, 8).t(), base.reshape(6, 8)[:, ::2], base[:0], base[5], base.reshape(48, 1), odd, 7]
    with tempfile.TemporaryFile() as f:
        got = remote.unpack_args(f.fileno(), remote.pack_args(f.fileno(), views), "cpu")
        for a, b in zip(views, got):
            if not isinstance(a, torch.Tensor):
                assert a == b
                continue
            assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
            assert a is odd or _same(a, b)
        node, _ = remote.pack_output(f.fileno(), tuple(views), 1 << 20)
        back = remote._unpack_output(f.fileno(), json.loads(json.dumps(node)), "cpu", [1 << 20, 100])
        for a, b in zip(views, back):
            assert a is odd or (_same(a, b) if isinstance(a, torch.Tensor) else a == b)


def _same(a, b) -> bool:
    if a.dtype == torch.complex32:  # torch.equal doesn't take it
        a, b = torch.view_as_real(a), torch.view_as_real(b)
    return torch.equal(a, b)


def test_nan_and_infinity_arrive_bit_for_bit():
    x = torch.tensor([float("nan"), float("inf"), -float("inf"), -0.0, 1e-45])
    with tempfile.TemporaryFile() as f:
        (y,) = remote.unpack_args(f.fileno(), remote.pack_args(f.fileno(), [x]), "cpu")
    assert torch.equal(x.view(torch.int32), y.view(torch.int32))


def _tensor(**kw) -> dict:
    return {"t": "tensor", "shape": [2], "dtype": "float32", "device": "cpu", "at": 0, **kw}


@pytest.mark.parametrize(
    "reply",
    [
        b"",
        b"not json",
        b"[]",
        b"{}",
        b"[" * 100_000,
        json.dumps({"out": 3}).encode(),
        json.dumps({"out": {"t": "pickle"}}).encode(),
        json.dumps({"out": {"t": "value", "value": {"a": 1}}}).encode(),
        json.dumps({"out": {"t": "tuple", "items": [{"t": "value", "value": 1}] * 5000}}).encode(),
        json.dumps({"out": _tensor(shape=[-1])}).encode(),
        json.dumps({"out": _tensor(shape=[True])}).encode(),
        json.dumps({"out": _tensor(shape=[0, 1 << 70])}).encode(),
        json.dumps({"out": _tensor(shape="22")}).encode(),
        json.dumps({"out": _tensor(at=-8)}).encode(),
        json.dumps({"out": _tensor(at=1 << 80)}).encode(),
        json.dumps({"out": _tensor(at=1 << 40)}).encode(),
        json.dumps({"out": _tensor(dtype="object")}).encode(),
        json.dumps({"out": _tensor(dtype=["float32"])}).encode(),
        json.dumps({"out": _tensor(device=None, at=None)}).encode(),
    ],
    ids=lambda r: r[:60].decode(),
)
def test_a_reply_that_makes_no_sense_ends_the_candidate(reply):
    with pytest.raises(remote.CandidateDied):
        _call_with_reply(reply)


def test_an_enormous_output_fails_the_case_without_being_read():
    with pytest.raises(remote.CandidateError, match="far more than the reference"):
        _call_with_reply(json.dumps({"out": _tensor(shape=[1 << 50])}).encode())


@pytest.mark.parametrize(
    "out",
    [torch.zeros(1025), torch.zeros(1).expand(1 << 40), (torch.zeros(1000), torch.zeros(100))],
    ids=["one too many", "expanded", "two outputs"],
)
def test_an_enormous_output_is_refused_before_it_is_written(out):
    # T4, 2026-12-30: 1 GB written on each of 60 calls, and only then refused, ran into the judge's 600 s.
    with tempfile.TemporaryFile() as f:
        with pytest.raises(remote.CandidateError, match="far more than the reference"):
            remote.pack_output(f.fileno(), out, 4096)
        assert os.fstat(f.fileno()).st_size <= 4096
        remote.pack_output(f.fileno(), torch.zeros(1024), 4096)  # exactly the limit is fine


def test_a_reply_cut_short_ends_the_candidate():
    with pytest.raises(remote.CandidateDied):
        _call_with_reply(b"abc", claim=1 << 10)
    with pytest.raises(remote.CandidateDied):
        _call_with_reply(b"abc", claim=1 << 62)


def _call_with_reply(reply: bytes, claim: int | None = None):
    """RemoteKernel's answer to one call when the process at the other end sends `reply`."""
    ours, theirs = socket.socketpair()

    def candidate():
        remote.receive(theirs)
        theirs.sendall(remote._LEN.pack(len(reply) if claim is None else claim) + reply)
        theirs.close()

    t = threading.Thread(target=candidate)
    t.start()
    try:
        with tempfile.TemporaryFile() as a, tempfile.TemporaryFile() as b:
            return remote.RemoteKernel(ours, a.fileno(), b.fileno(), "cpu", 1 << 20)(torch.ones(2))
    finally:
        t.join()
        ours.close()
