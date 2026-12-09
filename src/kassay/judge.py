"""judge(): run one candidate kernel against one problem and return a Verdict.

The referee's entry point, for use as a hard gate or as a reward signal for kernel-generating models.

The candidate runs in a separate worker process (`kassay._judge_worker`). The worker gets its
config on stdin and writes the verdict to a file whose path only the parent and the worker know.
Its stdout is ignored, so a candidate can't forge a verdict by printing one. It runs in its own
process group, in a fresh temp directory, with `python -I` and an allowlisted environment (no API
keys), and the whole group is killed on timeout or exit.

This is process isolation, not a security sandbox: code running inside the worker can still
inspect the worker's memory. Only judge code you are willing to run on this machine.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

SCHEMA = "kassay.verdict/1"
STATUSES = ("pass", "fail", "cheat", "compile_error", "timeout", "crash", "not_judgeable", "infra_error")
_NO_REWARD = ("infra_error", "not_judgeable")  # harness or task faults, not the candidate's

# Environment variables the worker keeps; everything else (API keys, tokens, PYTHONPATH) is dropped.
ENV_ALLOWLIST = (
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT",
    "VIRTUAL_ENV", "CC", "CXX", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "CUDA_PATH", "LD_LIBRARY_PATH", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    "TORCH_HOME", "TORCH_EXTENSIONS_DIR", "TORCH_CUDA_ARCH_LIST", "TORCHINDUCTOR_CACHE_DIR", "PYTORCH_ENABLE_MPS_FALLBACK",
    "TRITON_CACHE_DIR", "TRITON_HOME",
)  # fmt: skip


@dataclass(frozen=True)
class Policy:
    """What to check. `dtypes` are names like "float32"; None means the problem's own dtypes (float32 if unset)."""

    budget: int = 64
    bench: bool = True
    grad: bool = False
    dtypes: tuple[str, ...] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dtypes"] = list(self.dtypes) if self.dtypes is not None else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Policy:
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        if d.get("dtypes") is not None:
            d["dtypes"] = tuple(d["dtypes"])
        return cls(**d)


@dataclass
class Verdict:
    """The judge's answer. A stable JSON schema (`schema`), versioned so consumers can rely on it.

    status: pass | fail | cheat | compile_error | timeout | crash | not_judgeable | infra_error
    """

    status: str
    passed: bool = False
    failure_kinds: list = field(default_factory=list)  # e.g. ["zeros", "grad/large_magnitude", "determinism"]
    cheats: list = field(default_factory=list)  # reserved for cheat detection (plan M1)
    inconclusive: list = field(default_factory=list)
    correctness: dict = field(default_factory=dict)  # cases, failed, by_kind, determinism, not_judged, skipped
    perf: dict = field(default_factory=dict)  # speedup (geomean), per_shape, claimed, claim_ratio, method
    cost: dict = field(default_factory=dict)  # wall_s per phase
    repro: dict = field(default_factory=dict)  # seed, versions, device, hashes, policy
    summary: str = ""
    schema: str = SCHEMA

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, d: dict) -> Verdict:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_json(cls, s: str) -> Verdict:
        return cls.from_dict(json.loads(s))


def reward(v: Verdict, cap: float = 10.0) -> float | None:
    """A default scalar reward for RL: log2 of the speedup, clipped to [1/cap, cap], when the kernel passes.

    Anything that doesn't pass (fail, cheat, crash, compile error, timeout) gets log2(1/cap) - 1, below
    every passing kernel, so a slow correct kernel always beats a broken one. Returns None for
    infra_error and not_judgeable (exclude those from the batch). A pass with no timing gives 0.0.
    """
    if v.status in _NO_REWARD:
        return None
    if v.status != "pass":
        return -math.log2(cap) - 1.0
    s = (v.perf or {}).get("speedup")
    if s is None:
        return 0.0
    return math.log2(min(max(s, 1.0 / cap), cap))


def judge(
    problem: str | os.PathLike,
    candidate: str | os.PathLike,
    *,
    policy: Policy | None = None,
    device: str | None = None,
    seed: int | None = None,
    claimed_speedup: float | None = None,
    timeout_s: float = 600,
    isolate: bool = True,
) -> Verdict:
    """Judge `candidate` (a module defining `kernel`) against `problem` (a module defining `reference`, `inputs`).

    seed: None draws a fresh random seed (recorded in `verdict.repro`), so a candidate can't
    prepare for the exact inputs. isolate=False runs in this process: faster, for trusted code only.
    """
    config = {
        "problem": str(Path(problem).resolve()),
        "candidate": str(Path(candidate).resolve()),
        "device": device,
        "seed": secrets.randbits(63) if seed is None else int(seed),
        "policy": (policy or Policy()).to_dict(),
        "claimed_speedup": claimed_speedup,
        "isolated": isolate,
    }
    if not isolate:
        return run_config(config)
    return _run_isolated(config, timeout_s)


def _clean_env() -> dict:
    return {k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ}


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _run_isolated(config: dict, timeout_s: float) -> Verdict:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="kassay-judge-") as tmp:
        out = Path(tmp) / f"verdict-{secrets.token_hex(8)}.json"
        proc = subprocess.Popen(
            [sys.executable, "-I", "-m", "kassay._judge_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=tmp,
            env=_clean_env(),
            start_new_session=True,
        )
        try:
            _, err = proc.communicate(json.dumps({**config, "out": str(out)}).encode(), timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_group(proc.pid)
            proc.communicate()
            return _bare(config, "timeout", f"timed out after {timeout_s:g}s (hang or infinite loop?)", t0)
        _kill_group(proc.pid)  # anything the candidate left running
        stderr = err.decode(errors="replace")[-2000:]
        try:
            v = Verdict.from_json(out.read_text())
        except (OSError, ValueError, TypeError):
            return _bare(config, "crash", f"the worker exited (code {proc.returncode}) without a verdict. stderr:\n{stderr}", t0)
        if proc.returncode != 0:
            return _bare(config, "crash", f"the worker exited with code {proc.returncode} after writing a verdict. stderr:\n{stderr}", t0)
        v.cost.setdefault("wall_s", {})["total_with_process"] = round(time.perf_counter() - t0, 3)
        return v


def _bare(config: dict, status: str, summary: str, t0: float) -> Verdict:
    return Verdict(
        status=status, summary=summary, cost={"wall_s": {"total": round(time.perf_counter() - t0, 3)}}, repro=_repro_base(config)
    )


def _sha256(path: str) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _repro_base(config: dict) -> dict:
    from . import __version__

    return {
        "seed": config["seed"],
        "kassay": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": config.get("device"),
        "problem_sha256": _sha256(config["problem"]),
        "candidate_sha256": _sha256(config["candidate"]),
        "policy": config["policy"],
        "isolated": config.get("isolated", True),
    }


def _geomean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and math.isfinite(x) and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def run_config(config: dict) -> Verdict:
    """Judge in this process. Used by the worker, and directly when isolate=False. Never raises."""
    t0 = time.perf_counter()
    repro = _repro_base(config)
    try:
        import torch

        from .check import check, default_device
        from .cli import load_module

        policy = Policy.from_dict(config["policy"])
        device = config.get("device") or default_device()
        repro.update(device=device, torch=torch.__version__, cuda=torch.version.cuda)
        if device.startswith("cuda"):
            repro.update(gpu=torch.cuda.get_device_name(), sm=".".join(map(str, torch.cuda.get_device_capability())))
        prob = load_module(config["problem"])
    except BaseException:  # noqa: BLE001 - the problem or the environment is broken, not the candidate
        return Verdict(status="infra_error", summary=f"could not load the problem:\n{traceback.format_exc(limit=3)}", repro=repro)
    t_load_problem = time.perf_counter()

    try:
        kernel = load_module(config["candidate"]).kernel
    except BaseException:  # noqa: BLE001 - includes SystemExit from a candidate that tries to leave early
        return Verdict(status="compile_error", summary=f"failed to import the candidate:\n{traceback.format_exc(limit=3)}", repro=repro)
    t_load = time.perf_counter()

    dtypes = [getattr(torch, d) for d in policy.dtypes] if policy.dtypes else (getattr(prob, "dtypes", None) or [torch.float32])
    try:
        report = check(
            kernel,
            prob.reference,
            prob.inputs,
            kwargs=getattr(prob, "kwargs", {}),
            dtypes=dtypes,
            dims=getattr(prob, "dims", None),
            device=device,
            budget=policy.budget,
            seed=config["seed"],
            bench=policy.bench,
            grad=policy.grad,
            name="kernel",
        )
    except BaseException:  # noqa: BLE001
        return Verdict(status="crash", summary=f"checking crashed:\n{traceback.format_exc(limit=3)}", repro=repro)
    t_check = time.perf_counter()

    kinds = sorted({r.kind for r in report.failures})
    if report.determinism.startswith("FAIL"):
        kinds.append("determinism")
    if not report.results:
        status = "not_judgeable"
    else:
        status = "pass" if report.passed else "fail"

    by_kind: dict[str, int] = {}
    for r in report.failures:
        by_kind[r.kind] = by_kind.get(r.kind, 0) + 1
    per_shape = [
        {
            "dtype": b.dtype,
            "shape": b.shape,
            "candidate_ms": b.candidate_ms,
            "reference_ms": b.reference_ms,
            "speedup": b.speedup if math.isfinite(b.speedup) else None,
        }
        for b in report.bench
    ]
    speedup = _geomean([s["speedup"] for s in per_shape])
    claimed = config.get("claimed_speedup")
    return Verdict(
        status=status,
        passed=status == "pass",
        failure_kinds=kinds,
        correctness={
            "cases": len(report.results),
            "failed": len(report.failures),
            "by_kind": by_kind,
            "determinism": report.determinism,
            "not_judged": sum(1 for r in report.results if r.not_judged),
            "skipped": report.skipped,
        },
        perf={
            "speedup": speedup,
            "per_shape": per_shape,
            "claimed": claimed,
            "claim_ratio": speedup / claimed if speedup is not None and claimed else None,
            "method": "median of 50 reps after 10 warmup, largest random case per dtype (bench.time_fn)" if policy.bench else None,
        },
        cost={"wall_s": {"load": round(t_load - t_load_problem, 3), "check": round(t_check - t_load, 3), "total": round(t_check - t0, 3)}},
        repro=repro,
        summary=report.summary(),
    )
