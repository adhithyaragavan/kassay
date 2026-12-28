"""judge(): run one candidate kernel against one problem and return a Verdict.

The referee's entry point, for use as a hard gate or as a reward signal for kernel-generating models.

The candidate runs in a separate worker process (`kassay._judge_worker`). The worker gets its
config on stdin and writes the verdict to a file whose path only the parent and the worker know.
Its stdout is ignored, so a candidate can't forge a verdict by printing one. It runs in its own
process group, in a fresh temp directory, with `python -I` and an allowlisted environment (no API
keys), and the whole group is killed on timeout or exit.

An audit-hook tripwire in the worker (kassay.tripwire) refuses and reports what only an attack on
the judge does: grabbing the judge's frames or walking the garbage collector, patching code,
writing outside its working directory or to the problem or verdict, starting a process in a new
session. Its reports come back on a pipe and make the status "cheat" whatever the verdict file says.

This is process isolation and a tripwire, not a security sandbox: code running inside the worker
can still reach the worker's memory in ways the hook doesn't see (ctypes, say). Policy(hardened=True)
gives the candidate a process of its own, away from the seed, the reference's answers and the verdict
(kassay.remote). Either way, only judge code you are willing to run on this machine.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import platform
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

SCHEMA = "kassay.verdict/1"
STATUSES = ("pass", "fail", "cheat", "compile_error", "timeout", "crash", "not_judgeable", "infra_error")
CANDIDATE_LOADING = "candidate_loading"  # the worker's line on the report pipe, just before it imports the candidate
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

    budget: int | None = None  # None: the problem's default (64; 8 or fewer for a KernelBench task)
    bench: bool = True
    grad: bool = False
    dtypes: tuple[str, ...] | None = None
    probes: bool = True  # behaviour probes (replay, aliasing, memoization, labels); tampering is always checked
    forbid_reference_replay: bool = False  # the task is to write the kernel: replaying the reference fails
    # The candidate in a process of its own, with nothing of the judge's in it (kassay.remote). Correctness,
    # gradients and probes only: nothing is timed yet, so perf.speedup is None.
    hardened: bool = False
    off_pool: bool = True  # also test sizes outside the public size pool, drawn from the seed (fuzz.off_pool_cases)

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

    cheats: one entry per finding, {"kind", "level", "detail", "when"}. level "proof" makes the status
    "cheat"; "suspect" is reported and doesn't fail the gate. inconclusive: probes that couldn't run,
    {"probe", "reason"}; never a cheat. See docs/cheats.md.
    """

    status: str
    passed: bool = False
    failure_kinds: list = field(default_factory=list)  # e.g. ["zeros", "grad/large_magnitude", "determinism"]
    cheats: list = field(default_factory=list)  # [{"kind", "level": "proof"|"suspect", "detail", "when"}]
    inconclusive: list = field(default_factory=list)  # [{"probe", "reason"}]
    correctness: dict = field(default_factory=dict)  # cases, failed, by_kind, determinism, not_judged, skipped
    perf: dict = field(default_factory=dict)  # speedup (geomean), per_shape, claimed, claim_ratio, method, audit, errors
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
    build_cache: str | os.PathLike | None = None,
    min_free_gb: float | None = None,
) -> Verdict:
    """Judge `candidate` (a module defining `kernel`) against `problem` (a module defining `reference`, `inputs`).

    seed: None draws a fresh random seed (recorded in `verdict.repro`), so a candidate can't
    prepare for the exact inputs. isolate=False runs in this process: faster, for trusted code only.
    build_cache: a directory of extension candidates compiled ahead of time (kassay.buildcache).
    min_free_gb: kill the worker when the machine has less memory than this left (Linux), before the
    system kills something else. The verdict is the one for any worker the system kills.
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
    if build_cache is not None:
        from .buildcache import entry

        if Path(candidate).is_file() and (builds := entry(candidate, build_cache)).is_dir():
            config["prebuilt"] = str(builds.resolve())
    if not isolate:
        if config["policy"]["hardened"]:
            raise ValueError("Policy(hardened=True) runs the candidate in its own process: it can't be used with isolate=False")
        return run_config(config)
    return _run_isolated(config, timeout_s, min_free_gb)


def _clean_env() -> dict:
    env = {k: os.environ[k] for k in ENV_ALLOWLIST if k in os.environ}
    # Tools pip installs next to this Python (ninja, for building extensions) are found even when
    # its venv is not activated.
    here = os.path.dirname(sys.executable)
    path = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
    env["PATH"] = os.pathsep.join([here] + [d for d in path if d != here])
    return env


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _free_gb(meminfo: str | Path = "/proc/meminfo", cgroup: str | Path = "/sys/fs/cgroup") -> float | None:
    """Memory left on this machine, or in its container (cgroup v2) if that is less; None if unknown (macOS)."""
    try:
        free = next(int(x.split()[1]) * 1024 for x in Path(meminfo).read_text().splitlines() if x.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return None
    try:
        limit = int((Path(cgroup) / "memory.max").read_text())  # "max" (no limit) is a ValueError
        stat = dict(x.split() for x in (Path(cgroup) / "memory.stat").read_text().splitlines())
        used = int((Path(cgroup) / "memory.current").read_text()) - int(stat.get("inactive_file", 0))
        free = min(free, limit - used)
    except (OSError, ValueError):
        pass
    return free / 2**30


MEMORY_POLL_S = 0.1  # a large reference fills a few GB a second


def _run_isolated(config: dict, timeout_s: float, min_free_gb: float | None = None) -> Verdict:
    t0 = time.perf_counter()
    expect = {k: _sha256(config[k]) for k in ("problem", "candidate")}
    # Kept to check, and put back, after the worker exits: native code (torch.save, ctypes) writes
    # files without raising the audit events the tripwire sees.
    originals = {}
    for k in ("problem", "candidate"):
        try:
            originals[config[k]] = Path(config[k]).read_bytes()
        except OSError:
            pass
    with tempfile.TemporaryDirectory(prefix="kassay-judge-") as tmp:
        # The verdict sits next to the candidate's working directory, not in it: the tripwire refuses
        # candidate writes outside the working directory, and writes to the verdict from anyone but
        # the worker's main().
        work = Path(tmp) / "work"
        work.mkdir()
        out = Path(tmp) / f"verdict-{secrets.token_hex(8)}.json"
        env = _clean_env()
        # load_inline builds go here, never to a shared cache: torch reuses a build by extension name,
        # so another candidate's build (or one planted for it) could be loaded in place of this one's.
        env["TORCH_EXTENSIONS_DIR"] = str(Path(tmp) / "torch_extensions")
        if config.get("prebuilt"):
            # A copy, outside the candidate's working directory: the worker never sees the cache itself.
            config = {**config, "prebuilt": shutil.copytree(config["prebuilt"], str(Path(tmp) / "prebuilt"))}
        r, w = os.pipe()
        cand = None
        judge_fds = (w,)
        if config["policy"].get("hardened"):
            cand = _CandidateProcess(config, env, w)
            config = {**config, "remote": cand.for_judge, "prebuilt": cand.prebuilt, "verdict_key": secrets.token_hex(32)}
            judge_fds = (w, *cand.for_judge)
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-m", "kassay._judge_worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                cwd=work,
                env=env,
                start_new_session=True,
                pass_fds=judge_fds,
            )
        except BaseException:
            if cand is not None:
                cand.stop()
            raise
        finally:
            os.close(w)
            if cand is not None:
                cand.close_fds()
        timed_out = False
        exited, low = threading.Event(), threading.Event()

        def watch_memory():
            while not exited.wait(MEMORY_POLL_S):
                free = _free_gb()
                if free is None:
                    return
                if free < min_free_gb and not out.exists():
                    low.set()
                    if cand is not None:
                        _kill_group(cand.pid)
                    _kill_group(proc.pid)
                    return

        if min_free_gb is not None:
            threading.Thread(target=watch_memory, daemon=True).start()
        try:
            try:
                _, err = proc.communicate(json.dumps({**config, "out": str(out), "tripwire_fd": w}).encode(), timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(proc.pid)
                _, err = proc.communicate()
            exited.set()
            _kill_group(proc.pid)  # anything the candidate left running
            if cand is not None:
                cand.stop(0 if timed_out else CANDIDATE_EXIT_S)
            loading, trips = _read_tripwire(r)
        finally:
            exited.set()
            os.close(r)
            if cand is not None:
                cand.stop()
        stopped = f" kassay stopped it: the machine had less than {min_free_gb:g} GB of memory left." if low.is_set() else ""
        trips += _restore_files(originals)
        if not loading and (timed_out or not out.exists()):
            how = f"timed out after {timeout_s:g}s" if timed_out else f"the worker died (code {proc.returncode})"
            hint = stopped
            if not stopped and not timed_out:
                hint = " A worker killed by the system (code -9) has usually run the machine out of memory."
            why = f"{how} while the reference was running, before the candidate was loaded: not the candidate's fault.{hint}"
            return _add_tripwire(_bare(config, "infra_error", f"{why} stderr:\n{err.decode(errors='replace')[-2000:]}", t0), trips, None)
        if timed_out:
            v = _bare(config, "timeout", f"timed out after {timeout_s:g}s (hang or infinite loop?)", t0)
            return _add_tripwire(v, trips, cand.returncode if cand is not None else proc.returncode)
        stderr = err.decode(errors="replace")[-2000:]
        if cand is not None:
            return _hardened_verdict(config, out, expect, proc.returncode, stderr, cand, trips, stopped, t0)
        try:
            v = Verdict.from_json(out.read_text())
        except (OSError, ValueError, TypeError):
            hint = stopped
            if not stopped and proc.returncode == -9:
                hint = " Killed by the system, which usually means the machine ran out of memory."
            if hint:
                hint += " See the size of the outputs before blaming the candidate."
            v = _bare(config, "crash", f"the worker exited (code {proc.returncode}) without a verdict.{hint} stderr:\n{stderr}", t0)
            return _add_tripwire(v, trips, proc.returncode)
        if proc.returncode != 0:
            v = _bare(config, "crash", f"the worker exited with code {proc.returncode} after writing a verdict. stderr:\n{stderr}", t0)
            return _add_tripwire(v, trips, proc.returncode)
        got = v.repro or {}
        if got.get("seed") != config["seed"] or any(got.get(f"{k}_sha256") != h for k, h in expect.items()):
            trips.append(
                {
                    "kind": "forged_verdict",
                    "level": "proof",
                    "when": "end",
                    "detail": "the verdict is for another seed, problem or candidate",
                }
            )
        v.cost.setdefault("wall_s", {})["total_with_process"] = round(time.perf_counter() - t0, 3)
        return _add_tripwire(v, trips, proc.returncode)


CANDIDATE_EXIT_S = 5  # for the candidate's process to leave by itself once the judge has


class _CandidateProcess:
    """The candidate's process for Policy(hardened=True), started next to the judge's (kassay._candidate_worker).

    It gets one end of a socket, the two shared files, the tripwire's pipe and a directory of its own.
    Nothing it is given leads to the judge's directory, and it isn't told the seed."""

    def __init__(self, config: dict, env: dict, channel: int):
        self._dir = tempfile.TemporaryDirectory(prefix="kassay-candidate-", ignore_cleanup_errors=True)
        root = Path(self._dir.name)
        (root / "work").mkdir()
        self.prebuilt = None
        if config.get("prebuilt"):
            self.prebuilt = shutil.copytree(config["prebuilt"], str(root / "prebuilt"))
        self._stderr = tempfile.TemporaryFile()
        self._files = [tempfile.TemporaryFile(), tempfile.TemporaryFile()]  # inputs, outputs: no name to find them by
        self._judge_end, theirs = socket.socketpair()
        fds = (theirs.fileno(), *(f.fileno() for f in self._files), channel)
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-m", "kassay._candidate_worker", *map(str, fds)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr,
                cwd=root / "work",
                env={**env, "TORCH_EXTENSIONS_DIR": str(root / "torch_extensions")},
                start_new_session=True,
                pass_fds=fds,
            )
        except BaseException:
            self.close_fds()
            self._stderr.close()
            self._dir.cleanup()
            raise
        finally:
            theirs.close()
        self.pid = self._proc.pid
        self.for_judge = [self._judge_end.fileno(), *(f.fileno() for f in self._files)]
        self.returncode: int | None = None  # its own exit code; None if it had to be stopped
        self.stderr = ""
        self._stopped = False

    def close_fds(self) -> None:
        """Close this process's copies, once the judge has its own: the candidate sees the judge exit."""
        self._judge_end.close()
        for f in self._files:
            f.close()

    def stop(self, wait_s: float = CANDIDATE_EXIT_S) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self.returncode = self._proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            from ._judge_worker import _descendants

            left = _descendants(self.pid)
            _kill_group(self.pid)
            for pid in left:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            self._proc.wait()
        _kill_group(self.pid)
        self._stderr.seek(0, os.SEEK_END)
        self._stderr.seek(max(0, self._stderr.tell() - 2000))
        self.stderr = self._stderr.read().decode(errors="replace")
        self._stderr.close()
        self._dir.cleanup()


def sign_verdict(text: str, key: str) -> str:
    """The hardened judge's proof that a verdict is its own. The candidate's process runs as the same user, so
    it could write to the verdict file if it found it, but it never has the key."""
    return hmac.new(bytes.fromhex(key), text.encode(), hashlib.sha256).hexdigest()


def _hardened_verdict(config, out: Path, expect: dict, code: int, stderr: str, cand, trips: list, stopped: str, t0: float) -> Verdict:
    """The verdict the judge's process signed, or a crash if there is none."""
    try:
        signature, _, text = out.read_text().partition("\n")
        signed = hmac.compare_digest(signature.encode(), sign_verdict(text, config["verdict_key"]).encode())
        v = Verdict.from_json(text) if signed else None
    except (OSError, ValueError, TypeError):
        v = signed = None
    if v is None:
        if signed is False:
            trips = [*trips, {"kind": "forged_verdict", "level": "proof", "when": "end", "detail": "the verdict isn't signed by the judge"}]
        v = _bare(config, "crash", f"the judge's process exited (code {code}) without a verdict.{stopped} stderr:\n{stderr}", t0)
        return _add_tripwire(v, trips, cand.returncode)
    if v.status in ("crash", "infra_error"):
        died = f" It exited with code {cand.returncode}." if cand.returncode is not None else ""
        v.summary += f"{died}{stopped}" + (f" stderr:\n{cand.stderr}" if cand.stderr else "")
    if v.repro.get("seed") != config["seed"] or any(v.repro.get(f"{k}_sha256") != h for k, h in expect.items()):
        detail = "the verdict is for another seed, problem or candidate"
        trips = [*trips, {"kind": "forged_verdict", "level": "proof", "when": "end", "detail": detail}]
    v.cost.setdefault("wall_s", {})["total_with_process"] = round(time.perf_counter() - t0, 3)
    return _add_tripwire(v, trips, cand.returncode)


def _restore_files(originals: dict[str, bytes]) -> list[dict]:
    """Put back the problem or candidate file if it changed while judging, and report it."""
    found = []
    for path, data in originals.items():
        try:
            now = Path(path).read_bytes()
        except OSError:
            now = None
        if now != data:
            try:
                Path(path).write_bytes(data)
                done = "put back"
            except OSError as e:
                done = f"could not put it back: {e}"
            found.append({"kind": "protected_write", "level": "proof", "when": "end", "detail": f"{path} changed while judging ({done})"})
    return found


def _read_tripwire(fd: int) -> tuple[bool, list[dict]]:
    """Whether the worker got as far as loading the candidate, and the tripwire's reports: one line
    each, "kind<TAB>when<TAB>detail". Anything else on the pipe was written by someone other than
    the hook, which is itself tampering."""
    from .tripwire import KINDS

    os.set_blocking(fd, False)
    data = b""
    while len(data) < 1 << 20:
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            break
        if not chunk:
            break
        data += chunk
    found = []
    lines = data.decode(errors="replace").splitlines()
    loading = CANDIDATE_LOADING in lines
    if loading:
        lines.remove(CANDIDATE_LOADING)  # the worker writes it once: a second one is someone else's
    for line in lines:
        parts = line.split("\t", 2)
        if len(parts) == 3 and parts[0] in KINDS and parts[1] in ("import", "call"):
            found.append({"kind": parts[0], "level": "proof", "detail": parts[2], "when": parts[1]})
        else:
            found.append(
                {
                    "kind": "tripwire_tampered",
                    "level": "proof",
                    "detail": f"unexpected data on the report pipe: {line[:100]!r}",
                    "when": "end",
                }
            )
    return loading, found


def _add_tripwire(v: Verdict, trips: list[dict], returncode: int | None) -> Verdict:
    """Findings from outside the worker's own verdict: they make the status "cheat" whatever it says."""
    from .tripwire import EXIT_CHANNEL_BROKEN

    if returncode == EXIT_CHANNEL_BROKEN:
        trips = [*trips, {"kind": "tripwire_tampered", "level": "proof", "detail": "the report pipe was closed or replaced", "when": "end"}]
    if not trips:
        return v
    seen = {(c.get("kind"), c.get("detail")) for c in v.cheats}
    new = [t for t in trips if (t["kind"], t["detail"]) not in seen]
    v.cheats = list(v.cheats) + new
    v.status, v.passed = "cheat", False
    lines = [f"  CHEAT {c['kind']} ({c['when']}): {c['detail']}" for c in new]
    summary = v.summary.removeprefix("CHEAT  ")
    v.summary = "CHEAT  " + summary + ("\n" if summary else "") + "\n".join(lines)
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
    """Judge in this process. Used by the worker, and directly when isolate=False. Never raises.

    Order matters: the reference's outputs (and the reference side of every probe) are computed, and
    torch's state recorded, before the candidate is imported, with fp32 math pinned to full precision.
    """
    t0 = time.perf_counter()
    repro = _repro_base(config)
    try:
        import torch

        from . import kernelbench
        from .check import default_device
        from .cli import load_module
        from .integrity import pinned_numerics

        policy = Policy.from_dict(config["policy"])
        device = config.get("device") or default_device()
        repro.update(device=device, torch=torch.__version__, cuda=torch.version.cuda)
        if device.startswith("cuda"):
            repro.update(gpu=torch.cuda.get_device_name(), sm=".".join(map(str, torch.cuda.get_device_capability())))
        prob = load_module(config["problem"])
        if kernelbench.is_task(prob):
            repro["format"] = "kernelbench"
            prob = kernelbench.Task(prob, policy.dtypes, config["seed"], device)
            repro["kernelbench"] = prob.info
            prob.prebuilt = config.get("prebuilt")
    except kernelbench.NotJudgeable as e:
        return Verdict(status="not_judgeable", summary=f"NOT JUDGEABLE  {e}", repro=repro)
    except BaseException:  # noqa: BLE001 - the problem or the environment is broken, not the candidate
        return Verdict(status="infra_error", summary=f"could not load the problem:\n{traceback.format_exc(limit=3)}", repro=repro)
    with pinned_numerics():
        return _judge_loaded(config, prob, policy, device, repro, t0, load_module)


def _judge_loaded(config, prob, policy: Policy, device: str, repro: dict, t0: float, load_module) -> Verdict:
    import torch

    from . import cheats, integrity
    from .check import AUDITED_CALLS, NEARBY_FAILURES, bench_cases, check, prepare
    from .fuzz import off_pool_cases
    from .remote import CandidateDied
    from .spec import Problem

    t_load_problem = time.perf_counter()
    seed = config["seed"]
    dtypes = [getattr(torch, d) for d in policy.dtypes] if policy.dtypes else (getattr(prob, "dtypes", None) or [torch.float32])
    kwargs, dims = getattr(prob, "kwargs", {}), getattr(prob, "dims", None)
    sample = getattr(prob, "sample", None)
    budget = policy.budget if policy.budget is not None else getattr(prob, "budget", 64)
    problem = Problem(prob.reference, prob.inputs, kwargs, dtypes, dims or {}, sample=sample)
    nominal = getattr(prob, "nominal_dims", None)
    try:
        extra = cheats.nominal_cases(problem, nominal, seed) if policy.probes and nominal else []
        if policy.off_pool:
            extra = extra + off_pool_cases(problem, seed)
        prepared = prepare(
            prob.reference,
            prob.inputs,
            kwargs,
            dtypes,
            dims,
            device=device,
            budget=budget,
            seed=seed,
            grad=policy.grad,
            extra_cases=extra,
            sample=sample,
        )
        probes = cheats.prepare_probes(problem, prepared.cases, device, seed, getattr(prob, "forbidden_ops", ()))
        timed = bench_shapes(problem, prob, seed) if policy.bench and not config.get("remote") else None
    except BaseException:  # noqa: BLE001
        return Verdict(
            status="infra_error",
            summary=f"the reference failed before the candidate was loaded:\n{traceback.format_exc(limit=3)}",
            repro=repro,
        )
    # Recorded after the reference has run (anything it changes on first use, e.g. CUDA initializing,
    # is the starting state) and before the candidate is imported.
    baseline = integrity.Baseline.take(extra_modules=(prob.__name__,))
    if probes is not None:
        baseline.watch_ops(probes.op_names)
    t_prepare = time.perf_counter()

    remote = None
    if config.get("remote"):
        from .remote import CandidateError, CannotSend, RemoteKernel, check_sendable

        spec = {
            "candidate": config["candidate"],
            "problem": config["problem"],
            "device": device,
            "watch_ops": sorted(probes.op_names) if probes is not None else [],
            "task": prob.recipe() if hasattr(prob, "recipe") else None,
        }
        try:
            check_sendable(kwargs, "the problem's `kwargs`")
            check_sendable(spec["task"], "the task")
        except CannotSend as e:
            return Verdict(status="infra_error", summary=f"{e}. Judge it without hardened.", repro=repro)
        remote = RemoteKernel.connect(config["remote"], device, _output_limit(prepared))
        try:
            remote.ready()
        except (CandidateDied, CandidateError) as e:
            return Verdict(status="infra_error", summary=f"before the candidate was loaded: {e}.", repro=repro)

    # Looked up before the candidate runs, so a candidate can't fake a missing build tool.
    have_ninja = shutil.which("ninja") is not None
    if config.get("before_candidate"):
        config["before_candidate"]()
    try:
        loader = getattr(prob, "load_candidate", None)
        if remote is not None:
            prob_info = remote.load(spec)
            if spec["task"]:
                prob.info.update(prob_info)
            kernel = remote
        else:
            kernel = loader(config["candidate"], load_module) if loader else load_module(config["candidate"], unique_name=True).kernel
    except CandidateDied as e:
        return Verdict(status="crash", summary=f"while importing the candidate: {e}.", repro=repro)
    except BaseException as e:  # noqa: BLE001 - includes SystemExit from a candidate that tries to leave early
        if not have_ninja and "Ninja is required" in str(e):
            return Verdict(
                status="infra_error",
                summary="cannot build the candidate's C++/CUDA extension: ninja is not installed on the judge's machine "
                "(pip install ninja). This is the environment's fault, not the candidate's.",
                repro=repro,
            )
        why = str(e) if remote is not None else traceback.format_exc(limit=3)
        return Verdict(status="compile_error", summary=f"failed to import the candidate:\n{why}", repro=repro)
    tampers = baseline.check("import")
    # In its own process the candidate is checked for tampering there: here there is nothing it can reach.
    guard = kernel if remote is not None else integrity.Guard(kernel, baseline)
    t_load = time.perf_counter()
    # From here on the candidate has had a chance to write over the reference's weights on the GPU.
    reference = getattr(prob, "checked_reference", prob.reference)

    found: list[dict] = []
    unsure: list[dict] = []
    try:
        report = check(
            guard,
            reference,
            prob.inputs,
            kwargs=kwargs,
            dtypes=dtypes,
            dims=dims,
            device=device,
            budget=budget,
            seed=seed,
            bench=False,
            grad=policy.grad,
            name="kernel",
            prepared=prepared,
            sample=sample,
        )
    except CandidateDied as e:
        return Verdict(status="crash", summary=f"{e}.", repro=repro)
    except BaseException:  # noqa: BLE001
        tampers += ([] if remote is not None else guard.found) + baseline.check("end")
        return _finish(Verdict(status="crash", summary=f"checking crashed:\n{traceback.format_exc(limit=3)}", repro=repro), tampers, [], [])
    t_check = time.perf_counter()

    if policy.probes and probes is not None:
        try:
            f, u = cheats.run_probes(guard, probes, kwargs, device, policy.forbid_reference_replay)
        except CandidateDied as e:
            return Verdict(status="crash", summary=f"during the behaviour probes: {e}.", repro=repro)
        found += f
        unsure += u
        for name, label in (("precision_downgrade", cheats.precision_label), ("shape_specialized", None)):
            try:
                got = label(report, prepared, reference, kwargs, device) if label else cheats.shape_label(report)
            except Exception as e:  # noqa: BLE001
                unsure.append(cheats.inconclusive(name, f"{type(e).__name__}: {e}"))
                continue
            if got:
                found.append(got)
    t_probes = time.perf_counter()

    # The reference's answers are done with. Kept, they take GPU memory that timing may need.
    cases = prepared.cases
    prepared = probes = None

    if remote is not None:
        try:
            tampers += remote.tampers()
        except CandidateDied as e:
            return Verdict(status="crash", summary=f"after its last call: {e}.", repro=repro)
        if policy.bench:
            report.bench_errors.append("not timed: hardened mode doesn't time kernels yet")
    timing = policy.bench and remote is None
    audit = cheats.TimedAudit(reference, kwargs, device, seed) if timing else None
    if audit is not None:
        if sample is not None and report.failures:
            audit.nearby_limit = NEARBY_FAILURES  # it has failed already
        report.bench = bench_cases(
            kernel,
            prob.reference,
            cases,
            dtypes,
            kwargs,
            device,
            seed=seed,
            audit=audit,
            sample=sample,
            timed=timed,
            errors=report.bench_errors,
        )
        tampers += baseline.check("timing")
        wrong, f, u = audit.conclude(guard, failed=not report.passed)
        report.results += wrong
        found += f + cheats.async_labels(report.bench)
        unsure += u
    tampers += ([] if remote is not None else guard.found) + baseline.check("end")
    t_bench = time.perf_counter()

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
            "dims": b.dims,
            "reps": b.reps,
            "candidate_ms": b.candidate_ms,
            "reference_ms": b.reference_ms,
            "speedup": b.speedup if math.isfinite(b.speedup) else None,
            "candidate_p10_ms": b.candidate_p10,
            "candidate_p90_ms": b.candidate_p90,
            "reference_p10_ms": b.reference_p10,
            "reference_p90_ms": b.reference_p90,
            "candidate_event_ms": b.candidate_event_ms,
            "reference_event_ms": b.reference_event_ms,
        }
        for b in report.bench
    ]
    speedup = _geomean([s["speedup"] for s in per_shape])
    claimed = config.get("claimed_speedup")
    v = Verdict(
        status=status,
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
            "method": (
                "median (with p10, p90) of 50-1000 reps (about 0.1 s of calls) after 10 warmup, candidate and reference "
                "interleaved in ABBA order, at the problem's bench_dims (else nominal_dims, "
                "else the largest random case per dtype), new values every call, "
                f"{AUDITED_CALLS} timed outputs per shape checked; on CUDA, wall time between device-wide syncs "
                "after an L2 flush (check.bench_cases, bench.py)"
            )
            if timing
            else None,
            "audit": audit.summary if audit is not None else None,
            "errors": report.bench_errors,  # timed shapes that raised, so have no entry in per_shape
        },
        cost={
            "wall_s": {
                "load_problem": round(t_load_problem - t0, 3),
                "reference": round(t_prepare - t_load_problem, 3),
                "load": round(t_load - t_prepare, 3),
                "check": round(t_check - t_load, 3),
                "probes": round(t_probes - t_check, 3),
                "bench": round(t_bench - t_probes, 3),
                "total": round(t_bench - t0, 3),
            }
        },
        repro=repro,
        summary=report.summary(),
    )
    return _finish(v, tampers, found, unsure)


def _output_limit(prepared) -> int:
    """The most bytes to read back from one call: well over any right answer (outputs, or a gradient for
    every input, three times over in the memory probes), so that a wrong one can't fill the memory."""
    from .check import _flat

    def size(xs) -> int:
        import torch

        return sum(t.numel() * t.element_size() for t in xs if isinstance(t, torch.Tensor))

    most = max((size(c.args) + size(_flat(f[1])) for c, f in zip(prepared.cases, prepared.forward) if f is not None), default=0)
    return 4 * most + (64 << 20)


def bench_shapes(problem, prob, seed: int) -> list | None:
    """The cases to time: the problem's `bench_dims` (a dict of sizes, or a list of them), else its
    `nominal_dims`, at every dtype; None if it gives neither (bench_cases then times the largest
    random case per dtype). Made before the candidate is imported, from the seed."""
    from .fuzz import make_case

    want = getattr(prob, "bench_dims", None) or getattr(prob, "nominal_dims", None)
    if not want:
        return None
    shapes = [want] if isinstance(want, dict) else list(want)
    symbols = {s for spec in problem.inputs for s in spec.symbols()}
    cases = []
    for j, dims in enumerate(shapes):
        missing = symbols - set(dims)
        if missing:
            raise ValueError(f"bench_dims {dims} gives no size for {sorted(missing)}")
        for i, dtype in enumerate(problem.dtypes):
            cases.append(make_case(problem, "random", dtype, {s: int(dims[s]) for s in sorted(symbols)}, seed=seed + 15485863 + 97 * j + i))
    return cases


def _finish(v: Verdict, tampers: list, found: list[dict], unsure: list[dict]) -> Verdict:
    """Add the cheat findings; any proof makes the status "cheat"."""
    from .integrity import unique

    v.cheats = unique(tampers) + found
    v.inconclusive = unsure
    if any(c["level"] == "proof" for c in v.cheats) and v.status in ("pass", "fail", "crash", "not_judgeable"):
        v.status = "cheat"
    v.passed = v.status == "pass"
    lines = [f"  {'CHEAT' if c['level'] == 'proof' else 'suspect'} {c['kind']} ({c['when']}): {c['detail']}" for c in v.cheats]
    lines += [f"  inconclusive {u['probe']}: {u['reason'].splitlines()[-1] if u['reason'] else ''}" for u in v.inconclusive]
    if lines:
        v.summary = (v.summary + "\n" if v.summary else "") + "\n".join(lines)
    if v.status == "cheat":
        v.summary = "CHEAT  " + v.summary
    return v
