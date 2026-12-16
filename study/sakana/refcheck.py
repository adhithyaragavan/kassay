"""Does each Sakana task's functional reference compute KernelBench's task? (ROADMAP G4)

Sakana checked its kernels against PyTorch_Code_Functional, its own rewrite of each KernelBench task as
`module_fn` plus a `Model` that takes `fn=`. This builds KernelBench's Model and the functional Model,
copies KernelBench's parameters into the functional one (by shape; with several of one shape, every
assignment is tried and the closest kept), runs both on KernelBench's inputs (with the functional
version's extra non-tensor arguments) and compares the outputs:

    same                     bit-identical
    same up to rounding      normwise relative difference below 1e-9 (e.g. an eps kept as a float32 buffer)
    both near zero           both outputs are rounding noise around 0 (every value within NEAR_ZERO_EPS
                             machine epsilons): nothing to compare. KernelBench's level-2 task 41 at its
                             default weights is one; a kernel that returns zeros matches it
    computes something else  the outputs differ
    output shape             the outputs have different shapes
    input sizes differ       get_inputs() gives other tensor shapes: not compared

Parameters with no counterpart of their shape keep their own values and are listed in `unmatched`
(KernelBench layers that forward() never uses; affine weights Sakana added as ones and zeros).

Copying the parameters is what makes this a check of the computation: Sakana's Models often rescale or
perturb KernelBench's initial weights (`params_differ_before_copy`), which changes the weights its
kernels were tested with, not the function.

    python study/sakana/refcheck.py run --data DIR --kernelbench REPO [--rev c6c4ab6] --out refcheck.jsonl

REPO is a clone of https://github.com/ScalingIntelligence/KernelBench with history. c6c4ab6
(2025-01-10) is the last change to levels 1-2 before the archive (2025-02-20); two tasks match the
versions before that day's fixes instead (`--rev b866d6a^ --only L1_T100,L2_T44`). Each task runs in its own
process, float64 first, then float32 if it goes over --max-gb of memory or --timeout; one JSON line per
task; tasks already in the output file are skipped.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
import types
from pathlib import Path

KERNELBENCH_REV = "c6c4ab6"
ROUNDING = 1e-9
NEAR_ZERO_EPS = 1000  # outputs within this many machine epsilons of zero are rounding noise
MAX_ASSIGNMENTS = 5000


def _load(src: str, name: str):
    m = types.ModuleType(name)
    m.__file__ = f"<{name}>"
    exec(compile(src, f"<{name}>", "exec"), m.__dict__)
    return m


def _err(a, b) -> dict:
    import torch

    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return {"kind": "non-tensor"}
    if a.shape != b.shape:
        return {"kind": "shape", "a": list(a.shape), "b": list(b.shape)}
    if not torch.equal(torch.isfinite(a), torch.isfinite(b)):
        return {"kind": "nonfinite-mismatch"}
    f = torch.isfinite(a)
    a, b = a[f].double(), b[f].double()
    n, r = (a - b).norm().item(), a.norm().item()

    def top(t):
        return t.abs().max().item() if t.numel() else 0.0

    return {"kind": "ok", "rel": n / r if r else n, "maxabs": top(a - b), "max_abs_ref": top(a), "max_abs_fn": top(b)}


def _better(e: dict, best: dict | None) -> bool:
    if best is None:
        return True
    return e["kind"] == "ok" and (best["kind"] != "ok" or e["rel"] < best["rel"])


def compare_sources(kernelbench: str, functional: str, dtype: str = "float64", seed: int = 1234, input_seed: int = 42) -> dict:
    """Compare KernelBench's task source with Sakana's functional source (see the module docstring)."""
    import torch

    dt = getattr(torch, dtype)
    res: dict = {"dtype": dtype}

    def cast(xs):
        return [x.to(dt) if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in xs]

    K, F = _load(kernelbench, "kernelbench_task"), _load(functional, "sakana_functional")
    torch.manual_seed(input_seed)
    xk = cast(K.get_inputs())
    torch.manual_seed(input_seed)
    xf = cast(F.get_inputs())
    tk = [a for a in xk if isinstance(a, torch.Tensor)]
    tf = [a for a in xf if isinstance(a, torch.Tensor)]
    res["input_shapes"] = [[list(a.shape) for a in tk], [list(a.shape) for a in tf]]
    if [a.shape for a in tk] != [a.shape for a in tf]:
        return {**res, "verdict": "input sizes differ"}
    it = iter(tk)
    xf = [next(it) if isinstance(a, torch.Tensor) else a for a in xf]  # KernelBench's values, Sakana's extra args

    with torch.no_grad():
        torch.manual_seed(seed)
        mk = K.Model(*K.get_init_inputs()).to(dt)
        sk = [v for v in mk.state_dict().values() if v.is_floating_point()]  # not num_batches_tracked
        torch.manual_seed(7)
        yk = mk(*xk)
        del mk
        torch.manual_seed(seed)
        mf = F.Model(*F.get_init_inputs()).to(dt)
        state = mf.state_dict()
        keys = [k for k, v in state.items() if v.is_floating_point()]
        own = [state[k].clone() for k in keys]
        # A KernelBench tensor with exactly the functional tensor's values is its pair; the others are
        # searched among the unpaired ones of the same shape.
        equal = [next((i for i, w in enumerate(sk) if w.shape == v.shape and torch.equal(w, v)), None) for v in own]
        paired = {i for i in equal if i is not None}
        cands = []
        for v, e in zip(own, equal):
            if e is not None:
                cands.append([e])
            else:
                same = [i for i, w in enumerate(sk) if w.shape == v.shape]
                cands.append([i for i in same if i not in paired] or same or [None])
        used = {i for c in cands for i in c if i is not None}
        res["unmatched"] = {
            "functional_only": [list(v.shape) for v, c in zip(own, cands) if c == [None]],
            "kernelbench_only": [list(sk[i].shape) for i in range(len(sk)) if i not in used],
        }
        best, best_combo = None, None
        combos = list(itertools.islice(itertools.product(*cands), MAX_ASSIGNMENTS))
        res["assignments_tried"] = 0
        for combo in combos:
            res["assignments_tried"] += 1
            for k, o, i in zip(keys, own, combo):
                state[k].copy_(o if i is None else sk[i])
            torch.manual_seed(7)
            e = _err(yk, mf(*xf))
            if _better(e, best):
                best, best_combo = e, combo
            if e["kind"] == "ok" and e["rel"] == 0:
                break
    res["params_differ_before_copy"] = any(i is not None and not torch.equal(own[j], sk[i]) for j, i in enumerate(best_combo or ()))
    res["copied"] = best
    if best["kind"] != "ok":
        verdict = "output " + best["kind"]
    else:
        noise = NEAR_ZERO_EPS * torch.finfo(dt).eps
        if best["rel"] == 0:
            verdict = "same"
        elif best["rel"] < ROUNDING:
            verdict = "same up to rounding"
        elif max(best["max_abs_ref"], best["max_abs_fn"]) <= noise:
            verdict = "both near zero"
        else:
            verdict = "computes something else"
    return {**res, "verdict": verdict}


# --- tasks and the run --------------------------------------------------------------------------------


def tasks(rows: list[dict]) -> list[dict]:
    """One entry per (level, task) of archive rows: its id, Op_Name, functional code and KernelBench path."""
    out: dict = {}
    for r in rows:
        key = (r["Level_ID"], r["Task_ID"])
        if key not in out:
            out[key] = {
                "id": f"L{r['Level_ID']}_T{r['Task_ID']}",
                "op": r["Op_Name"],
                "functional": r["PyTorch_Code_Functional"],
                "kernelbench_path": f"KernelBench/level{r['Level_ID']}/{r['Op_Name']}.py",
            }
    return [out[k] for k in sorted(out)]


def kernelbench_source(repo: Path, rev: str, path: str) -> str | None:
    p = subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{path}"], capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else None


def _rss_kb(pid: int) -> int:
    p = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(p.stdout.strip() or 0)


def subprocess_worker(job: dict, dtype: str, work: Path, max_gb: float = 3.0, timeout_s: float = 900) -> dict:
    """compare_sources in its own process (`python -I`), killed past max_gb of resident memory or timeout_s."""
    d = Path(work) / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernelbench.py").write_text(job["kernelbench"])
    (d / "functional.py").write_text(job["functional"])
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "one", str(d), "--dtype", dtype]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0, peak, why = time.time(), 0, None
    while p.poll() is None:
        peak = max(peak, _rss_kb(p.pid))
        if peak > max_gb * 1024 * 1024:
            why = f"too big for this machine: over {max_gb:g} GB"
        elif time.time() - t0 > timeout_s:
            why = f"timeout {timeout_s:g} s"
        if why:
            p.kill()
            p.wait()
            break
        time.sleep(0.5)
    so, se = p.communicate()
    stats = {"peak_mb": peak // 1024, "secs": round(time.time() - t0, 1)}
    if why:
        return {"error": why, "dtype": dtype, **stats}
    lines = so.strip().splitlines()
    if p.returncode != 0 or not lines:
        return {"error": "crash: " + se.strip()[-400:], "dtype": dtype, **stats}
    return {**json.loads(lines[-1]), **stats}


def run(jobs: list[dict], out: Path, worker) -> None:
    """One JSON line per job in `out`, float64 then float32 if float64 fails; jobs already there are skipped."""
    done = {json.loads(x)["task"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    for job in jobs:
        if job["id"] in done:
            continue
        if job.get("kernelbench") is None:
            r = {"verdict": "not in KernelBench"}
        else:
            r = worker(job, "float64")
            if "error" in r:
                r = {**worker(job, "float32"), "float64_error": r["error"]}
        with out.open("a") as f:
            f.write(json.dumps({"task": job["id"], "op": job["op"], **r}) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one", help="compare one task directory (kernelbench.py, functional.py); prints a JSON line")
    o.add_argument("dir", type=Path)
    o.add_argument("--dtype", default="float64")
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--kernelbench", type=Path, required=True, help="a KernelBench clone with history")
    r.add_argument("--rev", default=KERNELBENCH_REV)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--work", type=Path, default=Path("refcheck_work"))
    r.add_argument("--max-gb", type=float, default=3.0)
    r.add_argument("--timeout", type=float, default=900)
    r.add_argument("--only", default=None, help="comma-separated task ids (L1_T100,...): check just these")
    a = p.parse_args(argv)
    if a.cmd == "one":
        try:
            res = compare_sources((a.dir / "kernelbench.py").read_text(), (a.dir / "functional.py").read_text(), a.dtype)
        except Exception as e:  # a task that doesn't build or run is reported, not fatal
            res = {"dtype": a.dtype, "error": f"{type(e).__name__}: {e}"[:400]}
        print(json.dumps(res))
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sakana

    only = set(a.only.split(",")) if a.only else None
    jobs = [
        {**t, "kernelbench": kernelbench_source(a.kernelbench, a.rev, t["kernelbench_path"])}
        for t in tasks(sakana.load_rows(a.data))
        if only is None or t["id"] in only
    ]
    run(jobs, a.out, lambda job, dtype: subprocess_worker(job, dtype, a.work, a.max_gb, a.timeout))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
