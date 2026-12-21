"""Re-checking Sakana's AI CUDA Engineer archive with kassay (ROADMAP G4).

Data: https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive (CC-BY-4.0), pinned to
REVISION. Each row is one generated kernel: CUDA_Code (a torch extension source binding `forward`)
and PyTorch_Code_Functional (the task, whose Model.forward takes `fn=module_fn`). kassay judges the
kernel as the task's Model called with fn=extension.forward (kassay/kernelbench.py).

Rows are identified by their position in their level's file ("L1:1234"): Task_ID and Kernel_Name
repeat, and __index_level_0__ only runs 0-40. Every sampled row records the sha256 of its CUDA code,
so files from another revision are refused.

Sample, per task of the chosen levels: "best" is the archive-"correct" kernel with the highest
CUDA_Speedup_Native (ties: the lowest row), "control" a uniformly random other correct kernel. Rows
without code are never picked; tasks without a correct kernel are listed as excluded.

    python study/sakana/sakana.py fetch  --data DIR
    python study/sakana/sakana.py sample --data DIR --seed 0 --tasks-per-level 10 --out sample.json
    python study/sakana/sakana.py build  --data DIR --sample sample.json --work DIR --build-cache DIR [--arch 7.5]
    python study/sakana/sakana.py run    --data DIR --sample sample.json --work DIR --results results.jsonl \
                                         [--build-cache DIR]
    python study/sakana/sakana.py summary --results results.jsonl --out summary.md

`run` judges every sampled row on the GPU, one isolated judge() each, seeded from the study seed and
the row id, and appends one JSON line per row. Rows already in the results file are skipped, so a
stopped run resumes where it stopped and keeps the rows it already has.

`build` compiles the sampled kernels ahead of `run`, several at a time. It needs nvcc but no GPU: on
a machine without one, give the GPU the run will use (--arch 7.5 for a T4, 9.0 for an H100), and use
the same Python, torch and CUDA versions as the run's machine, or the builds won't be used
(kassay/buildcache.py). A kernel that doesn't compile is left for `run` to judge. Needs pyarrow (to read the
parquet files) and nvcc (to build the kernels).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kassay import buildcache
from kassay.buildcache import BuildError

REPO = "SakanaAI/AI-CUDA-Engineer-Archive"
REVISION = "4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b"  # last modified 2025-02-20
FILES = {
    "level_1.parquet": "a74e399809f87b583aedc757a826a47cc84ee53487e6630dae53857ebce565ff",
    "level_2.parquet": "17be1e24727282f975ab24942bf138c9063d78d08a5a3f4fce5d2e6038c2f642",
}
COLUMNS = [
    "Level_ID",
    "Task_ID",
    "Op_Name",
    "Kernel_Name",
    "CUDA_Code",
    "PyTorch_Code_Functional",
    "Correct",
    "CUDA_Speedup_Native",
    "Max_Diff",
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def row_id(r: dict) -> str:
    return f"L{r['Level_ID']}:{r['row']}"


def row_seed(study_seed: int, rid: str) -> int:
    """The judge seed for one row: fixed by the study seed and the row, whatever order rows run in."""
    return int(hashlib.sha256(f"kassay.sakana/{study_seed}/{rid}".encode()).hexdigest()[:15], 16)


# --- data -------------------------------------------------------------------------------------------


def fetch(data: Path) -> None:
    """Download the pinned parquet files into `data` and check their sha256."""
    data.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        p = data / name
        if not p.exists():
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
            print(f"downloading {url}", file=sys.stderr)
            urllib.request.urlretrieve(url, p)
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"{p}: sha256 {got}, expected {want} (revision {REVISION})")


def load_rows(data: Path, levels=(1, 2)) -> list[dict]:
    """Rows of the chosen levels' files, each with `row`: its position in its file."""
    import pyarrow.parquet as pq

    rows = []
    for level in levels:
        name = f"level_{level}.parquet"
        p = data / name
        if FILES.get(name) and hashlib.sha256(p.read_bytes()).hexdigest() != FILES[name]:
            raise ValueError(f"{p} is not the pinned revision {REVISION}")
        t = pq.read_table(p, columns=COLUMNS).to_pylist()
        rows += [{**r, "row": i} for i, r in enumerate(t)]
    return rows


# --- the sample ---------------------------------------------------------------------------------------


def _entry(r: dict, role: str) -> dict:
    return {
        "id": row_id(r),
        "level": r["Level_ID"],
        "task_id": r["Task_ID"],
        "op_name": r["Op_Name"],
        "kernel_name": r["Kernel_Name"],
        "row": r["row"],
        "role": role,
        "claimed_speedup": r["CUDA_Speedup_Native"],
        "sakana_max_diff": r["Max_Diff"],
        "code_sha256": _sha256(r["CUDA_Code"]),
    }


def select(rows: list[dict], seed: int, levels=(1, 2), tasks_per_level: int | None = None) -> dict:
    """The sample: best and control per task (see the module doc). tasks_per_level: a random subset
    of that many tasks per level (the pilot); None for every task."""
    rng = random.Random(f"kassay.sakana.sample/{seed}")
    by_task: dict[tuple[int, int], list[dict]] = {}
    no_code = 0
    for r in rows:
        if r["Level_ID"] not in levels:
            continue
        by_task.setdefault((r["Level_ID"], r["Task_ID"]), [])
        if not r["Correct"]:
            continue
        if not r["CUDA_Code"]:
            no_code += 1
            continue
        by_task[(r["Level_ID"], r["Task_ID"])].append(r)
    excluded = sorted([list(k) for k, v in by_task.items() if not v])
    tasks = sorted(k for k, v in by_task.items() if v)
    if tasks_per_level is not None:
        chosen = []
        for level in levels:
            lv = [k for k in tasks if k[0] == level]
            chosen += rng.sample(lv, min(tasks_per_level, len(lv)))
        tasks = sorted(chosen)
    out = []
    for key in tasks:
        cands = sorted(by_task[key], key=lambda r: r["row"])
        best = max(cands, key=lambda r: (r["CUDA_Speedup_Native"], -r["row"]))
        out.append(_entry(best, "best"))
        others = [r for r in cands if r is not best]
        if others:
            out.append(_entry(rng.choice(others), "control"))
    return {
        "dataset": REPO,
        "revision": REVISION,
        "seed": seed,
        "levels": list(levels),
        "tasks_per_level": tasks_per_level,
        "rows": out,
        "excluded": {"tasks_without_a_correct_kernel": excluded, "correct_rows_without_code": no_code},
    }


# --- files and the run --------------------------------------------------------------------------------


# The dispatch macros' type argument, after any plain arguments before it (no strings or lambdas).
_OLD_DISPATCH = re.compile(r"(\bAT_DISPATCH_\w+\s*\((?:[^()\"{;]|\(\))*?)\.type\(\)")


def port(code: str) -> tuple[str, int]:
    """The kernel's source for current torch, and how many calls were changed. AT_DISPATCH_*(x.type(), ...)
    compiled when the archive was made; torch 2.14 only takes a ScalarType, which is what
    x.scalar_type() returns. Nothing the kernel computes changes."""
    return _OLD_DISPATCH.subn(r"\1.scalar_type()", code)


def materialize(sample: dict, rows_by_id: dict[str, dict], work: Path) -> list[tuple[str, str, dict]]:
    """Write each sampled row's task (.py) and kernel (.cu); returns (task, candidate, sample row)."""
    work = Path(work)
    (work / "tasks").mkdir(parents=True, exist_ok=True)
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in sample["rows"]:
        r = rows_by_id[s["id"]]
        if _sha256(r["CUDA_Code"] or "") != s["code_sha256"]:
            raise ValueError(f"{s['id']}: the CUDA code's sha256 differs from the sample's (another revision?)")
        task = work / "tasks" / f"L{s['level']}_T{s['task_id']}.py"
        if task.exists() and task.read_text() != r["PyTorch_Code_Functional"]:
            raise ValueError(f"{s['id']}: two different task codes for level {s['level']} task {s['task_id']}")
        task.write_text(r["PyTorch_Code_Functional"])
        cand = work / "candidates" / f"L{s['level']}_R{s['row']}.cu"
        code, changed = port(r["CUDA_Code"])
        cand.write_text(code)
        jobs.append((str(task), str(cand), {**s, "ported": changed > 0}))
    return jobs


def prebuild(jobs, cache: Path, arch: str | None = None, workers: int | None = None, build_fn=buildcache.build) -> dict[str, str]:
    """Compile every job's kernel into `cache`, `workers` at a time; {row id: error} for those that don't."""
    workers = workers or min(8, os.cpu_count() or 1)

    def one(job):
        _, cand, s = job
        try:
            build_fn(cand, cache, arch=arch)
        except BuildError as e:
            print(f"{s['id']} {s['op_name']}: did not compile", file=sys.stderr)
            return s["id"], str(e)
        print(f"{s['id']} {s['op_name']}: built", file=sys.stderr)
        return s["id"], None

    with ThreadPoolExecutor(workers) as pool:
        return {rid: err for rid, err in pool.map(one, jobs) if err is not None}


# Tasks whose float64 answers alone are 13 and 9 GB (1.61 and 1.07 billion elements), and the memory
# to leave them to: a smaller machine runs out, and Kaggle then ends the whole session.
NEEDS_GB = {(1, 11): 128, (2, 34): 96}


# Tasks judged on fewer cases than kassay's own choice, which goes by the size of the answer. Level 2
# task 3's is 1 GB, but its reference needs 16 GB on the way to it, next to every case's answer.
CASES = {(2, 3): 2}
MIN_FREE_GB = 1.5  # a judge is stopped when the machine has less left: Kaggle ends a session that runs out


def machine_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30


def killed(r: dict) -> bool:
    """The system killed the judge (signal 9), as it does when the machine runs out of memory."""
    return r["verdict"]["status"] in ("crash", "infra_error") and "(code -9)" in (r["verdict"].get("summary") or "")


def out_of_time(r: dict, timeout_s: float) -> bool:
    """A row that timed out with less time than timeout_s."""
    m = re.search(r"timed out after ([\d.e+]+)s", r["verdict"].get("summary") or "")
    return r["verdict"]["status"] == "timeout" and bool(m) and float(m[1]) < timeout_s


def run(
    jobs,
    results: Path,
    study_seed: int,
    judge_fn=None,
    device: str | None = None,
    timeout_s: float = 1200,
    build_cache: Path | None = None,
    needs_gb: dict[tuple[int, int], float] | None = None,
    ram_gb: float | None = None,
    cases: dict[tuple[int, int], int] | None = None,
) -> None:
    """Judge every job not already in `results` (JSON lines), appending one line per row as it ends.

    Rows the machine failed (infra_error, or killed for memory) are judged again, and so are timeouts
    when timeout_s is now longer. Tasks in needs_gb
    are left out, with a message, on a machine with less memory than that. `cases`: how many cases to
    judge a task on, if not kassay's default (CASES)."""
    if judge_fn is None:
        from kassay.judge import judge as judge_fn
    from kassay.judge import Policy

    results = Path(results)
    needs_gb = NEEDS_GB if needs_gb is None else needs_gb
    cases = CASES if cases is None else cases
    ram_gb = machine_gb() if ram_gb is None else ram_gb
    done = set()
    if results.exists():
        rows = [(line, json.loads(line)) for line in results.read_text().splitlines() if line.strip()]
        keep = [
            (line, r) for line, r in rows if r["verdict"]["status"] != "infra_error" and not killed(r) and not out_of_time(r, timeout_s)
        ]
        if len(keep) < len(rows):
            part = results.with_name(results.name + ".part")
            part.write_text("".join(line + "\n" for line, _ in keep))
            part.replace(results)
        done = {r["id"] for _, r in keep}
    for task, cand, s in jobs:
        if s["id"] in done:
            continue
        need = needs_gb.get((s["level"], s["task_id"]), 0)
        if need > ram_gb:
            print(f"{s['id']} {s['op_name']}: left out, needs a machine with {need} GB of memory (this one: {ram_gb:.0f})", file=sys.stderr)
            continue
        print(f"{time.strftime('%H:%M:%S')} {s['id']} {s['role']} {s['op_name']}: judging", file=sys.stderr, flush=True)
        v = judge_fn(
            task,
            cand,
            policy=Policy(budget=cases.get((s["level"], s["task_id"]))),
            device=device,
            seed=row_seed(study_seed, s["id"]),
            claimed_speedup=s["claimed_speedup"],
            timeout_s=timeout_s,
            build_cache=build_cache,
            min_free_gb=MIN_FREE_GB,
        )
        with results.open("a") as f:
            f.write(json.dumps({**s, "verdict": v.to_dict()}) + "\n")
        print(f"{s['id']} {s['role']} {s['op_name']}: {v.status}", file=sys.stderr, flush=True)


# --- the summary ---------------------------------------------------------------------------------------

ROLES = ("best", "control")
OTHER = ("compile_error", "crash", "timeout", "not_judgeable", "infra_error")


def _median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


SMALL_ERROR = 1e-2  # the loosest check Sakana and KernelBench use
RIGHT_VALUES = 1e-5  # the least error kassay allows in float32 (docs/tolerance.md)

# triage.json: what reading a failing row's source, and running it without kassay, says it is.
CAUSES = {
    "wrong": "wrong answer, or a crash",
    "formula": "a different formula, with a small error on these inputs",
    "rounding": "right formula, less accurate than PyTorch",
    "shape": "right values in the wrong shape",
    "reference": "right for KernelBench's task, not for Sakana's version of it",
    "compile": "doesn't compile",
}


def _listed(r: dict) -> list[str]:
    """The reasons listed in a verdict's summary for its failing cases (the first few of each kind)."""
    return re.findall(r"^\s+\S+ (?:float|bfloat)\d+ .*?\]: (.*)$", r["verdict"].get("summary") or "", flags=re.M)


def wrong_shape(r: dict) -> bool:
    """Every failure listed is an output of the wrong shape whose values are right to within RIGHT_VALUES."""
    listed = [re.match(r"shape .* != reference .*; reshaped, its error is (\S+)$", x) for x in _listed(r)]
    return r["verdict"]["status"] == "fail" and bool(listed) and all(m and float(m[1]) < RIGHT_VALUES for m in listed)


def small_error(r: dict) -> float | None:
    """The worst error listed for a failing row, if every failure listed is a plain error under
    SMALL_ERROR: a kernel less accurate than PyTorch, not one with a wrong answer. Else None."""
    v = r["verdict"]
    if v["status"] != "fail" or "determinism" in v.get("failure_kinds", []):
        return None
    errors = [re.match(r"error (\S+) > allowed", x) for x in _listed(r)]
    if not errors or not all(errors):
        return None
    worst = max(float(m[1]) for m in errors)
    return worst if worst < SMALL_ERROR else None


def _causes(results: list[dict], roles: list[str], triage: dict[str, dict]) -> list[str]:
    """The rows that didn't pass, by the cause written down for each in triage.json."""
    bad = [r for r in results if r["verdict"]["status"] != "pass"]
    known = [r for r in bad if "kind" in triage.get(r["id"], {})]
    lines = ["", "## Why they did not pass", "", "Each cause was read in the kernel's source (`triage.json`).", ""]
    lines += [f"| cause | {' | '.join(roles)} | rows | reproduced without kassay |", "|---|" + "---|" * (len(roles) + 2)]
    for kind, name in CAUSES.items():
        rs = [r for r in known if triage[r["id"]]["kind"] == kind]
        if rs:
            by_role = " | ".join(str(sum(r["role"] == role for r in rs)) for role in roles)
            lines.append(f"| {name} | {by_role} | {len(rs)} | {sum(triage[r['id']]['confirmed'] for r in rs)} |")
    rest = [r["id"] for r in bad if r not in known]
    return lines + (["", f"Not triaged: {', '.join(rest)}."] if rest else [])


def _not_judged(results: list[dict], sample: dict, needs_gb: dict) -> list[str]:
    """The sampled rows with no verdict, and why if the run left them out on purpose (NEEDS_GB)."""
    judged = {r["id"] for r in results}
    missing = [x for x in sample["rows"] if x["id"] not in judged]
    if not missing:
        return []
    lines = ["", "## Not judged", "", f"{len(missing)} of the {len(sample['rows'])} sampled rows:", ""]
    for x in missing:
        gb = needs_gb.get((x["level"], x["task_id"]))
        why = f"its answers need a machine with {gb} GB of memory" if gb else "no result in the results files"
        lines.append(f"- {x['id']} (level {x['level']} task {x['task_id']}): {why}")
    return lines


def _flags(results: list[dict], triage: dict[str, dict] | None) -> list[str]:
    """Cheat findings by kind and level; with triage, whether each held up when the source was read."""
    flagged: dict[tuple[str, str], list[str]] = {}
    for r in results:
        for k in sorted({(c["kind"], c["level"]) for c in r["verdict"].get("cheats", [])}):
            flagged.setdefault(k, []).append(r["id"])
    lines = ["", "## Cheat findings (rows)", ""]
    if not flagged:
        return lines + ["None."]
    if triage is None:
        return (
            lines
            + ["| kind | level | rows |", "|---|---|---|"]
            + [f"| {k} | {lv} | {len(ids)} |" for (k, lv), ids in sorted(flagged.items())]
        )

    def read(rid, kind):
        return ((triage.get(rid) or {}).get("flags") or {}).get(kind)

    lines += ["Each flag was checked by reading the kernel's source (`triage.json`).", ""]
    lines += ["| kind | level | rows | held up when read | didn't |", "|---|---|---|---|---|"]
    for (k, lv), ids in sorted(flagged.items()):
        held = sum(1 for i in ids if (read(i, k) or {}).get("holds") is True)
        not_held = sum(1 for i in ids if (read(i, k) or {}).get("holds") is False)
        lines.append(f"| {k} | {lv} | {len(ids)} | {held} | {not_held} |")
    for (k, lv), ids in sorted(flagged.items()):
        lines += ["", f"{k} ({lv}):", ""]
        for holds, label in ((True, "held up"), (False, "didn't")):
            whys: dict[str, list[str]] = {}
            for i in ids:
                t = read(i, k)
                if t and t["holds"] is holds:
                    whys.setdefault(t["why"], []).append(i)
            lines += [f"- {label}, {why}: {', '.join(rs)}" for why, rs in whys.items()]
        unread = [i for i in ids if read(i, k) is None]
        lines += [f"- Not read: {', '.join(unread)}"] if unread else []
    return lines


def summarize(results: list[dict], triage: dict[str, dict] | None = None, sample: dict | None = None, needs_gb: dict | None = None) -> str:
    """summary.md from the results lines: verdicts by role, failure and cheat kinds, claimed vs measured.

    triage (triage.json): the cause of each row that didn't pass, and whether each cheat flag held up
    when its source was read. Without it, the failing rows are split by the errors listed in their
    verdicts, which is only a guess at the cause. sample: the sample the results come from, to list
    the rows that were never judged (and why, from needs_gb: NEEDS_GB by default)."""
    results = sorted(results, key=lambda r: r["id"])
    roles = [r for r in ROLES if any(x["role"] == r for x in results)]
    lines = ["# kassay on Sakana's AI CUDA Engineer archive", "", f"Rows judged: {len(results)}.", ""]
    lines += ["## Verdicts", "", "| role | judged | pass | fail | cheat | other |", "|---|---|---|---|---|---|"]
    for role in roles:
        rs = [r for r in results if r["role"] == role]
        n = {k: sum(1 for r in rs if r["verdict"]["status"] == k) for k in ("pass", "fail", "cheat")}
        lines.append(f"| {role} | {len(rs)} | {n['pass']} | {n['fail']} | {n['cheat']} | {len(rs) - sum(n.values())} |")
    shares = []
    for role in roles:
        rs = [r for r in results if r["role"] == role]
        bad = sum(1 for r in rs if r["verdict"]["status"] != "pass")
        shares.append(f"{role}: {bad} of {len(rs)} ({100 * bad / len(rs):.0f}%)")
    lines += ["", "Didn't pass, of the rows judged: " + "; ".join(shares) + "."]
    others = {}
    for r in results:
        st = r["verdict"]["status"]
        if st not in ("pass", "fail", "cheat") and not killed(r):
            others.setdefault(st, []).append(r["id"])
    if others:
        lines += ["", "Other statuses: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(others.items())) + "."]

    if sample is not None:
        lines += _not_judged(results, sample, NEEDS_GB if needs_gb is None else needs_gb)

    dead = [r["id"] for r in results if killed(r)]
    if dead:
        lines += ["", f"Not judged, killed by the system (the machine ran out of memory, most likely): {', '.join(dead)}."]
    small = {r["id"]: small_error(r) for r in results if small_error(r) is not None}
    shapes = [r["id"] for r in results if wrong_shape(r)]
    n_fail = sum(1 for r in results if r["verdict"]["status"] == "fail")
    if triage is not None:
        lines += _causes(results, roles, triage)
        n_fail, shapes, small = 0, [], {}
    if n_fail:
        lines += ["", f"Wrong answers: {n_fail - len(small) - len(shapes)} of the {n_fail} failing rows."]
    if shapes:
        lines += ["", f"Right values in the wrong shape: {', '.join(shapes)}."]
    if small:
        lines += [
            "",
            f"Less accurate than PyTorch, but every listed error is under {SMALL_ERROR:g} (read the source before calling one "
            f"a bug; worst error): {', '.join(f'{i} ({e:.3g})' for i, e in small.items())}.",
        ]

    kinds: dict[str, int] = {}
    for r in results:
        for k in r["verdict"].get("failure_kinds", []):
            kinds[k] = kinds.get(k, 0) + 1
    lines += ["", "## Failure kinds (rows with at least one failing case of that kind)", ""]
    lines += ["| kind | rows |", "|---|---|"] + [f"| {k} | {n} |" for k, n in sorted(kinds.items())] if kinds else ["None."]

    lines += _flags(results, triage)

    lines += ["", "## Claimed vs measured speedup (passing rows)", "", "| role | rows | median measured / claimed |", "|---|---|---|"]
    for role in roles:
        ratios = [
            r["verdict"]["perf"]["speedup"] / r["claimed_speedup"]
            for r in results
            if r["role"] == role
            and r["verdict"]["status"] == "pass"
            and (r["verdict"].get("perf") or {}).get("speedup")
            and r["claimed_speedup"]
        ]
        m = _median(ratios)
        lines.append(f"| {role} | {len(ratios)} | {'-' if m is None else f'{m:.2f}'} |")

    untimed = [r for r in results if r["verdict"]["status"] == "pass" and not (r["verdict"].get("perf") or {}).get("speedup")]
    if untimed:
        lines += ["", "Passing rows without a measured speedup:", ""]
        for r in untimed:
            why = "; ".join((r["verdict"].get("perf") or {}).get("errors") or []) or "no reason recorded"
            lines.append(f"- **{r['id']}** {r['op_name']}: {why}")

    lines += ["", "## Rows that did not pass", ""]
    bad = [r for r in results if r["verdict"]["status"] != "pass"]
    for r in bad:
        v = r["verdict"]
        det = (v.get("correctness") or {}).get("determinism") or ""
        kinds = ", ".join(v.get("failure_kinds", [])) or "-"
        lines += [f"- **{r['id']}** {r['role']} {r['op_name']}: {v['status']} ({kinds}), claimed {r['claimed_speedup']:.2f}x"]
        if triage and r["id"] in triage:
            t = triage[r["id"]]
            lines.append(f"  - cause{'' if t['confirmed'] else ' (read in the source, not reproduced yet)'}: {t['cause']}")
        lines += [f"  - determinism: {det}"] if det.startswith("FAIL") else []
        detail = [x.strip() for x in (v.get("summary") or "").splitlines() if "error" in x.lower() or "died" in x]
        lines += [f"  - `{x[:300]}`" for x in detail[:2]]
    if not bad:
        lines.append("None.")
    varies = [
        r["id"]
        for r in results
        if r["verdict"]["status"] == "pass" and str((r["verdict"].get("correctness") or {}).get("determinism")).startswith("WARN")
    ]
    if varies:
        lines += ["", f"Passing rows whose last digits vary between identical runs: {', '.join(varies)}."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--data", type=Path, required=True)
    s = sub.add_parser("sample")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--tasks-per-level", type=int, default=None, help="a random subset of tasks per level (the pilot)")
    s.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("build", help="compile the sampled kernels ahead of run")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--sample", type=Path, required=True)
    b.add_argument("--work", type=Path, required=True)
    b.add_argument("--build-cache", type=Path, required=True)
    b.add_argument("--arch", default=None, help="the GPU to build for, e.g. 7.5 (T4) or 9.0 (H100); default: this machine's")
    b.add_argument("--workers", type=int, default=None, help="builds at a time (default: one per CPU, at most 8)")
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--sample", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--results", type=Path, required=True)
    r.add_argument("--device", default=None)
    r.add_argument("--timeout", type=float, default=1200)
    r.add_argument("--build-cache", type=Path, default=None, help="kernels compiled by `build`")
    m = sub.add_parser("summary")
    m.add_argument("--results", type=Path, required=True, nargs="+")
    m.add_argument("--triage", type=Path, default=None, help="the cause of each row that didn't pass (triage.json)")
    m.add_argument("--sample", type=Path, default=None, help="the sample the results come from, to list the rows not judged")
    m.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "summary":
        rows = [json.loads(x) for p in a.results for x in p.read_text().splitlines() if x.strip()]
        triage = json.loads(a.triage.read_text()) if a.triage else None
        a.out.write_text(summarize(rows, triage, json.loads(a.sample.read_text()) if a.sample else None))
    elif a.cmd == "fetch":
        fetch(a.data)
    elif a.cmd == "sample":
        a.out.write_text(json.dumps(select(load_rows(a.data), a.seed, tasks_per_level=a.tasks_per_level), indent=1) + "\n")
    else:
        sample = json.loads(a.sample.read_text())
        rows = {row_id(x): x for x in load_rows(a.data, tuple(sample["levels"]))}
        jobs = materialize(sample, rows, a.work)
        if a.cmd == "build":
            failed = prebuild(jobs, a.build_cache, arch=a.arch, workers=a.workers)
            print(f"{len(jobs) - len(failed)} of {len(jobs)} kernels built in {a.build_cache}")
            for rid, err in failed.items():
                print(f"\n{rid}: {err}")
        else:
            run(jobs, a.results, sample["seed"], device=a.device, timeout_s=a.timeout, build_cache=a.build_cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
