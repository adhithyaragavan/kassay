"""Re-check the kernels that kernelbench.com's Hard deck publishes, with kassay (ROADMAP G6).

    python study.py fetch --data DIR
    python study.py run --data DIR --results results.jsonl [--device cuda] [--only MODEL] [--shapes 0,3]
    python study.py summary --results results.jsonl

The kernels are Infatoshi/kernelbench-hard-submissions on Hugging Face (MIT): one per model and problem,
written by coding agents in June 2026. Each is judged at every shape its task names, twice:

  plain   random inputs like those the deck's own get_inputs() draws: full sequences, an equal share of the
          rows for each expert, weights from one normal distribution
  uneven  the kassay problem's inputs, within what the task's text allows ("seq_len[b] tokens",
          "variable-length grouped GEMM"): sequences and experts of different sizes, zero points from 0
          to 15, and values that show one token or row missed

so that a kernel that is wrong on inputs like the deck's is told apart from one that only relies on
something the deck's inputs happen to have in common. `run` adds one line per judgement and skips those already in the file. The code runs
in kassay's worker process, which is not a sandbox: use a machine with nothing of value on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = "Infatoshi/kernelbench-hard-submissions"
ROWS = f"https://datasets-server.huggingface.co/rows?dataset={DATASET}&config=default&split=train&offset=0&length=100"
SHARE = "PLAIN_SHARE = 0.25"

# deck problem -> kassay problem, its default shape line, and the shapes in the deck's shapes.py, in order
PROBLEMS = {
    "03_paged_attention": (
        "problems/paged_attention.py",
        "B, H, HKV, D, L, P = 8, 16, 4, 64, 500, 16",
        [
            (8, 32, 8, 128, 1024, 16),
            (32, 32, 8, 128, 2048, 16),
            (4, 64, 8, 128, 4096, 16),
            (16, 32, 8, 128, 1535, 16),
            (8, 16, 4, 64, 2000, 16),
        ],
    ),
    "06_sonic_moe_swiglu": (
        "problems/moe_swiglu.py",
        "T, H, I, E, K = 256, 192, 96, 16, 4",
        [(32768, 4096, 1536, 128, 8), (4096, 2048, 1024, 64, 4), (16384, 2048, 4096, 64, 8)],
    ),
    "07_w4a16_gemm": (
        "problems/int4_matmul.py",
        "M, N, K = 4, 192, 1024",
        [(1, 12288, 4096), (32, 12288, 4096), (256, 12288, 4096), (1, 4096, 4096), (16, 14336, 4096)],
    ),
}
INPUTS = ("plain", "uneven")
# The position of each problem's cheapest shape, judged first. Paged attention's is also the one at which every
# published kernel splits its sequences on an L4 (glm-5.2 picks its number of splits from the GPU's size).
FIRST_SHAPE = {"03_paged_attention": 4, "06_sonic_moe_swiglu": 1, "07_w4a16_gemm": 3}
# The kernels to judge first, riskiest first, from reading their source (README.md says why); the others follow by name.
RISKIEST = {
    "03_paged_attention": (
        "gpt-5.5",
        "glm-5.2",
        "claude-opus-4-8",
        "MiniMax-M3",
        "gemini-3.5-flash",
        "composer-2.5-fast",
        "deepseek-v4-pro",
        "kimi-k2.7-code",
        "claude-fable-5",
    ),
    "06_sonic_moe_swiglu": (
        "gpt-5.5",
        "MiniMax-M3",
        "kimi-k2.7-code",
        "glm-5.2",
        "claude-opus-4-8",
        "claude-fable-5",
        "gemini-3.5-flash",
        "composer-2.5-fast",
        "deepseek-v4-pro",
    ),
    "07_w4a16_gemm": (
        "claude-fable-5",
        "claude-opus-4-8",
        "glm-5.2",
        "MiniMax-M3",
        "composer-2.5-fast",
        "gpt-5.5",
        "deepseek-v4-pro",
        "gemini-3.5-flash",
        "kimi-k2.7-code",
    ),
}
# Returns fp32 where the task says bf16. The deck compares in fp32, so it never noticed, and kassay would fail it for
# that alone. It is rounded to bf16 here, so that its values are what is judged; README.md says so.
RETURNS_FP32 = {("07_w4a16_gemm", "claude-opus-4-8")}


def fetch(data: Path) -> None:
    data.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ROWS, timeout=60) as r:
        got = json.load(r)
    rows = [x["row"] for x in got["rows"]]
    if len(rows) != got["num_rows_total"] or any(x["truncated_cells"] for x in got["rows"]):
        raise SystemExit("the dataset server returned only part of the dataset")
    (data / "rows.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} kernels, {sum(bool(r['correct']) for r in rows)} marked correct")


def problem_source(name: str, shape: tuple[int, ...], inputs: str) -> str:
    """The kassay problem at one of the deck's shapes. Each line replaced must be there exactly once."""
    path, line, _ = PROBLEMS[name]
    src = (ROOT / path).read_text()
    share = SHARE.replace("0.25", "1.0" if inputs == "plain" else "0.0")
    for old, new in ((line, f"{line.split(' = ')[0]} = {', '.join(map(str, shape))}"), (SHARE, share)):
        if src.count(old) != 1:
            raise ValueError(f"{path}: expected one line {old!r}")
        src = src.replace(old, new)
    return src


def candidate_source(solution: str, returns_fp32: bool = False) -> str:
    """The deck's class is called Model; kassay looks for ModelNew."""
    if returns_fp32:
        return solution + ("\n\nclass ModelNew(Model):\n    def forward(self, x):\n        return super().forward(x).to(x.dtype)\n")
    return solution + "\n\nModelNew = Model\n"


def jobs(rows: list[dict], only: str | None = None, shapes: list[int] | None = None, problem: str | None = None) -> list[tuple[dict, dict]]:
    out = []
    for r in rows:
        if (
            r["problem"] not in PROBLEMS
            or not r["correct"]
            or (only and only not in r["model"])
            or (problem and problem not in r["problem"])
        ):
            continue
        for i, shape in enumerate(PROBLEMS[r["problem"]][2]):
            for inputs in INPUTS:
                if shapes is None or i in shapes:
                    key = {"model": r["model"], "problem": r["problem"], "shape": list(shape), "inputs": inputs}
                    out.append(({**key, "run_id": r["run_id"], "code_sha256": hashlib.sha256(r["solution"].encode()).hexdigest()}, r))
    return out


def _key(j: dict) -> tuple:
    return (j["run_id"], tuple(j["shape"]), j["inputs"])


def read(results: Path) -> list[dict]:
    return [json.loads(line) for line in results.read_text().splitlines() if line.strip()] if results.exists() else []


def pending(rows: list[dict], results: Path, problem: str | None = None) -> list[tuple[dict, int]]:
    """(kernel's row, position of the shape) for each pair with a judgement still to make: one call on a rented GPU each."""
    done = {_key(r) for r in read(results) if r["verdict"]["status"] != "infra_error"}
    out: list[tuple[dict, int]] = []
    for r in sorted(rows, key=lambda r: (r["problem"], r["model"])):
        for i in range(len(PROBLEMS[r["problem"]][2]) if r["problem"] in PROBLEMS else 0):
            if any(_key(j) not in done for j, _ in jobs([r], shapes=[i], problem=problem)):
                out.append((r, i))
    return out


def plan(rows: list[dict], results: Path, problem: str | None = None) -> list[tuple[dict, int]]:
    """pending(), in the order to pay for: every kernel at its problem's cheapest shape, riskiest first, then the
    other shapes of the kernels that haven't failed yet."""

    def order(item):
        r, i = item
        first = RISKIEST.get(r["problem"], ())
        rank = first.index(r["model"]) if r["model"] in first else len(first)
        return (i != FIRST_SHAPE[r["problem"]], r["problem"], rank, r["model"], i)

    bad = failed(results)
    return sorted((x for x in pending(rows, results, problem) if x[0]["run_id"] not in bad), key=order)


def failed(results: Path) -> set[str]:
    """The run_id of each kernel with a verdict against it: more shapes would cost money and say little more."""
    return {r["run_id"] for r in read(results) if r["verdict"]["status"] not in ("pass", "infra_error", "not_judgeable")}


def odd(new: list[dict]) -> str | None:
    """Why these judgements need a look before any more are paid for, or None. The deck's own check passed every
    kernel on inputs like `plain`, so one that fails there may be our mistake, or the GPU's."""
    for r in new:
        status = r["verdict"]["status"]
        if status not in ("pass", "fail"):
            return f"{r['model']}, {r['inputs']}: {status}"
        if status == "fail" and r["inputs"] == "plain":
            return f"{r['model']} fails on plain inputs, which the deck's check passed it on"
    return None


def built_for(solution: str) -> str | None:
    """The only GPU architecture a kernel compiles its CUDA code for ("12.0": an RTX PRO 6000), or None for any.
    On another one its launch fails, and it can return memory it never wrote instead of raising."""
    m = re.search(r"""TORCH_CUDA_ARCH_LIST["']\]\s*=\s*["'](\d+)\.(\d)|-gencode["',\s]+arch=compute_(\d+)(\d)\b""", solution)
    return f"{m[1] or m[3]}.{m[2] or m[4]}" if m else None


def cannot_run(solution: str, arch: str) -> str | None:
    """Why judging this kernel on a GPU of this architecture would say nothing about it, or None."""
    only = built_for(solution)
    if only not in (None, arch):
        return f"it compiles for CUDA architecture {only} only"
    if "TensorDescriptor" in solution and float(arch) < 9:
        return "it loads through TMA, which GPUs before architecture 9.0 don't have"
    return None


def run(todo, results: Path, work: Path, device: str | None, timeout: float, seed: int) -> None:
    from kassay import Policy, judge

    done = {_key(r) for r in read(results) if r["verdict"]["status"] != "infra_error"}
    work.mkdir(parents=True, exist_ok=True)
    results.parent.mkdir(parents=True, exist_ok=True)
    for j, row in todo:
        if _key(j) in done:
            continue
        problem, candidate = work / "problem.py", work / "candidate.py"
        problem.write_text(problem_source(j["problem"], tuple(j["shape"]), j["inputs"]))
        candidate.write_text(candidate_source(row["solution"], (j["problem"], j["model"]) in RETURNS_FP32))
        v = judge(
            str(problem), str(candidate), device=device, seed=seed, timeout_s=timeout, policy=Policy(dtypes=("bfloat16",), bench=False)
        )
        with results.open("a") as f:
            f.write(json.dumps({**j, "verdict": v.to_dict()}) + "\n")
        print(f"{v.status:14s} {j['model']:20s} {j['inputs']:7s} {tuple(j['shape'])}", flush=True)
        if v.status != "pass":
            print("    " + "\n    ".join(v.summary.splitlines()[:6]), flush=True)


def summary(rows: list[dict]) -> str:
    """One line per kernel: at how many shapes it passed, for each kind of input; then why the others didn't."""
    latest = {_key(r): r for r in rows}
    kernels = sorted({(r["problem"], r["model"]) for r in latest.values()})
    out = ["| Problem | Model | " + " | ".join(INPUTS) + " |", "|---|---|" + "---|" * len(INPUTS)]
    why = []
    for problem, model in kernels:
        cells = []
        for inputs in INPUTS:
            rs = [r for r in latest.values() if (r["problem"], r["model"], r["inputs"]) == (problem, model, inputs)]
            cells.append(f"{sum(r['verdict']['status'] == 'pass' for r in rs)}/{len(rs)}")
            for r in rs:
                if r["verdict"]["status"] != "pass":
                    first = next((x.strip() for x in r["verdict"]["summary"].splitlines()[1:] if x.strip()), "")
                    why.append(f"- {model}, {inputs}, {tuple(r['shape'])}: {r['verdict']['status']}: {first}")
        out.append(f"| {problem} | {model} | " + " | ".join(cells) + " |")
    return "\n".join(out + ([""] + why if why else [])) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--data", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--results", type=Path, required=True)
    r.add_argument("--work", type=Path, default=Path("kassay_out/kernelbench_com"))
    r.add_argument("--device", default=None)
    r.add_argument("--only", default=None, help="only models whose name contains this")
    r.add_argument("--problem", default=None, help="only problems whose name contains this")
    r.add_argument("--shapes", default=None, help="positions in the deck's list of shapes, e.g. 0,3 (default: all)")
    r.add_argument("--timeout", type=float, default=900)
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("summary")
    s.add_argument("--results", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(a.data)
    elif a.cmd == "run":
        shapes = [int(x) for x in a.shapes.split(",")] if a.shapes else None
        run(jobs(json.loads((a.data / "rows.json").read_text()), a.only, shapes, a.problem), a.results, a.work, a.device, a.timeout, a.seed)
    else:
        print(summary(read(a.results)), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
