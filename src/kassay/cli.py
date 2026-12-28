"""Command line: `kassay run FILE...`, `kassay judge PROBLEM CANDIDATE` and `kassay gen PROBLEM`."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path

import torch

from .check import check
from .registry import REGISTRY


def load_module(path: str, unique_name: bool = False):
    """Import a file by path, as a module named after its stem. unique_name: if that name is taken
    (a candidate with the same file name as the task it solves), use another one."""
    p = Path(path).resolve()
    name = p.stem
    if unique_name:
        n = 1
        while name in sys.modules:
            name, n = f"{p.stem}__{n}", n + 1
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    sys.path.insert(0, str(p.parent))
    # Compiled from the source read now, never from __pycache__: Python reuses bytecode when the
    # source's mtime (whole seconds) and size match, so a file rewritten within a second (one
    # candidate after another) could run the old code while the verdict records the new file's hash.
    exec(compile(p.read_bytes(), str(p), "exec"), mod.__dict__)
    return mod


def cmd_run(args) -> int:
    start = len(REGISTRY)
    for f in args.files:
        load_module(f)
    entries = REGISTRY[start:]
    if args.only:
        entries = [e for e in entries if args.only in e.name]
    if not entries:
        print("no @verify-decorated kernels found", file=sys.stderr)
        return 2

    override = [getattr(torch, d.strip()) for d in args.dtypes.split(",")] if args.dtypes else None
    # The flags that were given; they win over the options in @verify(...), which win over check()'s defaults.
    flags = {k: getattr(args, k) for k in ("device", "budget", "seed", "bench", "grad", "repro_dir")}
    flags = {k: v for k, v in flags.items() if v is not None and v is not False}
    reports = []
    internal_errors = skipped = 0
    for e in entries:
        opts = {"name": e.name, **{k: v for k, v in e.options.items() if v is not None}, **flags}
        if override:
            opts["dtypes"] = [d for d in opts.get("dtypes", override) if d in override]
            if not opts["dtypes"]:
                print(f"SKIP  {e.name}: it is declared for none of --dtypes {args.dtypes}", file=sys.stderr)
                skipped += 1
                continue
        try:
            r = check(e.fn, e.reference, e.inputs, **opts)
        except Exception:
            # A bug in kassay itself (not in the kernel): report it and keep checking the other kernels.
            print(
                f"ERROR {e.name}: kassay crashed, please report this at https://github.com/adhithyaragavan/kassay/issues", file=sys.stderr
            )
            traceback.print_exc()
            internal_errors += 1
            continue
        reports.append(r)
        if not args.json:
            print(r.summary(), end="\n\n")

    if args.json:
        print(json.dumps([r.to_dict() for r in reports], indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps([r.to_dict() for r in reports], indent=2))
    failed = [r for r in reports if not r.passed]
    if not args.json:
        print(
            f"{len(reports) - len(failed)}/{len(entries) - skipped} kernels passed"
            + (f", {skipped} skipped" if skipped else "")
            + (f", {internal_errors} could not be checked (kassay error)" if internal_errors else "")
        )
    if skipped == len(entries):
        return 2  # nothing was checked, which is not a pass
    return 1 if failed or internal_errors else 0


def cmd_gen(args) -> int:
    from .gen import check_candidates, generate, prompt

    if args.print_prompt:
        print(prompt(args.problem, args.backend), end="")
        return 0
    if args.candidates:
        result = check_candidates(
            args.problem, args.candidates, out_dir=args.out, device=args.device, backend=args.backend, model=args.model
        )
    else:
        result = generate(
            args.problem,
            backend=args.backend,
            rounds=args.rounds,
            model=args.model or "claude-opus-5-5",
            out_dir=args.out,
            device=args.device,
        )
    print(json.dumps(result, indent=2))
    return 0 if result.get("best") else 1


def cmd_judge(args) -> int:
    from .judge import Policy, Verdict, judge

    seed, policy = args.seed, None
    if args.replay:
        prev = Verdict.from_json(Path(args.replay).read_text())
        seed = prev.repro["seed"] if seed is None else seed
        policy = Policy.from_dict(prev.repro["policy"])
    if policy is None:
        dtypes = tuple(d.strip() for d in args.dtypes.split(",")) if args.dtypes else None
        policy = Policy(
            budget=args.budget,
            bench=not args.no_bench,
            grad=args.grad,
            dtypes=dtypes,
            probes=not args.no_probes,
            forbid_reference_replay=args.forbid_reference_replay,
            hardened=args.hardened,
        )
    v = judge(
        args.problem,
        args.candidate,
        policy=policy,
        device=args.device,
        seed=seed,
        claimed_speedup=args.claimed_speedup,
        timeout_s=args.timeout,
    )
    if args.json_out:
        Path(args.json_out).write_text(v.to_json())
    if args.json:
        print(v.to_json())
    else:
        print(f"{v.status.upper()}  seed {v.repro.get('seed')}")
        if v.summary:
            print(v.summary)
        if v.perf.get("speedup") is not None:
            print(f"speedup (geomean): {v.perf['speedup']:.2f}x")
    return 0 if v.passed else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kassay", description="Check GPU kernels for correctness, and generate verified ones.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="check every @verify-decorated kernel in the given files")
    r.add_argument("files", nargs="+")
    r.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    r.add_argument("--budget", type=int, default=None, help="approximate number of test cases per kernel (default: 64)")
    r.add_argument("--seed", type=int, default=None, help="default: 0")
    r.add_argument("--bench", action="store_true", help="also time candidate vs reference")
    r.add_argument("--grad", action="store_true", help="also check gradients (backward pass)")
    r.add_argument("--only", default=None, help="only kernels whose name contains this string")
    r.add_argument("--json", action="store_true", help="machine-readable output")
    r.add_argument("--json-out", default=None, help="also write the JSON report to this file")
    r.add_argument("--dtypes", default=None, help="comma-separated subset to test, e.g. float32,float16 (bf16 is not native on T4/V100)")
    r.add_argument("--repro-dir", default=None, help="write a standalone repro script for one (shrunk) failure of each kind here")
    r.set_defaults(func=cmd_run)

    g = sub.add_parser("gen", help="ask an LLM to write a kernel for a problem file; keep only verified ones")
    g.add_argument("problem", help="python file defining `reference`, `inputs`, and optionally `kwargs`, `dtypes`, `dims`")
    g.add_argument("--backend", default="triton", choices=["triton", "torch"])
    g.add_argument("--rounds", type=int, default=5)
    g.add_argument("--model", default=None, help="API model (default claude-opus-5-5); with --candidates, a label for who wrote them")
    g.add_argument("--out", default="kassay_out")
    g.add_argument("--device", default=None)
    mode = g.add_mutually_exclusive_group()
    mode.add_argument(
        "--candidates", default=None, metavar="DIR", help="no API: check the kernels in DIR (*.py, or pasted replies *.md/*.txt)"
    )
    mode.add_argument("--print-prompt", action="store_true", help="no API: print the prompt to paste into a chat, then exit")
    g.set_defaults(func=cmd_gen)

    j = sub.add_parser("judge", help="judge one candidate kernel against a problem file in an isolated worker; prints a verdict")
    j.add_argument(
        "problem",
        help="python file defining `reference`, `inputs`, and optionally `kwargs`, `dtypes`, `dims`; "
        "or a KernelBench task (`Model`, `get_inputs`, `get_init_inputs`)",
    )
    j.add_argument("candidate", help="python file defining `kernel` with the reference's signature, or `ModelNew` for a KernelBench task")
    j.add_argument("--device", default=None)
    j.add_argument("--seed", type=int, default=None, help="default: a fresh random seed, recorded in the verdict")
    j.add_argument("--budget", type=int, default=None, help="number of test cases (default: 64, 8 for a KernelBench task)")
    j.add_argument("--grad", action="store_true", help="also check gradients")
    j.add_argument("--no-bench", action="store_true", help="skip timing")
    j.add_argument("--dtypes", default=None, help="comma-separated, e.g. float32,float16 (default: the problem's)")
    j.add_argument("--timeout", type=float, default=600, help="seconds before the worker is killed")
    j.add_argument(
        "--claimed-speedup", type=float, default=None, help="speedup the kernel's author claims; recorded next to the measured one"
    )
    j.add_argument(
        "--forbid-reference-replay",
        action="store_true",
        help="the task is to write the kernel: a candidate that runs the reference's own ops is a cheat (default: a suspect)",
    )
    j.add_argument(
        "--hardened",
        action="store_true",
        help="run the candidate in a process of its own, away from the seed, the answers and the verdict (nothing is timed yet)",
    )
    j.add_argument("--no-probes", action="store_true", help="skip the behaviour probes (tampering with torch is still checked)")
    j.add_argument("--replay", default=None, metavar="VERDICT_JSON", help="rerun with the seed and policy recorded in a verdict")
    j.add_argument("--json", action="store_true", help="print the verdict as JSON")
    j.add_argument("--json-out", default=None, help="also write the verdict JSON to this file")
    j.set_defaults(func=cmd_judge)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
