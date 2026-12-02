"""LLM kernel generation with a verification loop.

generate -> check (in a subprocess) -> feed the failure report back -> repeat.
Only candidates that pass every correctness check are eligible; the fastest one wins.

Split mode (`check_candidates`) skips the API: kernels written anywhere else (a chat, another
provider, by hand) are checked the same way and reported in the same result.json format.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

SYSTEM = """You write high-performance GPU kernels for PyTorch users.
You will be given a reference implementation and must write a faster implementation with identical semantics.

Requirements:
- Reply with exactly one ```python code block containing a complete, importable module.
- The module must define `kernel(...)` with the same positional arguments and keyword arguments as `reference`,
  returning outputs with the same shapes and dtypes.
- Inputs may be non-contiguous, may have sizes that are not multiples of your block size (including 1),
  may contain NaN/inf, and may be very large or very small in magnitude. Handle all of these.
- Accumulate in float32 when inputs are float16/bfloat16, unless the reference does otherwise.
- Never modify input tensors in place.
- Outside the code block, keep explanation to a few sentences."""

BACKEND_NOTES = {
    "triton": "Write the kernel in Triton (`import triton`, `import triton.language as tl`), launched from `kernel`. Target NVIDIA GPUs.",
    "torch": "Write the kernel using PyTorch operations only (no Triton, no custom extensions). Aim for fewer memory passes than the reference.",
}

# Models that accept server-side refusal fallbacks.
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str | None:
    blocks = _CODE_RE.findall(text)
    return max(blocks, key=len) if blocks else None


def first_message(source: str, backend: str) -> str:
    return f"{BACKEND_NOTES[backend]}\n\nProblem file (reference implementation and input spec):\n```python\n{source}\n```"


def prompt(problem: str, backend: str = "triton") -> str:
    """The system prompt and first message as one text, for pasting into a chat."""
    return f"{SYSTEM}\n\n{first_message(Path(problem).read_text(), backend)}\n"


def run_candidate(problem: str, candidate: str, device: str | None, timeout: int = 600) -> dict:
    cmd = [sys.executable, "-m", "kassay._worker", problem, candidate]
    if device:
        cmd += ["--device", device]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"passed": False, "summary": f"timed out after {timeout}s (hang or infinite loop?)"}
    lines = [l for l in proc.stdout.strip().splitlines() if l.startswith("{")]
    if not lines:
        return {"passed": False, "summary": f"worker produced no report. stderr:\n{proc.stderr[-2000:]}"}
    report = json.loads(lines[-1])
    if "load_error" in report:
        report["summary"] = f"failed to import candidate:\n{report['load_error']}"
    return report


def _ask(client, model: str, messages: list) -> tuple[str, list]:
    params = dict(
        model=model,
        max_tokens=64000,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        system=SYSTEM,
        messages=messages,
    )
    if model in _FALLBACK_MODELS:
        params.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        stream_ctx = client.beta.messages.stream(**params)
    else:
        stream_ctx = client.messages.stream(**params)
    with stream_ctx as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError(f"model declined the request: {getattr(msg.stop_details, 'explanation', '')}")
    text = "".join(b.text for b in msg.content if b.type == "text")
    return text, msg.content


def _entry(i: int, file: str | None, report: dict, **extra) -> dict:
    speedups = [b["speedup"] for b in report.get("bench") or []]
    entry = {
        "round": i,
        **extra,
        "file": file,
        "passed": report.get("passed", False),
        "min_speedup": min(speedups) if speedups else None,
        "summary": report.get("summary", ""),
    }
    label = f"[{extra['source']}]" if "source" in extra else f"[round {i}]"
    print(f"{label} {'PASS' if entry['passed'] else 'FAIL'}  min speedup: {entry['min_speedup']}", file=sys.stderr)
    return entry


def _better(entry: dict, best: dict | None) -> bool:
    return entry["passed"] and (best is None or (entry["min_speedup"] or 0) > (best["min_speedup"] or 0))


CANDIDATE_SUFFIXES = (".py", ".md", ".txt")


def check_candidates(
    problem: str,
    candidates_dir: str,
    out_dir: str = "kassay_out",
    device: str | None = None,
    backend: str = "triton",
    model: str | None = None,
) -> dict:
    """Check every candidate in a directory, in name order. Needs no API key.

    A `.py` file is the kernel module itself. A `.md` or `.txt` file is a pasted model reply: its
    longest ```python block is the module, saved to out_dir as `<name>_<suffix>.py` and checked there.
    """
    files = sorted(
        f for f in Path(candidates_dir).iterdir() if f.is_file() and f.suffix in CANDIDATE_SUFFIXES and not f.name.startswith(("_", "."))
    )
    if not files:
        raise SystemExit(f"no candidates (*.py, *.md, *.txt) in {candidates_dir}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    history, best = [], None
    for i, f in enumerate(files, 1):
        if f.suffix == ".py":
            path = f
        else:
            code = extract_code(f.read_text())
            if code is None:
                history.append(_entry(i, None, {"summary": "no ```python code block found in the reply"}, source=f.name))
                continue
            path = out / f"{f.stem}_{f.suffix[1:]}.py"
            path.write_text(code)
        entry = _entry(i, str(path), run_candidate(problem, str(path), device), source=f.name)
        history.append(entry)
        if _better(entry, best):
            best = entry

    result = {"problem": problem, "backend": backend, "model": model, "candidates": candidates_dir, "rounds": history, "best": best}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return result


def generate(
    problem: str,
    backend: str = "triton",
    rounds: int = 5,
    model: str = "claude-opus-5-5",
    out_dir: str = "kassay_out",
    device: str | None = None,
) -> dict:
    try:
        import anthropic
    except ImportError as e:  # pragma: no cover
        raise SystemExit("kernel generation needs the Anthropic SDK: pip install 'kassay[gen]'") from e

    client = anthropic.Anthropic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(problem).read_text()

    messages: list = [{"role": "user", "content": first_message(source, backend)}]
    history, best = [], None

    for i in range(1, rounds + 1):
        text, content = _ask(client, model, messages)
        messages.append({"role": "assistant", "content": content})
        code = extract_code(text)
        path = out / f"round_{i}.py"

        if code is None:
            report = {"passed": False, "summary": "no ```python code block found in the reply"}
        else:
            path.write_text(code)
            report = run_candidate(problem, str(path), device)

        entry = _entry(i, str(path) if code else None, report)
        history.append(entry)
        if _better(entry, best):
            best = entry

        if entry["passed"]:
            feedback = (
                f"Your kernel passed every correctness check. Benchmark:\n{entry['summary']}\n\n"
                "Make it faster without breaking correctness. If you believe it is already near the hardware limit, say so "
                "and return the same code."
            )
        else:
            feedback = f"Your kernel FAILED verification:\n{entry['summary']}\n\nFix the bugs and return the complete module."
        messages.append({"role": "user", "content": feedback})

    result = {"problem": problem, "backend": backend, "model": model, "rounds": history, "best": best}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    return result
