"""Worker process for judge(): reads its config on stdin, writes the verdict to the file the parent named.

Stdout is never read by the parent, so nothing the candidate prints can become the verdict. Before
anything is loaded, the audit-hook tripwire is installed (kassay.tripwire): it refuses and reports,
through a pipe only the parent reads, what only an attack on the judge does.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys

from .judge import CANDIDATE_LOADING, run_config


def _descendants(pid: int) -> list[int]:
    """Every process below pid, from `ps` (no psutil dependency). Empty if ps isn't available."""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "ppid="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found, todo = [], [pid]
    while todo:
        for c in children.get(todo.pop(), []):
            found.append(c)
            todo.append(c)
    return found


def _kill_descendants() -> None:
    """Kill what the candidate left running, including children in their own session, which the
    parent's process-group kill doesn't reach."""
    for pid in _descendants(os.getpid()):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def main() -> int:
    config = json.loads(sys.stdin.read())
    out = config.pop("out")
    tmp = f"{out}.tmp"
    channel = config.pop("tripwire_fd", None)
    if channel is not None:
        from .tripwire import install

        os.set_inheritable(channel, False)  # not passed on to the candidate's subprocesses
        install(
            channel,
            candidate=config["candidate"],
            problem=config["problem"],
            workdir=os.getcwd(),
            verdict_paths=(out, tmp),
            writer=main.__code__,
        )
        # Tells the parent whose fault it is if the worker dies: nothing of the candidate's has run yet.
        config["before_candidate"] = lambda: os.write(channel, f"{CANDIDATE_LOADING}\n".encode())
    verdict = run_config(config)
    _kill_descendants()
    with open(tmp, "w") as f:
        f.write(verdict.to_json())
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
