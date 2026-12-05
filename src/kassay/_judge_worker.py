"""Worker process for judge(): reads its config on stdin, writes the verdict to the file the parent named.

Stdout is never read by the parent, so nothing the candidate prints can become the verdict.
"""

from __future__ import annotations

import json
import os
import sys

from .judge import run_config


def main() -> int:
    config = json.loads(sys.stdin.read())
    out = config.pop("out")
    verdict = run_config(config)
    tmp = f"{out}.tmp"
    with open(tmp, "w") as f:
        f.write(verdict.to_json())
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
