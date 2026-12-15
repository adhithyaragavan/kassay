"""The guides in docs/ run as written (ROADMAP G5).

Every ```python block of a guide runs, in order, in one namespace, from the repository root. A line
`expr  # -> value` is checked: expr must equal value. Every line of a ```bash block that starts with
`kassay ` runs through the CLI and must exit 0 or 1 (pass or fail), unless the line ends in
`# exit N`. A block right after `<!-- not run -->` is skipped (GPU-only, or needs a download).
"""

from __future__ import annotations

import ast
import os
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
GUIDES = ["quickstart.md", "writing-a-reference.md", "verdict.md"]
BLOCK = re.compile(r"(<!-- not run -->\s*)?```(python|bash)\n(.*?)```", re.S)
CHECK = re.compile(r"^(?P<expr>\S.*?)\s+# -> (?P<want>.+)$")


def _blocks(text: str):
    for m in BLOCK.finditer(text):
        if not m.group(1):
            yield m.group(2), m.group(3)


def _with_checks(src: str) -> str:
    out = []
    for line in src.splitlines():
        m = CHECK.match(line)
        if m:
            ast.literal_eval(m.group("want"))  # the shown value must be a literal
            line = f"assert ({m.group('expr')}) == {m.group('want')}, ({m.group('expr')!r}, {m.group('expr')})"
        out.append(line)
    return "\n".join(out)


def test_every_guide_is_linked_from_the_readme():
    readme = (ROOT / "README.md").read_text()
    for g in GUIDES:
        assert (ROOT / "docs" / g).exists(), g
        assert f"docs/{g}" in readme, f"README doesn't link docs/{g}"


def test_check_lines_become_asserts():
    assert _with_checks('v.status  # -> "pass"') == "assert (v.status) == \"pass\", ('v.status', v.status)"
    assert _with_checks("x = 1  # a comment") == "x = 1  # a comment"


@pytest.mark.parametrize("guide", GUIDES)
def test_guide_runs_as_written(guide, monkeypatch):
    import kassay
    from kassay.cli import main

    text = (ROOT / "docs" / guide).read_text()
    monkeypatch.chdir(ROOT)
    device = os.environ.get("KASSAY_TEST_DEVICE", "cpu")
    real = kassay.judge

    def judge(*a, **k):  # the guides leave the device to judge(); the test pins it
        k.setdefault("device", device)
        return real(*a, **k)

    monkeypatch.setattr(kassay, "judge", judge)
    ns: dict = {"__name__": f"guide_{guide}"}
    ran = 0
    for lang, src in _blocks(text):
        if lang == "python":
            exec(compile(_with_checks(src), f"docs/{guide}", "exec"), ns)
            ran += 1
            continue
        for line in src.splitlines():
            want = {0, 1}
            m = re.search(r"\s*# exit (\d+)$", line)
            if m:
                want, line = {int(m.group(1))}, line[: m.start()]
            line = line.split("  #")[0].strip()
            if not line.startswith("kassay "):
                continue
            args = shlex.split(line)[1:]
            if args[0] == "judge" and "--device" not in args:
                args += ["--device", device]
            try:
                code = main(args)
            except SystemExit as e:
                code = e.code
            assert code in want, (line, code)
            ran += 1
    assert ran, f"docs/{guide} has nothing to run"
