"""Build the package and use it the way someone who ran `pip install kassay` would (ROADMAP G5).

    python tests/package_check.py [--out DIR] [--with REQUIREMENT ...]

Needs `pip install -e '.[release]'`. Checks what goes into the sdist and the wheel and that the PyPI page
has no dead links, then installs the wheel into a new venv and judges a correct and a broken kernel from a
folder outside the repository. Not collected by pytest: it downloads torch. CI runs it, and so does
.github/workflows/publish.yml before it uploads anything.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SDIST_TOP = {"src", "README.md", "CHANGELOG.md", "LICENSE", "pyproject.toml", "PKG-INFO", ".gitignore"}


def run(*cmd, want: int = 0, quiet: bool = False, **kw) -> str:
    """stdout; with quiet, stderr must hold no warning (a first run that prints one looks broken)."""
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if p.returncode != want:
        sys.exit(f"exit {p.returncode}, expected {want}: {' '.join(map(str, cmd))}\n{p.stdout}\n{p.stderr}")
    if quiet and "Warning" in p.stderr:
        sys.exit(f"warning on stderr: {' '.join(map(str, cmd))}\n{p.stderr}")
    return p.stdout


def check_contents(sdist: Path, wheel: Path) -> str:
    """What is in the two files; returns the version."""
    with tarfile.open(sdist) as t:
        names = [n.split("/", 1)[1] for n in t.getnames() if "/" in n]
    stray = sorted(n for n in names if n.split("/")[0] not in SDIST_TOP or "__pycache__" in n or ".DS_Store" in n)
    if stray:
        sys.exit(f"{len(stray)} files in the sdist don't belong there: {stray[:5]} ...")
    with zipfile.ZipFile(wheel) as z:
        in_wheel = {n for n in z.namelist() if n.startswith("kassay/")}
        meta = Parser().parsestr(z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))).decode())
    in_repo = {f"kassay/{p.relative_to(ROOT / 'src/kassay')}" for p in (ROOT / "src/kassay").rglob("*.py")}
    if in_wheel != in_repo:
        sys.exit(f"wheel and src/kassay differ: {sorted(in_wheel ^ in_repo)}")
    relative = re.findall(r"\]\((?!https?://|#)[^)]*\)", meta.get_payload())
    if relative:
        sys.exit(f"links that are dead on PyPI: {relative}")
    return meta["Version"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="keep the built files here (must be empty or missing)")
    ap.add_argument("--with", dest="extra", nargs="*", default=[], help="install these too, e.g. torch==2.1.0")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = args.out or tmp / "dist"
        if out.exists() and any(out.iterdir()):
            sys.exit(f"{out} is not empty")
        run(sys.executable, "-m", "build", "--outdir", out, ROOT)
        (sdist,), (wheel,) = out.glob("*.tar.gz"), out.glob("*.whl")
        version = check_contents(sdist, wheel)
        run(sys.executable, "-m", "twine", "check", "--strict", sdist, wheel)
        print(f"built {sdist.name} and {wheel.name}")

        venv = tmp / "venv"
        run(sys.executable, "-m", "venv", venv)
        bin_ = venv / "bin"
        run(bin_ / "python", "-m", "pip", "install", "-q", wheel, *args.extra)
        work = tmp / "work"
        work.mkdir()
        shutil.copy(ROOT / "problems/rmsnorm.py", work / "problem.py")
        for k in ("good", "eps_bug"):
            shutil.copy(ROOT / f"examples/judge/rmsnorm_{k}.py", work)
        shutil.copy(ROOT / "examples/softmax.py", work)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
        kw = {"cwd": work, "env": env}
        where = run(bin_ / "python", "-c", "import kassay, torch; print(kassay.__version__, torch.__version__, kassay.__file__)", **kw)
        got, torch_version, file = where.split(maxsplit=2)
        if got != version or not Path(file.strip()).resolve().is_relative_to(venv.resolve()):
            sys.exit(f"not the installed package: {where}")
        judge = (bin_ / "kassay", "judge", "problem.py")
        opts = ("--device", "cpu", "--seed", "1")
        assert "PASS" in run(*judge, "rmsnorm_good.py", *opts, quiet=True, **kw)
        assert "FAIL" in run(*judge, "rmsnorm_eps_bug.py", *opts, "--no-bench", want=1, quiet=True, **kw)
        assert "kernels passed" in run(bin_ / "kassay", "run", "softmax.py", "--device", "cpu", want=1, **kw)
        print(f"kassay {version} works from a clean install (Python {sys.version.split()[0]}, torch {torch_version})")


if __name__ == "__main__":
    main()
