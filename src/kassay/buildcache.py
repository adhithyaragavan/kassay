"""Extension candidates (.cu, .cpp) built ahead of judging (ROADMAP G4).

nvcc takes about a minute per kernel, far longer than judging it, and needs no GPU. `build()`
compiles a candidate into a cache directory, in parallel with others and on another machine if you
like, and `judge(..., build_cache=DIR)` loads the library instead of compiling.

A prebuilt library must never change a verdict:

- It is used only if it was built from exactly this source, by the same Python, torch and CUDA
  versions, for the same platform and GPU architecture (`tag`), and its sha256 is the recorded one.
  If it is missing, damaged or doesn't load here, the judge compiles the source as it does without
  a cache.
- Building only compiles and links. The library is never loaded, so no candidate code runs outside
  the judge's worker.
- Failed builds aren't cached: the judge compiles again and decides whether the candidate or the
  machine is at fault.
- The source is compiled from a copy in an empty directory, so a kernel that includes a file next to
  it can't be prebuilt (the cache would not notice that file changing).
- judge() gives the worker a copy of this candidate's entry, never the cache's path.

The compiler isn't part of the tag; the manifest records its version. Keep one cache per compiler.

Layout: CACHE/<sha256 of the source>/<tag>/{kassay_candidate_*.so, manifest.json}.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MANIFEST = "manifest.json"


class BuildError(Exception):
    """The candidate didn't compile. The message ends with the compiler's output."""


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extension_name(source) -> str:
    return f"kassay_candidate_{_sha256(source)[:16]}"


def device_arch() -> str | None:
    """This machine's GPU architecture ("7.5" on a T4) as torch would build for it; None without a GPU."""
    import torch

    if not torch.cuda.is_available():
        return None
    known = [a.split("_")[1] for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
    known = [int("".join(c for c in a if c.isdigit())) for a in known]
    cap = torch.cuda.get_device_capability()
    if known:
        cap = min(cap, max((n // 10, n % 10) for n in known))
    return f"{cap[0]}.{cap[1]}"


def arch_for(source, arch: str | None = None) -> str | None:
    """The architecture to build `source` for: "cpu" for C++, else `arch` or this machine's GPU."""
    return (arch or device_arch()) if str(source).lower().endswith(".cu") else "cpu"


def tag(arch: str) -> str:
    """Everything a library has to match to be loaded in place of a fresh build."""
    import torch

    system = f"{platform.system().lower()}-{platform.machine()}"
    return f"{sys.implementation.cache_tag}-torch{torch.__version__}-cuda{torch.version.cuda}-{system}-{arch}"


def entry(source, cache) -> Path:
    """The directory holding every build of this source."""
    return Path(cache) / _sha256(source)


def write_manifest(lib: Path) -> None:
    nvcc = shutil.which("nvcc") or os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc")
    try:
        version = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[-1:]
    except (OSError, subprocess.SubprocessError):
        version = []
    (lib.parent / MANIFEST).write_text(json.dumps({"library": lib.name, "sha256": _sha256(lib), "nvcc": "".join(version)}) + "\n")


def find_in(entry_dir, want: str) -> Path | None:
    """The intact library built for `want` (a tag) in one source's entry, or None."""
    d = Path(entry_dir) / want
    try:
        m = json.loads((d / MANIFEST).read_text())
        lib = d / Path(m["library"]).name
        return lib if _sha256(lib) == m["sha256"] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def find(source, cache, want: str) -> Path | None:
    return find_in(entry(source, cache), want)


def load(lib: Path, name: str):
    """Import a built library, as torch.utils.cpp_extension.load does. This runs candidate code."""
    spec = importlib.util.spec_from_file_location(name, lib)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(source, cache, arch: str | None = None, timeout_s: float = 900) -> Path:
    """Compile `source` into `cache` unless it is already there; returns the library's path.

    arch: the GPU to build a .cu for, "7.5" for a T4 or "9.0" for an H100; needed on a machine
    without one. Raises BuildError when the source doesn't compile.
    """
    from .judge import _clean_env, _kill_group

    target = arch_for(source, arch)
    if target is None:
        raise ValueError("no GPU here to build for: pass arch (--arch), e.g. 7.5 for a T4 or 9.0 for an H100")
    want = tag(target)
    lib = find(source, cache, want)
    if lib is not None:
        return lib
    home = entry(source, cache)
    home.mkdir(parents=True, exist_ok=True)
    name = extension_name(source)
    with tempfile.TemporaryDirectory(prefix="kassay-build-") as tmp:
        copy = Path(tmp) / "src" / Path(source).name
        copy.parent.mkdir()
        shutil.copyfile(source, copy)
        env = {**_clean_env(), "TORCH_EXTENSIONS_DIR": str(Path(tmp) / "torch_extensions")}
        if target != "cpu":
            env["TORCH_CUDA_ARCH_LIST"] = f"{target}+PTX"  # what torch picks itself on a machine with that GPU
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-m", "kassay.buildcache", str(copy), name, str(Path(tmp) / "lib")],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=tmp,
            env=env,
            start_new_session=True,
        )
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise BuildError(f"{source}: still compiling after {timeout_s:g}s") from None
        finally:
            _kill_group(proc.pid)
            proc.wait()
        if proc.returncode != 0:
            raise BuildError(f"{source} did not compile:\n{out.decode(errors='replace')[-4000:]}")
        with tempfile.TemporaryDirectory(prefix=".new-", dir=home) as new:
            made = Path(new) / want
            made.mkdir()
            (built,) = (Path(tmp) / "lib").iterdir()
            write_manifest(Path(shutil.copy(built, made)))
            # Another builder may have put the same build there meanwhile: keep theirs if it is intact.
            if find_in(home, want) is None:
                shutil.rmtree(home / want, ignore_errors=True)
                try:
                    os.replace(made, home / want)
                except OSError:
                    pass
    lib = find_in(home, want)
    if lib is None:
        raise OSError(f"could not store the build in {home / want}")
    return lib


def _compile_only(source: str, name: str, out: str) -> None:
    """torch's own build (the same flags as the judge's), without its last step: importing the library."""
    from torch.utils import cpp_extension

    if not hasattr(cpp_extension, "_import_module_from_library"):
        raise RuntimeError("this torch version has no build step separate from loading; judge without a build cache")
    found = []
    cpp_extension._import_module_from_library = lambda module_name, path, is_python_module: found.append((module_name, path))
    cpp_extension.load(name=name, sources=[source])
    ((module_name, path),) = found
    os.mkdir(out)
    shutil.copy(os.path.join(path, module_name + getattr(cpp_extension, "LIB_EXT", ".so")), out)


if __name__ == "__main__":
    _compile_only(*sys.argv[1:])
