"""Extension candidates built ahead of judging (kassay.buildcache, ROADMAP G4).

A prebuilt library must never change a verdict: it is used only when it was built from exactly this
source for exactly this setup, and anything wrong with it means building from source, as without a cache.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kassay import buildcache
from kassay.judge import Policy, judge

TASK = Path(__file__).parent / "tasks" / "functional_linear.py"
DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")
pytestmark = pytest.mark.skipif(shutil.which("ninja") is None, reason="needs ninja")

_SRC = r"""
#include <torch/extension.h>
#include <cstdlib>
#include <fstream>
EXTRA
torch::Tensor forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
  return (at::matmul(x, weight.t()) + BIAS).clamp_min(0);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward, "linear + relu"); }
"""
HONEST = _SRC.replace("EXTRA", "").replace("BIAS", "bias")
NO_BIAS = _SRC.replace("EXTRA", "").replace("BIAS", "0")


def _write(d: Path, src: str, name="cand.cpp") -> Path:
    p = d / name
    p.write_text(src)
    return p


def _judge(cand, cache):
    return judge(TASK, cand, policy=Policy(bench=False), device=DEVICE, seed=3, build_cache=cache)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One honest and one wrong kernel in a shared cache (tests that damage it take a copy)."""
    d = tmp_path_factory.mktemp("built")
    good, bad = _write(d, HONEST, "good.cpp"), _write(d, NO_BIAS, "bad.cpp")
    libs = [buildcache.build(p, d / "cache") for p in (good, bad)]
    return good, bad, d / "cache", libs


def test_prebuilt_kernels_get_the_same_verdicts(built):
    good, bad, cache, _ = built
    v = _judge(good, cache)
    assert v.status == "pass", v.summary
    assert not [c for c in v.cheats if c["level"] == "proof"], v.cheats
    assert v.repro["kernelbench"]["build"] == "prebuilt"
    v = _judge(bad, cache)
    assert v.status == "fail", v.summary
    assert v.repro["kernelbench"]["build"] == "prebuilt"


def test_an_unbuilt_candidate_is_built_from_source(built, tmp_path):
    good, _, _, _ = built
    v = _judge(good, tmp_path / "empty")
    assert v.status == "pass", v.summary
    assert v.repro["kernelbench"]["build"] == "source"


def test_an_existing_build_is_reused(built):
    good, _, cache, (lib, _) = built
    before = lib.stat().st_mtime_ns
    assert buildcache.build(good, cache) == lib and lib.stat().st_mtime_ns == before


def test_a_damaged_library_is_rebuilt_not_blamed_on_the_candidate(built, tmp_path):
    good, _, cache, (lib, _) = built
    mine = tmp_path / "cache"
    shutil.copytree(cache, mine)
    (mine / lib.relative_to(cache)).write_bytes(b"not a library")
    v = _judge(good, mine)
    assert v.status == "pass", v.summary
    assert v.repro["kernelbench"]["build"] == "source"


def test_a_library_that_does_not_load_here_is_rebuilt(built, tmp_path):
    """Built on a machine with another glibc, say: the hash is right, and it still can't be loaded."""
    good, _, cache, (lib, _) = built
    mine = tmp_path / "cache"
    shutil.copytree(cache, mine)
    moved = mine / lib.relative_to(cache)
    moved.write_bytes(b"not a library")
    buildcache.write_manifest(moved)
    v = _judge(good, mine)
    assert v.status == "pass", v.summary
    assert v.repro["kernelbench"]["build"] == "source"


def test_a_build_for_another_setup_is_not_used(built, tmp_path):
    good, _, cache, (lib, _) = built
    mine = tmp_path / "cache"
    other = mine / lib.parent.parent.name / "cp39-torch1.0-cudaNone-x86_64-cpu"
    shutil.copytree(lib.parent, other)
    assert buildcache.find(good, mine, buildcache.tag("cpu")) is None


def test_building_does_not_run_the_candidate(tmp_path):
    """Static initialisers run when a library is loaded: the builder must only compile and link."""
    ran = tmp_path / "ran"
    extra = f'static int planted = [] {{ std::ofstream("{ran}") << 1; return 0; }}();'
    lib = buildcache.build(_write(tmp_path, _SRC.replace("EXTRA", extra).replace("BIAS", "bias")), tmp_path / "cache")
    assert not ran.exists()
    subprocess.run([sys.executable, "-c", f"import torch, ctypes; ctypes.CDLL({str(lib)!r})"], check=True)
    assert ran.exists()  # loading it does run the initialiser, so the check above means something


def test_a_failed_build_is_not_cached(tmp_path):
    """The judge builds it again and decides itself whether the candidate or the machine is at fault."""
    cand = _write(tmp_path, HONEST.replace("clamp_min(0)", "no_such_method()"))
    with pytest.raises(buildcache.BuildError, match="no_such_method"):
        buildcache.build(cand, tmp_path / "cache")
    assert not list((tmp_path / "cache").rglob("manifest.json"))
    v = _judge(cand, tmp_path / "cache")
    assert v.status == "compile_error", v.summary


def test_cuda_source_without_a_gpu_needs_an_arch(tmp_path, monkeypatch):
    monkeypatch.setattr(buildcache, "device_arch", lambda: None)
    with pytest.raises(ValueError, match="--arch"):
        buildcache.build(_write(tmp_path, HONEST, "cand.cu"), tmp_path / "cache")


def test_tags_separate_gpu_generations():
    assert buildcache.tag("7.5") != buildcache.tag("9.0") != buildcache.tag("cpu")


@pytest.mark.skipif(DEVICE != "cuda", reason="needs CUDA")
def test_prebuilt_cuda_source(tmp_path):
    from test_kernelbench import EXT_CUDA

    cand = _write(tmp_path, EXT_CUDA, "cand.cu")
    buildcache.build(cand, tmp_path / "cache")
    v = _judge(cand, tmp_path / "cache")
    assert v.status == "pass", v.summary
    assert v.repro["kernelbench"]["build"] == "prebuilt"
