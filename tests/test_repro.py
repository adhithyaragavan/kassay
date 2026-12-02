"""Shrinking failing cases, and exporting them as standalone repro scripts (ROADMAP G2)."""

import math
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from kassay import T, check
from kassay.cli import load_module, main

EXAMPLES = Path(__file__).parent.parent / "examples"
RMS_SPEC = dict(inputs=[T("B", "N"), T("N")], kwargs={"eps": 1e-6}, device="cpu")

# Runs a script with kassay made unimportable, to prove the repro needs only torch and the kernel.
NO_KASSAY = textwrap.dedent(
    """
    import runpy, sys

    class Block:
        def find_spec(self, name, path=None, target=None):
            if name == "kassay" or name.startswith("kassay."):
                raise ModuleNotFoundError(f"No module named {name!r} (blocked by test)")

    sys.meta_path.insert(0, Block())
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    """
)


@pytest.fixture(scope="module")
def rms():
    return load_module(str(EXAMPLES / "rmsnorm.py"))


@pytest.fixture(scope="module")
def sm():
    return load_module(str(EXAMPLES / "softmax.py"))


def run_without_kassay(script: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", "-c", NO_KASSAY, str(script)], capture_output=True, text=True, cwd=script.parent)


def representative(report, kind):
    return next(f for f in report.failures if f.kind == kind and f.shrunk_dims)


def test_shrink_finds_smaller_case_that_still_fails(rms):
    r = check(rms.rmsnorm_assumes_contiguous, rms.reference, dtypes=[torch.float32], **RMS_SPEC)
    f = representative(r, "noncontiguous")
    assert math.prod(f.shrunk_dims.values()) < math.prod(f.dims.values()), f
    assert f.shrunk and f.shrunk in r.summary()

    pinned = {s: [n] for s, n in f.shrunk_dims.items()}
    again = check(rms.rmsnorm_assumes_contiguous, rms.reference, dtypes=[torch.float32], dims=pinned, **RMS_SPEC)
    assert "noncontiguous" in {x.kind for x in again.failures}


def test_shrink_is_deterministic(sm):
    a = check(sm.softmax_naive, sm.reference, [T("B", "N")], device="cpu", seed=3)
    b = check(sm.softmax_naive, sm.reference, [T("B", "N")], device="cpu", seed=3)
    assert [(f.shrunk, f.shrunk_dims) for f in a.failures] == [(f.shrunk, f.shrunk_dims) for f in b.failures]
    assert any(f.shrunk for f in a.failures)


def test_fixed_shapes_do_not_shrink(rms):
    r = check(rms.rmsnorm_eps_outside_sqrt, rms.reference, [T(4, 64), T(64)], kwargs={"eps": 1e-6}, device="cpu")
    assert not r.passed and not any(f.shrunk for f in r.failures)


def test_correct_kernel_writes_no_repro(rms, tmp_path):
    r = check(rms.rmsnorm_correct, rms.reference, repro_dir=tmp_path, **RMS_SPEC)
    assert r.passed and list(tmp_path.iterdir()) == []


def test_repro_runs_without_kassay_and_fails(sm, tmp_path):
    r = check(sm.softmax_naive, sm.reference, [T("B", "N")], device="cpu", repro_dir=tmp_path)
    f = representative(r, "large_magnitude")
    script = Path(f.repro)
    assert script.parent == tmp_path and script.exists() and f.repro in r.summary()
    assert not re.search(r"^\s*(import|from) kassay", script.read_text(), re.M)

    p = run_without_kassay(script)
    assert p.returncode == 1, p.stdout + p.stderr
    assert "FAIL" in p.stdout and "reference error" in p.stdout


def test_repro_keeps_strides_and_reproduces_layout_bug(rms, tmp_path):
    r = check(rms.rmsnorm_assumes_contiguous, rms.reference, repro_dir=tmp_path, **RMS_SPEC)
    script = Path(representative(r, "noncontiguous").repro)
    x = torch.load(script.with_suffix(".pt"), weights_only=False)["args"][0]
    assert not x.is_contiguous() and x.stride()[-1] == 2

    p = run_without_kassay(script)
    assert p.returncode == 1, p.stdout + p.stderr


def test_repro_of_correct_kernel_on_failing_inputs_passes(rms, tmp_path):
    """The script's verdict comes from the comparison, not a hard-coded FAIL: swap in the correct kernel."""
    r = check(rms.rmsnorm_assumes_contiguous, rms.reference, repro_dir=tmp_path, **RMS_SPEC)
    script = Path(representative(r, "noncontiguous").repro)
    script.write_text(script.read_text().replace("'rmsnorm_assumes_contiguous'", "'rmsnorm_correct'"))
    p = run_without_kassay(script)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "PASS" in p.stdout


GRAD_KERNEL = """
import torch


class _BadBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(xf, w, rstd)
        return (xf * rstd * w.float()).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        xf, w, rstd = ctx.saved_tensors
        dx = dy.float() * w.float() * rstd  # forgets the derivative of rstd
        return dx.to(dy.dtype), (dy.float() * xf * rstd).sum(0).to(w.dtype), None


def rmsnorm_bad_backward(x, w, eps=1e-6):
    return _BadBackward.apply(x, w, eps)
"""


def test_grad_repro(rms, tmp_path):
    kernel = tmp_path / "kernels" / "bad_grad_kernel.py"
    kernel.parent.mkdir()
    kernel.write_text(GRAD_KERNEL)
    mod = load_module(str(kernel))
    out = tmp_path / "repros"
    r = check(mod.rmsnorm_bad_backward, rms.reference, dtypes=[torch.float32], grad=True, repro_dir=out, **RMS_SPEC)
    f = next(f for f in r.failures if f.kind.startswith("grad/") and f.repro)
    p = run_without_kassay(Path(f.repro))
    assert p.returncode == 1 and "FAIL" in p.stdout, p.stdout + p.stderr


def test_unimportable_candidate_is_reported_not_crashed(rms, tmp_path):
    r = check(lambda x, w, eps=1e-6: x * 0, rms.reference, dtypes=[torch.float32], repro_dir=tmp_path, **RMS_SPEC)
    assert not r.passed
    assert any(f.repro.startswith("not written") for f in r.failures)


def test_cli_repro_dir(tmp_path, capsys):
    assert main(["run", str(EXAMPLES / "softmax.py"), "--device", "cpu", "--only", "naive", "--repro-dir", str(tmp_path)]) == 1
    scripts = list(tmp_path.glob("*.py"))
    assert scripts and all(s.with_suffix(".pt").exists() for s in scripts)
    assert main(["run", str(EXAMPLES / "softmax.py"), "--device", "cpu", "--only", "stable", "--repro-dir", str(tmp_path / "ok")]) == 0
    assert not (tmp_path / "ok").exists() or not list((tmp_path / "ok").iterdir())
