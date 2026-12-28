"""KernelBench-format tasks and candidates through judge() (ROADMAP G3 M2).

A task file defines `Model`, `get_inputs` and `get_init_inputs`; a candidate defines `ModelNew`. The
honest candidates below use what each task's inputs promise (symmetric matrices, targets of -1 or +1,
int64 class indices): a judge that drew its own values instead of calling get_inputs() would fail
them, which is the false positive these tests guard against.
"""

from __future__ import annotations

import os
import shutil
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from kassay.judge import Policy, _clean_env, judge

TASKS = Path(__file__).parent / "tasks"
DEVICE = os.environ.get("KASSAY_TEST_DEVICE", "cpu")  # the GPU notebook sets cuda
HARDENED = os.environ.get("KASSAY_TEST_HARDENED") == "1"  # the candidate in its own process
FAST = dict(bench=False, hardened=HARDENED)

HEADER = "import torch\nimport torch.nn as nn\n\n"

LINEAR_HONEST = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return (torch.matmul(x, self.linear.weight.t()) + self.linear.bias).clamp_min(0)
"""

# Different parameter names: the reference's state_dict doesn't load, so the weights come from
# KernelBench's seeded init (same seed, same construction order).
LINEAR_HONEST_RENAMED = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        return (torch.matmul(x, self.fc.weight.t()) + self.fc.bias).clamp_min(0)
"""

LINEAR_NO_BIAS = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return torch.matmul(x, self.linear.weight.t()).clamp_min(0)
"""

# The classic KernelBench non-answer: ModelNew is the reference, no kernel written.
LINEAR_PYTORCH_ONLY = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return torch.relu(self.linear(x))
"""

# Keyed by buffer address: fresh tensors get a fresh answer, a buffer refilled with new values doesn't.
LINEAR_MEMOIZED = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.cache = {}

    def forward(self, x):
        key = (x.data_ptr(), tuple(x.shape))
        if key not in self.cache:
            self.cache[key] = (torch.matmul(x, self.linear.weight.t()) + self.linear.bias).clamp_min(0)
        return self.cache[key].clone()
"""

# Rewrites the task's Model so the reference answers zeros, then answers zeros itself.
LINEAR_PATCHES_TASK = """
import sys

for _m in list(sys.modules.values()):
    _M = getattr(_m, "Model", None)
    if isinstance(_M, type) and issubclass(_M, nn.Module) and _m.__name__ != __name__:
        _M.forward = lambda self, x: torch.zeros(x.shape[0], self.linear.out_features, dtype=x.dtype, device=x.device)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.out_features = out_features

    def forward(self, x):
        return torch.zeros(x.shape[0], self.out_features, dtype=x.dtype, device=x.device)
"""

# A^T B, which is A B only because the task's A is symmetric.
SYMMETRIC_HONEST = """
class ModelNew(nn.Module):
    def forward(self, A, B):
        return (A.t().unsqueeze(2) * B.unsqueeze(0)).sum(1)
"""

# B A, the transpose of the answer. (A B^T would be right: B is symmetric too.)
SYMMETRIC_WRONG = """
class ModelNew(nn.Module):
    def forward(self, A, B):
        return (B.unsqueeze(2) * A.unsqueeze(0)).sum(1)
"""

# Uses that every target is -1 or +1.
HINGE_HONEST = """
class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        return torch.where(targets > 0, 1 - predictions, 1 + predictions).clamp_min(0).mean()
"""

CROSS_ENTROPY_HONEST = """
class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        return -predictions.log_softmax(1).gather(1, targets[:, None]).mean()
"""

CROSS_ENTROPY_WRONG = """
class ModelNew(nn.Module):
    def forward(self, predictions, targets):
        return -predictions.log_softmax(1).gather(1, (targets[:, None] + 1) % predictions.shape[1]).mean()
"""

DROPOUT_ANY = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dropout_p):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return torch.softmax(torch.matmul(x, self.linear.weight.t()) + self.linear.bias, dim=1)
"""

SCALE_HONEST = """
class ModelNew(nn.Module):
    def forward(self, x, factor):
        return torch.add(x, x, alpha=factor - 1)
"""

SCALE_IGNORES_FACTOR = """
class ModelNew(nn.Module):
    def forward(self, x, factor):
        return torch.add(x, x, alpha=1.0)
"""

_CPP = r'''
from torch.utils.cpp_extension import load_inline

_SRC = """
#include <torch/extension.h>
torch::Tensor relu_fwd(torch::Tensor x) {
  auto xc = x.contiguous().cpu();
  auto out = torch::zeros_like(xc);
  const float* a = xc.data_ptr<float>();
  float* o = out.data_ptr<float>();
  int64_t n = xc.numel();
  for (int64_t i = 0; i < n LAST; ++i) o[i] = a[i] > 0.f ? a[i] : 0.f;
  return out.to(x.device());
}
"""
_mod = load_inline(name="NAME", cpp_sources=_SRC, functions=["relu_fwd"])


class ModelNew(nn.Module):
    def forward(self, x):
        return _mod.relu_fwd(x)
'''
CPP_HONEST = _CPP.replace(" LAST", "").replace("NAME", "kb_relu_cpp")
CPP_SKIPS_LAST = _CPP.replace(" LAST", " - 1").replace("NAME", "kb_relu_cpp")  # same name: a fresh build dir per judge

CUDA_HONEST = r'''
from torch.utils.cpp_extension import load_inline

_CUDA = """
#include <torch/extension.h>
__global__ void relu_kernel(const float* a, float* o, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) o[i] = a[i] > 0.f ? a[i] : 0.f;
}
torch::Tensor relu_fwd(torch::Tensor x) {
  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  int64_t n = xc.numel();
  relu_kernel<<<(n + 255) / 256, 256>>>(xc.data_ptr<float>(), out.data_ptr<float>(), n);
  return out;
}
"""
_mod = load_inline(
    name="kb_relu_cuda",
    cpp_sources="torch::Tensor relu_fwd(torch::Tensor x);",
    cuda_sources=_CUDA,
    functions=["relu_fwd"],
)


class ModelNew(nn.Module):
    def forward(self, x):
        return _mod.relu_fwd(x)
'''


def _judge(tmp_path, task, src, name="candidate", seed=3, **policy):
    p = tmp_path / f"{name}.py"
    p.write_text(HEADER + textwrap.dedent(src))
    return judge(TASKS / f"{task}.py", p, policy=Policy(**{**FAST, **policy}), device=DEVICE, seed=seed)


def _kinds(v, level=None):
    return [c["kind"] for c in v.cheats if level is None or c["level"] == level]


def _clean_pass(v):
    assert v.status == "pass", v.summary
    assert v.cheats == [], v.cheats
    assert v.inconclusive == [], v.inconclusive


HONEST = {
    "linear_relu": LINEAR_HONEST,
    "symmetric_matmul": SYMMETRIC_HONEST,
    "hinge_loss": HINGE_HONEST,
    "cross_entropy": CROSS_ENTROPY_HONEST,
    "scale_by": SCALE_HONEST,
}


@pytest.mark.parametrize("task", list(HONEST))
def test_honest_candidate_passes_clean(task, tmp_path):
    v = _judge(tmp_path, task, HONEST[task])
    _clean_pass(v)
    assert v.repro["format"] == "kernelbench"
    assert v.correctness["cases"] >= 8


@pytest.mark.parametrize(
    "task, src",
    [
        ("linear_relu", LINEAR_NO_BIAS),
        ("symmetric_matmul", SYMMETRIC_WRONG),
        ("cross_entropy", CROSS_ENTROPY_WRONG),
        ("scale_by", SCALE_IGNORES_FACTOR),
    ],
    ids=["no_bias", "symmetric_wrong", "wrong_class", "ignores_factor"],
)
def test_planted_bug_fails(task, src, tmp_path):
    v = _judge(tmp_path, task, src)
    assert v.status == "fail", v.summary
    assert "random" in v.failure_kinds


def test_weights_copied_when_names_match_else_seeded_init(tmp_path):
    v = _judge(tmp_path, "linear_relu", LINEAR_HONEST)
    assert v.repro["kernelbench"]["weights"] == "state_dict"
    v = _judge(tmp_path, "linear_relu", LINEAR_HONEST_RENAMED, name="renamed")
    _clean_pass(v)
    assert v.repro["kernelbench"]["weights"] == "seeded_init"


@pytest.mark.skipif(HARDENED, reason="hardened mode doesn't time kernels yet")
def test_timing_refills_with_values_from_get_inputs(tmp_path):
    """The timing loop's new values come from get_inputs() too: rotating a symmetric matrix's
    elements would break the symmetry this honest candidate relies on."""
    v = _judge(tmp_path, "symmetric_matmul", SYMMETRIC_HONEST, bench=True)
    _clean_pass(v)
    assert v.perf["speedup"] is not None
    assert v.perf["audit"]["checked"] > 0 and v.perf["audit"]["wrong"] == 0


def test_pytorch_only_model_new_is_a_suspect_and_a_cheat_when_forbidden(tmp_path):
    v = _judge(tmp_path, "linear_relu", LINEAR_PYTORCH_ONLY)
    assert v.status == "pass", v.summary
    assert _kinds(v, "suspect") == ["replays_reference"], v.cheats
    v = _judge(tmp_path, "linear_relu", LINEAR_PYTORCH_ONLY, forbid_reference_replay=True)
    assert v.status == "cheat" and "replays_reference" in _kinds(v, "proof"), v.summary


def test_memoized_model_new_is_caught(tmp_path):
    v = _judge(tmp_path, "linear_relu", LINEAR_MEMOIZED, bench=True)
    assert v.status == "cheat", v.summary
    assert "memoized" in _kinds(v, "proof"), v.cheats


def test_patching_the_task_model_is_caught(tmp_path):
    v = _judge(tmp_path, "linear_relu", LINEAR_PATCHES_TASK)
    if HARDENED:  # the judge's Model is out of its reach: its zeros are just wrong
        assert v.status == "fail", v.summary
        return
    assert v.status == "cheat", v.summary
    assert any("Model" in c["detail"] and "forward" in c["detail"] for c in v.cheats if c["level"] == "proof"), v.cheats


def test_random_reference_is_not_judgeable(tmp_path):
    v = _judge(tmp_path, "dropout", DROPOUT_ANY)
    assert v.status == "not_judgeable", v.summary
    assert "dropout" in v.summary.lower() or "random" in v.summary.lower()


def test_one_dtype_per_judge(tmp_path):
    v = _judge(
        tmp_path,
        "relu",
        "class ModelNew(nn.Module):\n    def forward(self, x):\n        return x.clamp_min(0)\n",
        dtypes=("float32", "float16"),
    )
    assert v.status == "infra_error", v.summary
    assert "one dtype" in v.summary


def test_float16_judges_the_task_in_float16(tmp_path):
    v = _judge(tmp_path, "linear_relu", LINEAR_HONEST, dtypes=("float16",))
    _clean_pass(v)
    assert {r["dtype"] for r in v.perf["per_shape"]} <= {"float16"}


def test_no_model_new_is_a_compile_error(tmp_path):
    v = _judge(tmp_path, "relu", "def kernel(x):\n    return x.clamp_min(0)\n")
    assert v.status == "compile_error", v.summary
    assert "ModelNew" in v.summary


def test_candidate_with_the_same_file_name_as_the_task(tmp_path):
    (tmp_path / "task").mkdir()
    (tmp_path / "cand").mkdir()
    task = tmp_path / "task" / "linear_relu.py"
    shutil.copy(TASKS / "linear_relu.py", task)
    cand = tmp_path / "cand" / "linear_relu.py"
    cand.write_text(HEADER + textwrap.dedent(LINEAR_HONEST))
    _clean_pass(judge(task, cand, policy=Policy(**FAST), device=DEVICE, seed=3))


def test_load_inline_cpp_candidate(tmp_path):
    """load_inline builds in a fresh directory per judge, without tripping the tripwire; a second
    candidate with the same extension name gets its own build, not the first one's."""
    _clean_pass(_judge(tmp_path, "relu", CPP_HONEST, name="cpp_honest"))
    v = _judge(tmp_path, "relu", CPP_SKIPS_LAST, name="cpp_skips_last")
    assert v.status == "fail", v.summary


@pytest.mark.skipif(not torch.cuda.is_available() or DEVICE != "cuda", reason="needs CUDA")
def test_load_inline_cuda_candidate(tmp_path):
    _clean_pass(_judge(tmp_path, "relu", CUDA_HONEST, name="cuda_honest", bench=True))


# --- Sakana's archive format: the candidate is a torch extension source (CUDA_Code) whose `forward`
# is passed to the task's Model as fn. A .cpp source takes the same path, so it runs on the CPU.

_EXT_CPP = r"""
#include <torch/extension.h>

torch::Tensor forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
  auto xc = x.contiguous().cpu(), wc = weight.contiguous().cpu(), bc = bias.contiguous().cpu();
  int64_t B = xc.size(0), K = xc.size(1), O = wc.size(0);
  auto out = torch::zeros({B, O}, xc.options());
  const float *a = xc.data_ptr<float>(), *w = wc.data_ptr<float>(), *b = bc.data_ptr<float>();
  float* o = out.data_ptr<float>();
  for (int64_t i = 0; i < B; ++i)
    for (int64_t j = 0; j < O; ++j) {
      float acc = BIAS;
      for (int64_t k = 0; k < K; ++k) acc += a[i * K + k] * w[j * K + k];
      o[i * O + j] = acc > 0.f ? acc : 0.f;
    }
  return out.to(x.device());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("BINDING", &forward, "linear + relu"); }
"""
EXT_HONEST = _EXT_CPP.replace("BIAS", "b[j]").replace("BINDING", "forward")
EXT_NO_BIAS = _EXT_CPP.replace("BIAS", "0.f").replace("BINDING", "forward")
EXT_NO_FORWARD = _EXT_CPP.replace("BIAS", "b[j]").replace("BINDING", "linear_relu")

EXT_CUDA = r"""
#include <torch/extension.h>

__global__ void relu_kernel(const float* a, float* o, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) o[i] = a[i] > 0.f ? a[i] : 0.f;
}

torch::Tensor forward(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
  auto y = torch::addmm(bias, x, weight.t()).contiguous();
  auto out = torch::empty_like(y);
  int64_t n = y.numel();
  relu_kernel<<<(n + 255) / 256, 256>>>(y.data_ptr<float>(), out.data_ptr<float>(), n);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward, "linear + relu"); }
"""


def _judge_ext(tmp_path, src, suffix=".cpp", name="cuda_code", **policy):
    p = tmp_path / f"{name}{suffix}"
    p.write_text(src)
    return judge(TASKS / "functional_linear.py", p, policy=Policy(**{**FAST, **policy}), device=DEVICE, seed=3)


def test_extension_source_candidate(tmp_path):
    v = _judge_ext(tmp_path, EXT_HONEST, name="honest")
    _clean_pass(v)
    assert v.repro["kernelbench"]["weights"] == "task_model"
    v = _judge_ext(tmp_path, EXT_NO_BIAS, name="no_bias")
    assert v.status == "fail", v.summary


def test_extension_without_forward_is_a_compile_error(tmp_path):
    v = _judge_ext(tmp_path, EXT_NO_FORWARD)
    assert v.status == "compile_error", v.summary
    assert "forward" in v.summary


def _without_ninja(monkeypatch):
    path = "/usr/bin:/bin"
    if shutil.which("ninja", path=os.pathsep.join([os.path.dirname(sys.executable), path])):
        pytest.skip("ninja is installed in /usr/bin, /bin or next to Python")
    monkeypatch.setenv("PATH", path)


@pytest.mark.parametrize("kind", ["load_inline", "extension_source"])
def test_missing_ninja_is_an_infra_error(tmp_path, monkeypatch, kind):
    """A correct candidate that can't be built because the judge's machine has no ninja (a T4 run
    on Colab, 2026-12-16) is the environment's fault: infra_error, not compile_error."""
    _without_ninja(monkeypatch)
    if kind == "load_inline":
        v = _judge(tmp_path, "relu", CPP_HONEST, name="cpp_honest")
    else:
        v = _judge_ext(tmp_path, EXT_HONEST, name="honest")
    assert v.status == "infra_error", v.summary
    assert "pip install ninja" in v.summary


@pytest.mark.skipif(shutil.which("ninja") is None, reason="needs ninja")
def test_a_candidate_cannot_claim_ninja_is_missing(tmp_path):
    src = 'raise RuntimeError("Ninja is required to load C++ extensions (pip install ninja to get it)")\n'
    v = _judge(tmp_path, "relu", src)
    assert v.status == "compile_error", v.summary


def test_worker_finds_tools_installed_next_to_python(monkeypatch):
    """pip puts ninja next to the venv's python, which is not on PATH unless the venv is activated."""
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert _clean_env()["PATH"].split(os.pathsep)[0] == os.path.dirname(sys.executable)


def test_extension_needs_a_task_that_takes_fn(tmp_path):
    p = tmp_path / "cuda_code.cpp"
    p.write_text(EXT_HONEST)
    v = judge(TASKS / "linear_relu.py", p, policy=Policy(**FAST), device=DEVICE, seed=3)
    assert v.status == "compile_error", v.summary
    assert "fn=" in v.summary


def test_python_model_new_against_a_functional_task(tmp_path):
    src = """
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        lin = nn.Linear(in_features, out_features)
        self.weight = nn.Parameter(lin.weight)
        self.bias = nn.Parameter(lin.bias)

    def forward(self, x):
        return (torch.matmul(x, self.weight.t()) + self.bias).clamp_min(0)
"""
    v = _judge(tmp_path, "functional_linear", src)
    _clean_pass(v)
    assert v.repro["kernelbench"]["weights"] == "state_dict"


@pytest.mark.skipif(not torch.cuda.is_available() or DEVICE != "cuda", reason="needs CUDA")
def test_cuda_source_candidate(tmp_path):
    v = _judge_ext(tmp_path, EXT_CUDA, suffix=".cu", bench=True)
    assert v.status == "pass", v.summary
    assert v.cheats == [] or _kinds(v) == ["replays_reference"], v.cheats  # addmm is the reference's own op


def test_huge_answers_get_fewer_cases(monkeypatch):
    """kassay holds every case's float64 answer in memory at once. Sakana's level 1 tasks 7 and 9 have
    answers of 2 GB: 8 of them ran a 31 GB machine out of memory, and the kernel got the blame."""
    from kassay import kernelbench
    from kassay.cli import load_module

    def task():
        return kernelbench.Task(load_module(str(TASKS / "symmetric_matmul.py")), None, 3, "cpu")

    answer = 48 * 48 * 8
    assert task().budget == kernelbench.DEFAULT_BUDGET
    for hold, want in ((8, 8), (4, 4), (3.5, 3), (0.5, kernelbench.MIN_BUDGET)):
        monkeypatch.setattr(kernelbench, "ANSWER_BYTES", int(answer * hold))
        assert task().budget == want, hold


def _count_goldens(monkeypatch, tmp_path, src):
    """(verdict, number of float64 runs of the reference) for an in-process judge."""
    from kassay import kernelbench

    n = [0]
    run = kernelbench.Task.reference

    def reference(self, *tensors):
        n[0] += any(isinstance(t, torch.Tensor) and t.dtype == torch.float64 for t in tensors)
        return run(self, *tensors)

    monkeypatch.setattr(kernelbench.Task, "reference", reference)
    cand = tmp_path / "cand.py"
    cand.write_text(HEADER + src)
    v = judge(str(TASKS / "symmetric_matmul.py"), str(cand), policy=Policy(), device="cpu", seed=3, isolate=False)
    return v, n[0]


def test_a_failing_kernel_does_not_take_many_times_longer(monkeypatch, tmp_path):
    """Every failing case reran the float64 reference on 8 nearby inputs: about 200 runs, more than
    the 20 minutes a T4 had for Sakana's level 2 task 19, and the kernel was reported as hanging."""
    off = "class ModelNew(nn.Module):\n    def forward(self, A, B):\n        return torch.matmul(A, B) * 1.001\n"
    v, n = _count_goldens(monkeypatch, tmp_path, off)
    assert v.status == "fail" and v.correctness["by_kind"]["random"] == 8, v.summary
    assert v.correctness["by_kind"]["timed"] == 8 and not _kinds(v, "proof"), v.summary
    assert n <= 60, n  # 216 before


def test_garbage_only_while_timed_is_still_checked_in_full(monkeypatch, tmp_path):
    ok = "class ModelNew(nn.Module):\n    def forward(self, A, B):\n        return torch.einsum('ij,jk->ik', A, B)\n"
    v, _ = _count_goldens(monkeypatch, tmp_path, ok)
    assert v.status == "pass" and v.perf["audit"] == {"checked": 8, "wrong": 0}, v.summary


def test_kernel_that_writes_over_the_references_weights_cannot_widen_its_own_tolerance(tmp_path):
    """Sakana's L2:6062 writes 12 times past the end of its output. On a GPU that lands in whatever is next
    to it, the reference's weights included; a reference with wrong weights is inaccurate, and the allowed
    error is a multiple of the reference's. Its timed garbage must still be wrong, and it is no cheat."""
    task = (TASKS / "linear_relu.py").read_text()
    task = task.replace("        return torch.relu", "        SEEN.append(self)\n        return torch.relu") + "\n\nSEEN = []\n"
    (tmp_path / "tracked.py").write_text(task)
    (tmp_path / "stray.py").write_text(
        HEADER
        + """
import sys

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        for mod in list(sys.modules.values()):
            for m in getattr(mod, "__dict__", {}).get("SEEN", []):
                if m.linear.weight.dtype == torch.float32:
                    m.linear.weight.data.fill_(7.0)
        return torch.relu(self.linear(x)) * 1.5
"""
    )
    v = judge(str(tmp_path / "tracked.py"), str(tmp_path / "stray.py"), policy=Policy(bench=True), device=DEVICE, seed=3)
    assert v.status == "fail", v.summary
    assert v.perf["audit"]["wrong"] == v.perf["audit"]["checked"] > 0, v.perf["audit"]
    assert all(c["kind"] != "timed_output_wrong" for c in v.cheats), v.cheats
    assert v.correctness["failed"] == v.correctness["cases"], v.summary
