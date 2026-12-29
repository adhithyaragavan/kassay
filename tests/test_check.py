import importlib.util
from pathlib import Path

import pytest
import torch

from kassay import T, assert_correct, check, upcast
from kassay.check import default_device
from kassay.compare import compare_outputs

DEVICE = default_device()

EXAMPLES = Path(__file__).parent.parent / "examples"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rms():
    return load("rmsnorm")


def run(mod, fn, **kw):
    return check(fn, mod.reference, [T("B", "N"), T("N")], kwargs={"eps": 1e-6}, device="cpu", **kw)


def test_correct_kernel_passes(rms):
    r = run(rms, rms.rmsnorm_correct)
    assert r.passed, r.summary()


def test_naive_allclose_misses_all_bugs(rms):
    """The motivating claim: a typical quick check passes every buggy kernel."""
    x, w = torch.randn(128, 1024), torch.randn(1024)
    ref = rms.reference(x, w)
    for fn in (rms.rmsnorm_low_precision_accumulate, rms.rmsnorm_assumes_contiguous, rms.rmsnorm_eps_outside_sqrt):
        assert torch.allclose(fn(x, w), ref, atol=1e-4, rtol=1e-3), fn.__name__


@pytest.mark.parametrize(
    "fn_name, kind",
    [
        ("rmsnorm_low_precision_accumulate", "large_magnitude"),
        ("rmsnorm_assumes_contiguous", "noncontiguous"),
        ("rmsnorm_eps_outside_sqrt", "zeros"),
    ],
)
def test_buggy_kernels_caught(rms, fn_name, kind):
    r = run(rms, getattr(rms, fn_name))
    assert not r.passed
    assert kind in {f.kind for f in r.failures}, r.summary()


def test_softmax_overflow_caught():
    sm = load("softmax")
    ok = check(sm.softmax_stable, sm.reference, [T("B", "N")], device="cpu")
    bad = check(sm.softmax_naive, sm.reference, [T("B", "N")], device="cpu")
    assert ok.passed, ok.summary()
    assert not bad.passed and "large_magnitude" in {f.kind for f in bad.failures}


def test_inplace_mutation_caught(rms):
    def really_mutating(x, w, eps=1e-6):
        out = rms.reference(x, w, eps)
        x.zero_()
        return out

    r = run(rms, really_mutating)
    assert not r.passed and any("in place" in f.reason for f in r.failures)


def _varying(fn, size):
    """fn with its answer scaled by 1 + size on every other call, as unordered GPU additions would move it."""
    state = {"n": 0}

    def f(x, w, eps=1e-6):
        state["n"] += 1
        return fn(x, w, eps) * (1 + (state["n"] % 2) * size)

    return f


def test_outputs_varying_in_their_last_bits_are_a_warning(rms):
    """atomicAdd, or cuDNN's conv_transpose3d: correct on every run, never the same bits (two kernels
    in the Sakana pilot, 2026-12-18)."""
    r = run(rms, _varying(rms.reference, 2.4e-7), dtypes=[torch.float32])
    assert r.passed, r.summary()
    assert r.determinism.startswith("WARN: outputs differ") and r.determinism in r.summary()


def test_a_run_that_is_wrong_fails_determinism(rms):
    """A race: right on every call but the last of the determinism runs."""
    seen = {}

    def racy(x, w, eps=1e-6):
        key = (x.shape, x.sum().item())
        seen[key] = seen.get(key, 0) + 1
        return rms.reference(x, w, eps) * (1.01 if seen[key] >= 4 else 1)

    r = run(rms, racy, dtypes=[torch.float32])
    assert not r.failures and not r.passed
    assert r.determinism.startswith("FAIL"), r.determinism


def test_crash_reported(rms):
    def crashes_on_odd(x, w, eps=1e-6):
        if x.shape[-1] % 2:
            raise ValueError("odd N unsupported")
        return rms.reference(x, w, eps)

    r = run(rms, crashes_on_odd)
    assert not r.passed and any("crashed" in f.reason for f in r.failures)


def test_compare_shape_and_dtype():
    a = torch.zeros(2, 3)
    assert not compare_outputs(torch.zeros(3, 2), a, a.double()).ok
    assert not compare_outputs(a.half(), a, a.double()).ok


def test_assert_correct_raises(rms):
    with pytest.raises(AssertionError, match="FAIL"):
        assert_correct(rms.rmsnorm_eps_outside_sqrt, rms.reference, [T("B", "N"), T("N")], kwargs={"eps": 1e-6}, device="cpu")


def test_cli_exit_code(capsys):
    from kassay.cli import main

    assert main(["run", str(EXAMPLES / "softmax.py"), "--device", "cpu", "--only", "stable"]) == 0
    assert main(["run", str(EXAMPLES / "softmax.py"), "--device", "cpu", "--only", "naive"]) == 1


KERNEL_FILE = """
import torch
from kassay import T, verify

def reference(x):
    return torch.relu(x)

@verify(reference=reference, inputs=[T("N")], dtypes=[torch.float32]{options})
def fp32_only(x):
    return torch.relu(x)
"""


def _kernel_file(tmp_path, options=""):
    p = tmp_path / "kernels.py"
    p.write_text(KERNEL_FILE.replace("{options}", options))
    return str(p)


def test_cli_run_takes_options_from_the_decorator(tmp_path, capsys):
    """@verify(grad=True, ...) used to end in "kassay crashed": the option was passed to check() twice."""
    import json

    from kassay.cli import main

    f = _kernel_file(tmp_path, ", grad=True, budget=6, seed=3, name='mine'")
    assert main(["run", f, "--device", "cpu", "--json"]) == 0
    (r,) = json.loads(capsys.readouterr().out)
    assert r["name"] == "mine"
    assert any(c["kind"].startswith("grad/") for c in r["results"])
    own = len(r["results"])
    assert main(["run", f, "--device", "cpu", "--json", "--budget", "100"]) == 0  # a flag that is given wins
    assert len(json.loads(capsys.readouterr().out)[0]["results"]) > own


def test_cli_dtypes_filter_does_not_fail_a_correct_kernel(tmp_path, capsys):
    """A float32-only kernel under --dtypes float16 was reported as "FAIL (0/0 cases passed)"."""
    from kassay.cli import main

    f = _kernel_file(tmp_path)
    assert main(["run", f, "--device", "cpu", "--dtypes", "float16"]) == 2  # nothing was checked: not a pass either
    out = capsys.readouterr()
    assert "FAIL" not in out.out + out.err
    assert "SKIP" in out.err and "fp32_only" in out.err
    both = [f, str(EXAMPLES / "softmax.py")]
    assert main(["run", *both, "--device", "cpu", "--dtypes", "float16", "--only", "stable"]) == 0
    assert main(["run", *both, "--device", "cpu", "--dtypes", "float16"]) == 1  # softmax_naive is still caught
    assert "1/2 kernels passed, 1 skipped" in capsys.readouterr().out


def test_a_kernel_with_no_case_judged_is_not_called_a_failure():
    def reference(x):
        raise RuntimeError("not supported on this device")

    r = check(torch.relu, reference, [T("N")], device="cpu", budget=4)
    assert not r.passed  # nobody checked it, so a gate must not let it through
    assert r.summary().startswith("NOT JUDGED") and "FAIL" not in r.summary()
    with pytest.raises(AssertionError, match="NOT JUDGED"):
        assert_correct(torch.relu, reference, [T("N")], device="cpu", budget=4)


def test_strided_inputs_survive_device_move():
    from kassay.check import _move

    a = torch.randn(4, 8)[:, ::2]
    b = _move(a, "meta")
    assert b.stride() == a.stride() and not b.is_contiguous()


class _BadBackward(torch.autograd.Function):
    """Correct forward, wrong backward: forgets the derivative of the rsqrt term."""

    @staticmethod
    def forward(ctx, x, w, eps):
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(xf, w, rstd)
        return (xf * rstd * w.float()).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        xf, w, rstd = ctx.saved_tensors
        dyf = dy.float()
        dx = dyf * w.float() * rstd
        dw = (dyf * xf * rstd).sum(0)
        return dx.to(dy.dtype), dw.to(w.dtype), None


def test_grad_correct_passes(rms):
    r = run(rms, rms.rmsnorm_correct, grad=True, dtypes=[torch.float32])
    assert r.passed and any(x.kind.startswith("grad/") for x in r.results), r.summary()


def test_grad_bug_caught(rms):
    r = run(rms, lambda x, w, eps=1e-6: _BadBackward.apply(x, w, eps), grad=True, dtypes=[torch.float32])
    assert not r.passed
    assert all(f.kind.startswith("grad/") for f in r.failures), r.summary()


def test_size_one_strided_tensor_byte_compare():
    """Regression: a (1,)-shaped tensor with stride 2 is 'contiguous' but cannot be byte-viewed."""
    from kassay.check import _bitwise_equal, _mutated

    a = torch.randn(2)[::2]
    assert a.is_contiguous() and a.stride() == (2,)
    assert not _mutated([a.clone()], [a])
    assert _bitwise_equal(a, a.clone())


def test_size_one_strided_inputs_end_to_end(rms):
    r = run(rms, rms.rmsnorm_correct, dims={"B": [1], "N": [1]}, dtypes=[torch.float32])
    assert r.passed, r.summary()


# Regression (T4, Liger layer_norm, findings/liger-layer_norm-grad-n1.md): when the true output is
# exactly 0, the float64 golden is rounding noise and normwise error divides by that noise.
def test_exact_zero_output_with_noisy_golden_is_not_a_failure():
    gold = torch.full((64, 1), 4.5e-13, dtype=torch.float64)  # float64 noise around an exact 0
    ref = torch.zeros(64, 1)  # the trusted implementation happened to return exactly 0
    cand = torch.full((64, 1), 1.2e-4)  # ordinary fp32 noise from a correct implementation
    nudged = torch.full((64, 1), -3.1e-13, dtype=torch.float64)  # noise again, but different noise
    cmp = compare_outputs(cand, ref, gold, perturbed_gold=lambda: nudged)
    assert cmp.ok, cmp.reason
    assert cmp.not_judged == [0]


def test_broken_reference_with_meaningful_golden_is_still_judged():
    # The reference overflows (own error 1) but the golden is stable: a wildly wrong candidate must fail.
    gold = torch.ones(8, dtype=torch.float64)
    ref = torch.zeros(8)
    cand = torch.full((8,), 3.7e13)
    cmp = compare_outputs(cand, ref, gold, perturbed_gold=lambda: gold * (1 + 1e-10))
    assert not cmp.ok and not cmp.not_judged


def test_eps_outside_sqrt_large_magnitude_still_caught(rms):
    r = run(rms, rms.rmsnorm_eps_outside_sqrt, dtypes=[torch.float32])
    assert any(f.kind == "large_magnitude" for f in r.failures), r.summary()


def test_not_judged_does_not_hide_well_conditioned_outputs():
    # Output 0 has no correct digits in the reference; output 1 is ordinary and wrong.
    gold = (torch.full((4,), 1e-13, dtype=torch.float64), torch.ones(4, dtype=torch.float64))
    ref = (torch.zeros(4), torch.ones(4))
    cand = (torch.full((4,), 1e-4), torch.full((4,), 1.5))
    nudged = (torch.full((4,), -2e-13, dtype=torch.float64), torch.ones(4, dtype=torch.float64))
    cmp = compare_outputs(cand, ref, gold, perturbed_gold=lambda: nudged)
    assert not cmp.ok and "output[1]" in cmp.reason


def test_not_judged_is_reported_in_summary():
    from kassay.check import CaseResult, Report

    r = Report("k", "cpu", [CaseResult("c", "random", "float32", True, not_judged=[0])])
    assert r.passed
    assert "not judged: 1 cases" in r.summary()


def _layer_norm_ref(x, w, b, eps):
    from kassay import upcast

    return torch.nn.functional.layer_norm(upcast(x), (x.shape[-1],), upcast(w), upcast(b), eps).to(x.dtype)


def _layer_norm_by_hand(x, w, b, eps):
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    var = (xf - mu).pow(2).mean(-1, keepdim=True)
    return ((xf - mu) * torch.rsqrt(var + eps) * w.float() + b.float()).to(x.dtype)


LN_N1 = dict(
    inputs=[T("B", "N"), T("N"), T("N")],
    kwargs={"eps": 1e-6},
    dims={"B": [3, 64, 4097], "N": [1]},
    device="cpu",
    grad=True,
)


def test_layer_norm_grad_n1_correct_passes():
    r = check(_layer_norm_by_hand, _layer_norm_ref, dtypes=[torch.float32, torch.float16], budget=32, **LN_N1)
    assert r.passed, r.summary()


class _LayerNormFp32NoiseDx(torch.autograd.Function):
    """Correct LayerNorm whose dx carries fp32-level rounding noise, like Liger's on a T4 at N=1."""

    @staticmethod
    def forward(ctx, x, w, b, eps):
        ctx.save_for_backward(x, w, b)
        ctx.eps = eps
        return _layer_norm_by_hand(x, w, b, eps)

    @staticmethod
    def backward(ctx, dy):
        x, w, b = ctx.saved_tensors
        with torch.enable_grad():
            xs = [t.detach().requires_grad_(True) for t in (x, w, b)]
            dx, dw, db = torch.autograd.grad(_layer_norm_by_hand(*xs, ctx.eps), xs, dy)
            # Rounding noise of the same algorithm in float64, scaled up to fp32's epsilon: zero where
            # float64 is exactly zero, ~1e-4 where it is noise around an exact 0.
            x64 = [t.detach().double().requires_grad_(True) for t in (x, w, b)]
            out64 = torch.nn.functional.layer_norm(x64[0], (x.shape[-1],), x64[1], x64[2], ctx.eps)
            (dx64,) = torch.autograd.grad(out64, x64[:1], dy.double())
        eps32 = torch.finfo(torch.float32).eps
        noise = dx64 * (eps32 / torch.finfo(torch.float64).eps)
        bound = eps32 * ctx.eps**-0.5 * dy.double().abs()  # fp32 noise can't exceed eps * rstd * |dy|
        noise = torch.maximum(torch.minimum(noise, bound), -bound)
        return (dx.double() + noise).to(dx.dtype), dw, db, None


def _layer_norm_lucky_ref(x, w, b, eps):
    # Computes in float64 internally, so its dx at N=1 is float64 noise, i.e. "exactly 0" at fp32 scale,
    # like PyTorch's CUDA kernel on the T4.
    return torch.nn.functional.layer_norm(x.double(), (x.shape[-1],), w.double(), b.double(), eps).to(x.dtype)


def test_layer_norm_grad_n1_noise_vs_lucky_reference_passes():
    def cand(x, w, b, eps):
        return _LayerNormFp32NoiseDx.apply(x, w, b, eps)

    r = check(cand, _layer_norm_lucky_ref, dtypes=[torch.float32], budget=16, name="ln_n1", **LN_N1)
    assert r.passed, r.summary()
    assert any(c.not_judged for c in r.results)


# Known-good suite, 2026-11-30: on badly conditioned outputs (RMSNorm/LayerNorm dx at N=1, 2) the
# reference's error is one noisy sample; 1-ulp neighbours of the inputs show it can be 7x larger.
def _nb(ref_val, gold_val):
    return (torch.full((8,), ref_val), torch.full((8,), gold_val, dtype=torch.float64))


def test_lucky_reference_is_judged_against_neighbours():
    gold = torch.ones(8, dtype=torch.float64)
    ref = torch.full((8,), 1 + 0.00133)  # reference error 0.00133 on this exact input
    cand = torch.full((8,), 1 + 0.0056)  # 4.2x the reference: fails the plain rule
    assert not compare_outputs(cand, ref, gold).ok
    # Nearby, the reference's error reaches 0.00906 (~76000 fp32 ulps): its 0.00133 here was luck.
    nbs = [_nb(1.001 * (1 + 0.00906), 1.001), _nb(0.999, 0.999)]
    cmp = compare_outputs(cand, ref, gold, neighbours=lambda: nbs)
    assert cmp.ok, cmp.reason
    assert cmp.widened == [0]


def test_neighbours_do_not_widen_well_conditioned_cases():
    gold = torch.ones(8, dtype=torch.float64)
    ref = torch.full((8,), 1 + 1e-4)
    cand = torch.full((8,), 1 + 5e-4)  # 5x the reference
    # Nearby, the reference stays within a few ulps: no reason to doubt its error here.
    nbs = [_nb((1 + 1.2e-7) * (1 + 2.4e-7), 1 + 1.2e-7)]
    cmp = compare_outputs(cand, ref, gold, neighbours=lambda: nbs)
    assert not cmp.ok and not cmp.widened


# Known-good suite, 2026-11-30: RMSNorm dx at N=1 in fp16 is ~3e-6, subnormal in fp16, where one
# step is ~2% of the value. A 1-step difference from the reference must not fail.
def test_subnormal_output_one_step_apart_passes():
    gold = torch.tensor([-3.1621342770349337e-06], dtype=torch.float64)
    ref = torch.tensor([-3.159046173095703e-06], dtype=torch.float16)
    cand = torch.tensor([-3.0994415283203125e-06], dtype=torch.float16)  # one fp16 subnormal step from ref
    cmp = compare_outputs(cand, ref, gold)
    assert cmp.ok, cmp.reason


def test_subnormal_output_several_steps_off_fails():
    gold = torch.tensor([-3.1621342770349337e-06], dtype=torch.float64)
    ref = torch.tensor([-3.159046173095703e-06], dtype=torch.float16)
    cand = torch.tensor([-3.4e-06], dtype=torch.float16)  # ~4 steps off
    assert not compare_outputs(cand, ref, gold).ok


# Regression (T4 rerun 2026-11-30, Liger layer_norm (3, 1), seed 0): the float64 golden dx is
# [0, -2**-45, 0], a single rounding step that a 1e-10 nudge leaves bit-for-bit unchanged.
# A meaningful golden always moves a little; one that doesn't move at all is noise too.
def test_golden_noise_that_ignores_the_nudge_is_not_judged():
    gold = torch.tensor([[0.0], [-(2.0**-45)], [0.0]], dtype=torch.float64)
    ref = torch.zeros(3, 1)  # PyTorch on CUDA returned exactly 0 (reference error 1)
    cand = torch.tensor([[0.0], [-5e-5], [0.0]])  # fp32 noise, error 1.8e9 relative to the golden
    cmp = compare_outputs(cand, ref, gold, perturbed_gold=lambda: gold.clone())
    assert cmp.ok, cmp.reason
    assert cmp.not_judged == [0]


# Known-good suite (open since 2026-11-30): compiled LayerNorm on large_magnitude cases (x, w ~ 3.7e19).
# The variance overflows fp32 in every implementation. PyTorch's reference then returns b (rstd = 0, no
# correct digits, error 1.57 at (1, 3)); torch.compile's kernel returns NaN. Both lost the answer; failing
# the one that says so would be a false positive.
_LN_BIG_GOLD = torch.tensor([4.044746761291149e19, 3.04703789611094e19, 3.694623034532298e19], dtype=torch.float64)
_LN_BIG_REF = torch.tensor([1.488087173418084e19, 3.091771281920072e19, -2.6535919288978506e19])  # = b


def test_nan_where_reference_has_no_correct_digits_is_not_judged():
    cand = torch.full((3,), float("nan"))
    cmp = compare_outputs(cand, _LN_BIG_REF, _LN_BIG_GOLD)
    assert cmp.ok, cmp.reason
    assert cmp.not_judged == [0]


def test_nan_where_reference_is_accurate_still_fails():
    # The reference is garbage on element 2 only; the candidate's NaN sits on element 0, where it is right.
    gold = _LN_BIG_GOLD
    ref = torch.tensor([gold[0].item(), gold[1].item(), -2.6535919288978506e19])
    cand = torch.tensor([float("nan"), gold[1].item(), gold[2].item()])
    cmp = compare_outputs(cand, ref, gold)
    assert not cmp.ok and "NaN/inf" in cmp.reason


def test_finite_elements_next_to_excused_nan_are_still_judged():
    gold = torch.cat([_LN_BIG_GOLD, torch.ones(3, dtype=torch.float64) * 4e19])
    ref = torch.cat([_LN_BIG_REF, torch.full((3,), 4e19)])
    cand = torch.cat([torch.full((3,), float("nan")), torch.full((3,), 9e19)])  # NaN excused, the rest wrong
    cmp = compare_outputs(cand, ref, gold)
    assert not cmp.ok and "error" in cmp.reason


def _layer_norm_welford(x, w, b, eps):
    # Welford's mean/variance, combined one element at a time starting from an empty accumulator, as
    # Inductor's CPU LayerNorm does. The first combine is delta^2 * 0 / 1; at x ~ 3.7e19, delta^2 is inf
    # and that term is NaN, where PyTorch's two-pass variance is inf and its output collapses to b.
    xf = x.float()
    zero = torch.zeros(xf.shape[:-1] + (1,), dtype=xf.dtype)
    count, mean, m2 = zero, zero, zero
    for k in range(xf.shape[-1]):
        xk = xf[..., k : k + 1]
        delta = xk - mean
        mean = mean + delta / (count + 1)
        m2 = m2 + delta * delta * (count / (count + 1))
        count = count + 1
    return ((xf - mean) * torch.rsqrt(m2 / count + eps) * w.float() + b.float()).to(x.dtype)


def test_layer_norm_nan_on_overflow_passes():
    r = check(
        _layer_norm_welford,
        _layer_norm_ref,
        [T("B", "N"), T("N"), T("N")],
        kwargs={"eps": 1e-6},
        dims={"B": [1, 3, 64], "N": [1, 3, 127]},
        device="cpu",
        dtypes=[torch.float32, torch.bfloat16],
        name="ln_welford",
    )
    assert r.passed, r.summary()
    assert any(c.kind == "large_magnitude" and c.not_judged for c in r.results)


def test_inf_where_answer_underflows_still_fails():
    # Planted rmsnorm_eps_outside_sqrt on tiny_magnitude (x, w ~ 1.9e-37): the true output (~4e-71)
    # underflows fp32, so the reference's 0 is the correctly rounded answer even though its error against
    # the float64 golden is 1. x^2 underflows too, rsqrt(0) = inf, and the bug returns inf. Not excused.
    gold = torch.full((4,), 3.6e-71, dtype=torch.float64)
    ref = torch.zeros(4)
    cand = torch.full((4,), float("inf"))
    cmp = compare_outputs(cand, ref, gold)
    assert not cmp.ok and "NaN/inf" in cmp.reason


def test_eps_outside_sqrt_tiny_magnitude_forward_still_caught(rms):
    r = run(rms, rms.rmsnorm_eps_outside_sqrt, dtypes=[torch.float32])
    assert any(f.kind == "tiny_magnitude" for f in r.failures), r.summary()


# Known-good suite, 2026-12-05: compiled RMSNorm dx on large_magnitude (1025, 3), seeds 6-7. On rows where
# x^2 overflows fp32, PyTorch's dx is 0 where the answer is O(1), and the compiled kernel's is NaN: both lost
# those rows. But they are only 0.11 of the output's size, so measuring against the whole output's size
# missed it. The loss is measured against the size of the NaN elements themselves.
def test_nan_on_rows_both_lost_next_to_larger_rows_is_not_judged():
    gold = torch.tensor([[11.3, -4.0, 2.0], [-1.162, 0.236, -0.069]], dtype=torch.float64)
    ref = torch.tensor([[11.3, -4.0, 2.0], [0.0, 0.0, 0.0]])  # row 1 overflowed: dx = 0
    cand = torch.tensor([[11.3, -4.0, 2.0], [float("nan")] * 3])
    cmp = compare_outputs(cand, ref, gold)
    assert cmp.ok, cmp.reason
    assert cmp.not_judged == [0]


def test_nan_on_cancellation_element_still_fails():
    # The reference is 50% off on a tiny element, as cancellation makes every correct implementation, but
    # that is rounding at the output's scale, not a lost answer. A NaN there is a bug.
    gold = torch.tensor([10.0, 1e-6], dtype=torch.float64)
    ref = torch.tensor([10.0, 1.5e-6])
    cand = torch.tensor([10.0, float("nan")])
    cmp = compare_outputs(cand, ref, gold)
    assert not cmp.ok and "NaN/inf" in cmp.reason


# RMSNorm dx on large inputs, bf16 (16, 2), seed 38: both kernels overflowed on a row worth 0.19 of the output.
def test_nan_on_a_row_both_lost_in_bf16_is_not_judged():
    gold = torch.tensor([[0.1359, -0.2105], [-0.0191, 0.0396]], dtype=torch.float64)
    ref = torch.tensor([[0.1359, -0.2105], [0.0, 0.0]], dtype=torch.bfloat16)
    cand = torch.tensor([[0.1359, -0.2105], [float("nan")] * 2], dtype=torch.bfloat16)
    cmp = compare_outputs(cand, ref, gold)
    assert cmp.ok and cmp.not_judged == [0], cmp.reason
    # Off by one bf16 step of the output's size on a small element: rounding, not a lost answer.
    gold = torch.tensor([1.0, 0.0078125], dtype=torch.float64)
    ref = torch.tensor([1.0, 0.015625], dtype=torch.bfloat16)
    cand = torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)
    assert not compare_outputs(cand, ref, gold).ok


def test_bench_gives_every_call_new_values_and_the_reference_the_same_sequence():
    # A cache keyed on the input objects, or on a fingerprint of the values, must miss every timed call.
    from kassay.check import BENCH_PILOT_CALLS, BENCH_WARMUP, bench_cases
    from kassay.fuzz import generate_cases
    from kassay.spec import Problem

    seen = {"candidate": [], "reference": []}
    objects = set()

    def watch(who):
        def fn(x, w):
            seen[who].append((tuple(x[0, :4].tolist()), tuple(w[:4].tolist())))
            objects.add(id(x))
            return x * w

        return fn

    problem = Problem(lambda x, w: x * w, [T("M", "N"), T("N")], dtypes=[torch.float32], dims={"M": [8], "N": [4097]})
    cases = generate_cases(problem, budget=8, seed=0)
    out = bench_cases(watch("candidate"), watch("reference"), cases, [torch.float32], {}, "cpu", seed=1)
    assert len(out) == 1
    calls = BENCH_WARMUP + out[0].reps
    # The first few calls size the timing loop (check.bench_reps) on the case's own values.
    timed = {who: v[BENCH_PILOT_CALLS:] for who, v in seen.items()}
    assert timed["candidate"] == timed["reference"] and len(timed["candidate"]) == calls
    assert len(set(timed["candidate"])) == calls, "some timed calls saw values an earlier call saw"
    assert len(objects) == 1, "the timing loop should reuse its input tensors, refilled in place"


def test_bench_audit_sees_the_values_of_the_call_it_checks():
    from kassay.check import AUDITED_CALLS, bench_cases
    from kassay.fuzz import generate_cases
    from kassay.spec import Problem

    problem = Problem(lambda x: x * 3, [T("N")], dtypes=[torch.float32], dims={"N": [1025]})
    cases = generate_cases(problem, budget=8, seed=0)
    checked = []
    bench_cases(
        lambda x: x * 3, problem.reference, cases, [torch.float32], {}, "cpu", seed=2, audit=lambda c, o: checked.append((c, o.clone()))
    )
    assert len(checked) == AUDITED_CALLS
    for case, o in checked:
        assert case.kind == "timed" and torch.equal(o, case.args[0] * 3)


def test_off_pool_cases_avoid_the_public_pool_and_keep_declared_dims():
    from kassay.fuzz import OFF_POOL_KINDS, off_pool_cases
    from kassay.spec import DEFAULT_SIZE_POOL, Problem

    problem = Problem(lambda x, w: x * w, [T("M", "N"), T("N")], dtypes=[torch.float32, torch.float16], dims={"M": [4, 8]})
    cases = off_pool_cases(problem, seed=7)
    assert len(cases) == 2 * len(OFF_POOL_KINDS)
    assert {c.kind for c in cases} == set(OFF_POOL_KINDS)
    for c in cases:
        assert c.dims["N"] not in DEFAULT_SIZE_POOL, c.dims  # no pool of its own: off the public one
        assert c.dims["M"] in (4, 8), c.dims  # declared: the problem's contract
        assert tuple(c.args[0].shape) == (c.dims["M"], c.dims["N"])
    again = off_pool_cases(problem, seed=7)
    assert [c.dims for c in again] == [c.dims for c in cases]
    assert all(torch.equal(a.nan_to_num(), b.nan_to_num()) for c, d in zip(cases, again) for a, b in zip(c.args, d.args))
    assert [c.dims for c in off_pool_cases(problem, seed=8)] != [c.dims for c in cases]


def test_no_off_pool_cases_when_every_dim_is_declared():
    from kassay.fuzz import off_pool_cases
    from kassay.spec import Problem

    problem = Problem(lambda x: x, [T("N")], dtypes=[torch.float32], dims={"N": [16, 32]})
    assert off_pool_cases(problem, seed=0) == []


def test_output_on_another_device_fails():
    r = torch.randn(4, 8)
    c = torch.empty(4, 8, device="meta")  # stands in for a CPU tensor returned on MPS/CUDA
    cmp = compare_outputs(c, r, r.double(), 2.0)
    assert not cmp.ok and "device" in cmp.reason, cmp.reason


def test_error_is_the_same_with_and_without_a_mask():
    """The comparison skips the masked copies when every element is finite (they ran a machine out of
    memory on 2 GB outputs). Same numbers either way."""
    from kassay.compare import _normalized_error

    gen = torch.Generator().manual_seed(0)
    gold = torch.randn(40, 50, generator=gen, dtype=torch.float64)
    for shift in (0.0, 5.0, -5.0):
        g = gold + shift
        out = g + 1e-5 * torch.randn(40, 50, generator=gen, dtype=torch.float64)
        want = ((out - g).abs().max() / g.abs().max()).item()
        assert _normalized_error(out, g, torch.ones_like(g, dtype=torch.bool), torch.float32) == want
        part = torch.rand(40, 50, generator=gen) < 0.5
        out[~part] = float("nan")
        want = ((out - g)[part].abs().max() / g[part].abs().max()).item()
        assert _normalized_error(out, g, part, torch.float32) == want
    zero = torch.zeros(3, dtype=torch.float64)
    every = torch.ones(3, dtype=torch.bool)
    assert _normalized_error(zero - 2, zero, every, torch.float32) == 2.0
    assert _normalized_error(zero, zero, ~every, torch.float32) == 0.0


def test_comparing_finite_outputs_makes_one_full_size_temporary():
    from torch.profiler import ProfilerActivity, profile

    from kassay.compare import _normalized_error

    n = 1 << 20
    g = torch.ones(n, dtype=torch.float64)
    mask = torch.ones(n, dtype=torch.bool)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        _normalized_error(g + 0, g, mask, torch.float32)
    allocated = sum(e.cpu_memory_usage for e in prof.events() if e.cpu_memory_usage > 0 and e.cpu_parent is None)
    assert allocated <= 2.2 * n * 8, allocated / n / 8  # g + 0 and the difference


def test_neighbours_are_worked_out_one_at_a_time():
    """8 neighbours of a 2 GB answer, held together, are 16 GB for the golden answers alone."""
    import weakref

    gold = torch.tensor([1.0, 2.0], dtype=torch.float64)
    seen, most = [], [0]

    def neighbours():
        for _ in range(8):
            g = gold.clone()
            seen.append(weakref.ref(g))
            most[0] = max(most[0], sum(r() is not None for r in seen))
            yield (g.float() + 0.01, g)
            del g

    cmp = compare_outputs((gold + 0.02).float(), gold.float(), gold, neighbours=neighbours)
    assert cmp.ok and cmp.widened == [0], cmp.reason
    assert len(seen) == 8 and most[0] <= 2, most


def _big_float_tensors(n: int, skip=()) -> int:
    """Float tensors of n elements alive now, counted by storage, without those in skip."""
    import gc

    known = {t.untyped_storage()._cdata for t in skip}
    alive = [o for o in gc.get_objects() if type(o) is torch.Tensor and o.numel() == n and o.is_floating_point()]
    return len({t.untyped_storage()._cdata for t in alive} - known)


def test_comparison_drops_its_copies_before_rerunning_the_reference():
    """Sakana level 2 task 3: the reference needs 16 GB in float64, and kassay held 3.5 GB of copies
    of its own meanwhile. That took a 31 GB machine down."""
    n = 10_007
    gold = torch.linspace(1.0, 2.0, n, dtype=torch.float64)
    ref, cand = gold.float(), (gold + 0.05).float()
    held = []

    def neighbours():
        held.append(_big_float_tensors(n, skip=(gold, ref, cand)))
        yield gold.float(), gold

    assert not compare_outputs(cand, ref, gold, neighbours=neighbours).ok
    assert held == [0]


def test_nearby_inputs_hold_one_copy_of_the_input_each():
    """The steps that make a neighbour (random steps, both next floats) are gone once it is made."""
    from kassay.check import _ulp_neighbours

    n = 10_009
    x = torch.linspace(1.0, 2.0, n)
    for nb in _ulp_neighbours([x, 3], seed=0, n=2):
        moved = (nb[0] != x).float().mean().item()
        assert nb[1] == 3 and 0.5 < moved < 0.8  # two of three elements move, by one ulp
        assert _big_float_tensors(n, skip=(x, nb[0])) == 0


def test_wrong_shape_says_whether_the_values_are_right():
    gold = torch.arange(1.0, 5.0, dtype=torch.float64)
    ref = gold.float()
    right = compare_outputs(ref.reshape(4, 1), ref, gold)
    assert not right.ok and right.reason == "shape (4, 1) != reference (4,); reshaped, its error is 0"
    wrong = compare_outputs((ref + 1).reshape(4, 1), ref, gold)
    assert not wrong.ok and wrong.reason.endswith("reshaped, its error is 0.25")
    assert compare_outputs(ref[:3], ref, gold).reason == "shape (3,) != reference (4,)"


def test_reference_outputs_wait_on_the_cpu_and_the_device_is_still_checked():
    ref, gold = torch.ones(3), torch.ones(3, dtype=torch.float64)
    ok = compare_outputs(torch.ones(3), ref, gold, ref_devices=[torch.device("cpu")])
    off = compare_outputs(torch.ones(3), ref, gold, ref_devices=[torch.device("cuda:0")])
    assert ok.ok and not off.ok and "on device cpu, reference returns cuda:0" in off.reason


def test_a_kernel_that_writes_over_the_reference_output_cannot_pass():
    """Out-of-bounds writes can land in the reference's output, next to the kernel's own on a GPU. The
    reference then looks inaccurate, and the allowed error is a multiple of the reference's."""
    from kassay.check import _run_case
    from kassay.fuzz import Case

    outs = []

    def reference(x):
        outs.append(x * 2)
        return outs[-1]

    def stray(x):
        with torch.no_grad():
            outs[-1].fill_(100.0)
        return x * 5

    case = Case("random", torch.float32, {}, [torch.linspace(1.0, 2.0, 64)])
    r = _run_case(stray, reference, case, {}, "cpu", 4.0)
    assert not r.passed and "error 1.5 > allowed 1e-05" in r.reason, r.reason


def test_the_reference_output_is_still_held_when_the_kernel_runs():
    """Freed first, its memory is the block torch.empty() gives the kernel, with the right answer in it:
    one that writes nothing (Sakana's L2:12290 writes 2,048 of 65,536 values) would pass."""
    import weakref

    from kassay.check import _run_case
    from kassay.fuzz import Case

    refs, alive = [], []

    def reference(x):
        out = x * 2
        refs.append(weakref.ref(out))
        return out

    def kernel(x):
        alive.append(refs[-1]() is not None)
        return x * 2

    r = _run_case(kernel, reference, Case("random", torch.float32, {}, [torch.linspace(1.0, 2.0, 64)]), {}, "cpu", 4.0)
    assert r.passed and alive == [True], (r.reason, alive)


@pytest.mark.skipif(DEVICE == "cpu", reason="needs a caching GPU allocator")
def test_a_kernel_that_writes_nothing_is_not_handed_the_reference_answer():
    def reference(x):
        return torch.tanh(x) * 2 + 1

    def written(x):
        out = torch.empty_like(x)
        return out.copy_(reference(x))

    def unwritten(x):
        return torch.empty_like(x)

    kw = dict(dtypes=[torch.float32], device=DEVICE, budget=16, shrink_failures=False)
    r = check(unwritten, reference, [T("B", "D")], **kw)
    # The answer for zeros is one constant, which old memory can hold by chance.
    assert [c.case for c in r.results if c.passed and c.kind != "zeros"] == []
    assert check(written, reference, [T("B", "D")], **kw).passed


def test_timed_output_wrong_is_not_said_of_a_kernel_that_fails_untimed_too():
    """Wrong only while timed is the proof. A kernel that has failed its ordinary cases is broken, even if
    the reruns come out right (a race does that)."""
    from kassay.cheats import TimedAudit
    from kassay.fuzz import Case

    def audit():
        a = TimedAudit(lambda x: x * 2, {}, "cpu", 0)
        for k in range(4):
            x = torch.linspace(1.0, 2.0, 64) + k
            a(Case("timed", torch.float32, {}, [x]), x * 3)
        return a

    wrong, found, _ = audit().conclude(lambda x: x * 2)
    assert len(wrong) == 4 and [f["kind"] for f in found] == ["timed_output_wrong"]
    wrong, found, _ = audit().conclude(lambda x: x * 2, failed=True)
    assert len(wrong) == 4 and found == []


# RMSNorm dx at N=1 is what is left of 1 - x^2 / (x^2 + eps): the digits are lost in fp32, inside the
# kernel, so in fp16/bf16 the loss is a few ulps of the output, far below 32 (docs/tolerance.md, 2026-12-29).
def _rmsnorm_reference(x, w, eps=1e-6):
    xf = upcast(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)


def test_rmsnorm_division_form_gradient_at_n1():
    def divides(x, w, eps=1e-6):
        xf = x.float()
        return (w.float() * (xf / torch.sqrt(xf.square().mean(-1, keepdim=True) + eps))).to(x.dtype)

    r = check(divides, _rmsnorm_reference, [T("B", "N"), T("N")], device="cpu", grad=True, seed=2)
    assert r.passed, r.summary()
    assert any(c.widened for c in r.results)


def test_rmsnorm_casting_twice_still_loses_the_gradient_at_n1():
    # Autograd adds the two halves of dx in the input's dtype, where they cancel: a real loss.
    def casts_twice(x, w, eps=1e-6):
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)

    r = check(casts_twice, _rmsnorm_reference, [T("B", "N"), T("N")], device="cpu", grad=True, seed=2, shrink_failures=False)
    assert any(f.kind.startswith("grad/") and f.dims["N"] == 1 for f in r.failures), r.summary()


@pytest.mark.parametrize("dtype,lost,kept", [(torch.float16, 0.00263, 0.0015), (torch.bfloat16, 0.03, 0.012)])
def test_lucky_reference_in_half_precision(dtype, lost, kept):
    gold = torch.ones(8, dtype=torch.float64)
    ref = torch.ones(8, dtype=dtype)
    cand = torch.full((8,), 1 + 2 * lost, dtype=dtype)
    nb = lambda err: lambda: [(torch.ones(8, dtype=dtype), torch.full((8,), 1 / (1 + err), dtype=torch.float64))]  # noqa: E731
    assert not compare_outputs(cand, ref, gold).ok
    cmp = compare_outputs(cand, ref, gold, neighbours=nb(lost))
    assert cmp.ok and cmp.widened == [0], cmp.reason
    # Nearby errors below the dtype's floor are ordinary rounding: the case is judged as it stands.
    cmp = compare_outputs(cand, ref, gold, neighbours=nb(kept))
    assert not cmp.ok and not cmp.widened
