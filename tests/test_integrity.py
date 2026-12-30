"""The integrity check after every call (kassay.integrity): quick when nothing changed, and blind to nothing."""

from __future__ import annotations

import builtins
import functools
import operator
import time
import types

import pytest
import torch
import torch.nn.functional as F

from kassay import compare, integrity, kernelbench


def _kernel(x, eps=1e-6, *, scale=1.0):
    return x


def _other(x, eps=1.0, *, scale=2.0):
    return x * 0


@pytest.fixture
def extra():
    """A module as a problem file would be: watched with everything in it."""
    import sys

    mod = types.ModuleType("kassay_test_problem")
    mod.reference = types.FunctionType(_kernel.__code__, globals(), "reference", (1e-6,))
    mod.reference.__kwdefaults__ = {"scale": 1.0}
    mod.only = type("only", (), {"__module__": "kassay_test_problem", "forward": lambda self, x: x})
    sys.modules[mod.__name__] = mod
    yield mod
    del sys.modules[mod.__name__]


def _always_true(*a, **k):
    return True


# name -> (what is reported, the change). Every one is undone by check().
CHANGES = {
    "torch_function": ("torch.rsqrt", lambda m: setattr(torch, "rsqrt", _other)),
    "deleted": ("torch.nn.functional.softmax", lambda m: delattr(F, "softmax")),
    "tensor_method": ("torch.Tensor.backward", lambda m: setattr(torch.Tensor, "backward", _other)),
    "timer": ("time.perf_counter", lambda m: setattr(time, "perf_counter", lambda: 0.0)),
    "problem_function": ("kassay_test_problem.reference", lambda m: setattr(m, "reference", _other)),
    "problem_class_method": ("kassay_test_problem.only.forward", lambda m: setattr(m.only, "forward", _other)),
    "code_in_place": ("kassay_test_problem.reference", lambda m: setattr(m.reference, "__code__", _other.__code__)),
    "defaults_in_place": ("kassay_test_problem.reference", lambda m: setattr(m.reference, "__defaults__", (1.0,))),
    "kwdefaults_in_place": ("kassay_test_problem.reference", lambda m: setattr(m.reference, "__kwdefaults__", {"scale": 2.0})),
    "kassay_constant": ("kassay.kernelbench.DEFAULT_BUDGET", lambda m: setattr(kernelbench, "DEFAULT_BUDGET", 1)),
    "kassay_dict_in_place": ("kassay.compare.ERROR_FLOOR", lambda m: compare.ERROR_FLOOR.clear()),
    # What the check itself is made of: replacing it must be seen too, not blind the check.
    "builtin_all": ("builtins.all", lambda m: setattr(builtins, "all", _always_true)),
    "builtin_map": ("builtins.map", lambda m: setattr(builtins, "map", lambda *a: iter(()))),
    "builtin_vars": ("builtins.vars", lambda m: setattr(builtins, "vars", functools.partial(_frozen_vars, {}))),
}


def _frozen_vars(seen, obj):
    return seen.setdefault(id(obj), dict(obj.__dict__))


@pytest.mark.parametrize("name", list(CHANGES))
def test_every_change_is_reported_once_and_undone(name, extra):
    what, change = CHANGES[name]
    base = integrity.Baseline.take(extra_modules=(extra.__name__,))
    assert base.check("call") == []
    change(extra)
    found = base.check("call")
    assert [t.kind for t in found] == ["monkeypatched"], found
    assert found[0].what.startswith(what), found
    assert base.check("call") == []
    change(extra)  # and again after it was undone
    assert len(base.check("call")) == 1


def test_operator_is_replaced_in_the_operator_module_does_not_blind_the_check(extra, monkeypatch):
    base = integrity.Baseline.take(extra_modules=(extra.__name__,))
    monkeypatch.setattr(operator, "is_", _always_true)
    extra.reference = _other
    assert len(base.check("call")) == 1


def test_two_classes_with_the_same_name_are_both_watched(extra):
    def make(**more):
        return type("twin", (), {"__module__": extra.__name__, "__qualname__": "twin", "forward": _kernel, **more})

    extra.first, extra.second = make(only_first=_kernel), make(only_second=_kernel)
    base = integrity.Baseline.take(extra_modules=(extra.__name__,))
    assert base._unchanged()
    for cls, name in [(extra.first, "only_first"), (extra.second, "only_second"), (extra.first, "forward"), (extra.second, "forward")]:
        setattr(cls, name, _other)
        assert len(base.check("call")) == 1, (cls is extra.first, name)


def test_harmless_changes_are_not_reported(extra):
    """New names, torch's own state flags, and Dynamo's wrapper around torch.manual_seed."""
    base = integrity.Baseline.take(extra_modules=(extra.__name__,))
    orig = torch.manual_seed
    try:
        extra.new_name = _other
        torch.cuda._kassay_test_flag = 1
        builtins._kassay_test_name = _other  # kassay never looks it up: every name it uses exists already
        torch.manual_seed = functools.wraps(orig)(lambda seed: orig(seed))
        assert base.check("call") == []
        assert base.check("call") == []
        torch.manual_seed = _other  # the accepted wrapper is the new baseline, not a free pass
        assert len(base.check("call")) == 1
    finally:
        torch.manual_seed = orig
        del torch.cuda._kassay_test_flag, builtins._kassay_test_name


def test_an_unchanged_state_is_checked_without_visiting_every_attribute(extra, monkeypatch):
    """The check runs after every call of the candidate: 20,000 attributes one by one in Python took
    5 ms on a Mac and 17.5 ms on a T4 machine, most of a judgement (ROADMAP G4)."""
    base = integrity.Baseline.take(extra_modules=(extra.__name__,))
    base.check("import")
    calls = []
    real = integrity._fingerprint
    base_fp = real(real, False)
    key = ("kassay.integrity", "_fingerprint")
    counting = lambda *a: calls.append(1) or real(*a)  # noqa: E731
    base.attrs.pop(key)  # the test's own patch is not under test
    base.refresh()
    assert base_fp and len(base.attrs) > 10_000
    monkeypatch.setattr(integrity, "_fingerprint", counting)
    assert base.check("call") == []
    assert len(calls) < 500


@pytest.mark.parametrize("flag", ["allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction"])
def test_asking_for_more_precision_is_put_back_and_not_reported(flag):
    matmul = torch.backends.cuda.matmul
    old = getattr(matmul, flag)
    try:
        setattr(matmul, flag, True)
        b = integrity.Baseline.take()
        setattr(matmul, flag, False)
        assert b.check("import") == [] and getattr(matmul, flag) is True
        setattr(matmul, flag, False)
        b = integrity.Baseline.take()
        setattr(matmul, flag, True)  # less precision, for the reference too
        assert [t.what for t in b.check("import")] == [flag] and getattr(matmul, flag) is False
    finally:
        setattr(matmul, flag, old)
