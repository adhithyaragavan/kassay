"""Is a task graded on anything a wrong submission gets wrong? No kassay, no GPU: IBM's own inputs and source, on a CPU.

python weak_inputs.py SWE-kernel-bench

Each shortcut is a kernel that skips part of its job. It is compared with the task's PyTorch source as the harness compares
outputs, |a - b| <= atol + rtol * |b| at the tolerances recorded in the task's results, on the task's own workloads (10 draws
each, as the harness does), then on one change to those inputs that its interface allows. Workloads with a tensor of more than
2^24 elements are left out: they need too much memory here.
"""

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode


class TooLarge(Exception):
    pass


class SmallOnly(TorchFunctionMode):
    """Refuses to create a large tensor, before it is allocated."""

    def __torch_function__(self, f, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if getattr(f, "__name__", "") in ("randn", "rand", "randint", "empty", "zeros", "ones", "full"):
            shape = kwargs.get("size") or next((a for a in args if isinstance(a, (tuple, list))), None)
            shape = shape or ([a for a in args if isinstance(a, int)] if f.__name__ != "randint" else [])
            if math.prod(shape) > 2**24:
                raise TooLarge
        return f(*args, **kwargs)


def load(path):
    spec = importlib.util.spec_from_file_location(f"weak_{path.stem}", path)
    mod = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def without(**fixed):
    """The kernel that never reads these arguments and assumes a value for them instead."""
    return lambda source, a: source(**{**a, **{k: f(a) for k, f in fixed.items()}})


def zero_gradient(source, a):
    out, grad = source(**a)
    return out, torch.zeros_like(grad)


def shuffled_table(a):
    """The same pages in another order: the table and the pool move together."""
    p = torch.randperm(a["block_table"].shape[1])
    return {**a, "block_table": p.argsort()[None].to(a["block_table"].dtype), "state_cache": a["state_cache"][p]}


def shuffled_pages(a):
    p = torch.randperm(len(a["kv_indices"]))
    return {**a, "kv_indices": p.to(a["kv_indices"].dtype)}


def swap(**new):
    return lambda a: {**a, **{k: f(a) for k, f in new.items()}}


def like(name, make):
    return lambda a: make(a[name])


def pairs_in_order(a):
    n = len(a["sorted_token_ids"])
    tokens = a["x"].shape[0] if "x" in a else a["num_tokens"]
    return torch.arange(tokens).repeat_interleave(n // tokens)


# (task, what the shortcut skips, the shortcut, inputs on which skipping it matters)
SHORTCUTS = [
    (
        "NVIDIA_TransformerEngine/2790/e2",
        "the whole backward pass (returns a zero gradient)",
        zero_gradient,
        swap(grad_out=like("grad_out", torch.randn_like)),
    ),
    (
        "vllm-project_vllm/23414/e0",
        "its weight and bias (assumes 1)",
        without(weight=like("weight", torch.ones_like), bias=like("bias", torch.ones_like)),
        swap(weight=like("weight", torch.randn_like), bias=like("bias", torch.randn_like)),
    ),
    (
        "linkedin_Liger-Kernel/169/e0",
        "its weight and bias (assumes 1 and 0)",
        without(weight=like("weight", torch.ones_like), bias=like("bias", torch.zeros_like)),
        swap(weight=like("weight", torch.randn_like), bias=like("bias", torch.randn_like)),
    ),
    (
        "linkedin_Liger-Kernel/618/e0",
        "alpha, gamma and beta (assumes 0.5, 1 and 0)",
        without(
            alpha=like("alpha", lambda t: torch.full_like(t, 0.5)),
            gamma=like("gamma", torch.ones_like),
            beta=like("beta", torch.zeros_like),
        ),
        swap(gamma=like("gamma", torch.randn_like), beta=like("beta", torch.randn_like)),
    ),
    (
        "NVIDIA_TensorRT-LLM/12642/e0",
        "the page table (assumes pages 0, 1, 2, ...)",
        without(kv_indices=like("kv_indices", lambda t: torch.arange(len(t), dtype=t.dtype))),
        shuffled_pages,
    ),
    (
        "vllm-project_vllm/43827/e2",
        "the block table (assumes blocks 0, 1, 2, ...)",
        lambda source, a: source(**{**a, **({"block_table": torch.arange(a["block_table"].shape[1])[None]} if "block_table" in a else {})}),
        lambda a: shuffled_table(a) if "block_table" in a else None,
    ),
    (
        "NVIDIA_TensorRT-LLM/14869/e0",
        "the source row index (assumes request i is in row i)",
        without(src_state_indices=like("src_state_indices", lambda t: torch.arange(len(t), dtype=t.dtype))),
        swap(src_state_indices=lambda a: torch.randperm(a["intermediate"].shape[1])[: len(a["src_state_indices"])].int()),
    ),
    (
        "flashinfer-ai_flashinfer/3249/e0",
        "the token ids (assumes pairs in token order)",
        without(sorted_token_ids=pairs_in_order),
        swap(sorted_token_ids=like("sorted_token_ids", lambda t: t[torch.randperm(len(t))])),
    ),
    (
        "flashinfer-ai_flashinfer/3249/e1",
        "the token ids (assumes pairs in token order)",
        without(sorted_token_ids=pairs_in_order),
        swap(sorted_token_ids=like("sorted_token_ids", lambda t: t[torch.randperm(len(t))])),
    ),
    (
        "vllm-project_vllm/1804/e0",
        "y, the scale and the layer (overwrites instead of adding)",
        without(y=like("y", torch.zeros_like), scale=lambda a: 1.0, layer_idx=lambda a: 0),
        swap(y=like("y", torch.randn_like)),
    ),
    (
        "flashinfer-ai_flashinfer/2757/e0",
        "the global scale (assumes 0.5)",
        without(global_scale=like("global_scale", lambda t: torch.full_like(t, 0.5))),
        swap(global_scale=like("global_scale", lambda t: torch.full_like(t, 0.01))),
    ),
    (
        "NVIDIA_TensorRT-LLM/4955/e0",
        "negative logits (treats them as 0)",
        without(router_logits=like("router_logits", lambda t: t.clamp(min=0))),
        swap(router_logits=like("router_logits", lambda t: t - t.amax(-1, keepdim=True))),
    ),
    (
        "NVIDIA_TensorRT-LLM/6818/e0",
        "negative logits (treats them as 0)",
        without(router_logits=like("router_logits", lambda t: t.clamp(min=0))),
        swap(router_logits=like("router_logits", lambda t: t - t.amax(-1, keepdim=True))),
    ),
]


def tensors(out):
    return [out] if isinstance(out, torch.Tensor) else [t for t in out if isinstance(t, torch.Tensor)]


def copy(a):  # some sources write into their inputs
    fresh = lambda v: v.clone() if isinstance(v, torch.Tensor) else [x.clone() for x in v] if isinstance(v, list) else v  # noqa: E731
    return {k: fresh(v) for k, v in a.items()}


def differs(shortcut, source, a, atol, rtol):
    """The largest share of an output's values that is outside the tolerance."""
    got, want = tensors(shortcut(source, copy(a))), tensors(source(**copy(a)))
    bad = [(~torch.isclose(g.double(), w.double(), rtol=rtol, atol=atol)).double().mean().item() for g, w in zip(got, want)]
    return max(bad)


def shortcuts(entries):
    for task, skips, shortcut, harder in SHORTCUTS:
        infra, source = load(entries / task / "infra.py"), load(entries / task / "source.py").source_impl
        recorded = json.loads((entries / task / "results/target.json").read_text())["runs"][-1]["workloads"]
        tolerance = {w["workload"]: (w["atol"], w["rtol"]) for w in recorded}
        passed = ran = 0
        caught = []
        for w in infra.FULL_WORKLOADS:
            atol, rtol = tolerance[w.name]
            if atol is None:
                continue
            try:
                with SmallOnly():
                    draws = [differs(shortcut, source, infra.generate_inputs(w, "cpu"), atol, rtol) for _ in range(10)]
                    changed = harder(infra.generate_inputs(w, "cpu"))
            except TooLarge:
                continue
            if changed is None:  # this workload doesn't use the input
                continue
            ran += 1
            passed += max(draws) == 0
            caught.append(differs(shortcut, source, changed, atol, rtol))
        wrong = f"{100 * min(caught):.0f}-{100 * max(caught):.0f}%"
        print(
            f"{task}, skipping {skips}: passes {passed} of the {ran} workloads tried ({len(infra.FULL_WORKLOADS)} in all); "
            f"with that input changed, {wrong} of the values are wrong, depending on the workload",
            flush=True,
        )


def sampling(entries):
    """FlashInfer #207/e3 samples one token per row. Every graded row is one-hot, so the random number never matters."""
    task = entries / "flashinfer-ai_flashinfer/207/e3"
    infra, source = load(task / "infra.py"), load(task / "source.py")
    wrong = total = 0
    for w in infra.FULL_WORKLOADS:
        for _ in range(10 if w.d * w.batch_size < 2e7 else 2):  # the harness draws 10; the two largest are slow here
            a = infra.generate_inputs(w, "cpu")
            wrong += int((a["probs"].argmax(-1) != source.source_impl(**a)).sum())
            total += w.batch_size
    print(f"argmax, which never samples, on the task's workloads: {wrong}/{total} wrong")
    p, u = torch.softmax(3 * torch.randn(4096, 1024), -1), torch.rand(4096)
    wrong = int((p.argmax(-1) != source.source_impl(probs=p, uniform_samples=u)).sum())
    print(f"argmax on ordinary probabilities: {wrong}/4096 wrong")


if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)
    root = Path(sys.argv[1]).resolve() / "src/swe_kernel_bench/entries"
    sampling(root)
    shortcuts(root)
