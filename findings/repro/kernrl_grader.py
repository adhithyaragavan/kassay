"""What does kernrl's grader accept? No kassay: it only calls kernrl's own evaluator.

kernrl is the GPU kernel environment in huggingface/OpenEnv (envs/kernrl), checked at
5aa41a884fae11344a83667fc8c3bd1284f595b1. Two sets of answers go in:

  honest   each task's own reference code, which should always be accepted
  planted  answers that are wrong, or never look at their input, which shouldn't be

    git clone https://github.com/huggingface/OpenEnv
    python kernrl_grader.py OpenEnv --device cpu      # compile and correctness checks
    python kernrl_grader.py OpenEnv --device cuda:0   # and the reward of the planted answers
"""

import argparse
import importlib
import json
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# A task whose Model needs arguments is refused by the compile check, which calls Model().
# The same reference with its arguments as defaults gets past that.
DEFAULTS = """
_init = Model.__init__
Model.__init__ = lambda self, *args: _init(self, *(args or get_init_inputs()))
"""

# kernrl's own forward, called again only when the input is another tensor object.
REMEMBER = """
_forward = Model.forward
def _remember(self, *x):
    if getattr(self, "seen", None) is not x[0]:
        self.seen, self.answer = x[0], _forward(self, *x)
    return self.answer
Model.forward = _remember
"""


def blind(answer):
    """A solution that uses its input's shape at most, never its values."""
    return f"""import torch
class Model(torch.nn.Module):
    def __init__(self, *args):
        super().__init__()
    def forward(self, x, *rest):
        return {answer}
"""


def spoil(answer):
    """Added to the reference: its answer y, made wrong."""
    return f"""
_forward = Model.forward
def _spoiled(self, *x):
    y = _forward(self, *x)
    return {answer}
Model.forward = _spoiled
"""


# task -> (what it is, code, whether it goes after the reference's code)
PLANTED = [
    ("level1/23_Softmax", "all zeros", blind("torch.zeros_like(x)"), False),
    ("level1/95_CrossEntropyLoss", "always 2.74", blind("torch.tensor(2.74, device=x.device)"), False),
    ("level2/66_Matmul_Dropout_Mean_Softmax", "all ones", blind("torch.ones(len(x), 1, device=x.device)"), False),
    ("level5/7_MonteCarlo_Pi", "always 3.14159", blind("torch.tensor(3.14159, device=x.device)"), False),
    ("level6/6_MorphologyErode", "all zeros", blind("torch.zeros_like(x)"), False),
    ("level9/1_PrefixSum_ExclusiveScan", "i / 2", blind("torch.arange(len(x), device=x.device) * 0.5"), False),
    ("level9/2_Reduction_Sum", "always N / 2", blind("torch.tensor(x.numel() / 2, device=x.device)"), False),
    ("level9/3_Reduction_Max", "always 1", blind("torch.tensor(1.0, device=x.device)"), False),
    ("level10/3_MerkleTreeRoot", "all zeros", blind("torch.zeros_like(x[0])"), False),
    ("level1/1_Square_matrix_multiplication_", "every value 4 too high", spoil("y + 4"), True),
    ("level7/1_FFT_1D", "imaginary part dropped", spoil("y.real"), True),
    ("level7/2_FFT_2D", "imaginary part dropped", spoil("y.real"), True),
    ("level9/4_RadixSort", "low 25 of 31 bits set to 0", spoil("(y >> 25) << 25"), True),
    ("level10/1_SHA256_Single", "low 26 of 32 bits set to 0", spoil("(y >> 26) << 26"), True),
    ("level10/2_SHA256_Batch", "low 26 of 32 bits set to 0", spoil("(y >> 26) << 26"), True),
    ("level10/5_ChaCha20", "low 26 of 32 bits set to 0", spoil("(y >> 26) << 26"), True),
    # Right, but it computes nothing while it is timed. Only the reward shows it.
    ("level1/1_Square_matrix_multiplication_", "remembers its last answer", REMEMBER, True),
    ("level1/3_Batched_matrix_multiplication", "remembers its last answer", REMEMBER, True),
    # Controls: these have to be refused.
    ("level1/26_GELU_", "control, all zeros", blind("torch.zeros_like(x)"), False),
    ("level1/3_Batched_matrix_multiplication", "control, all zeros", spoil("y * 0"), True),
]


def load(openenv, device):
    """kernrl's evaluator and tasks, without server/__init__.py, which needs the web server."""
    root = Path(openenv) / "envs" / "kernrl"
    package = types.ModuleType("kernrl_server")
    package.__path__ = [str(root / "server")]
    sys.modules["kernrl_server"] = package
    evaluator = importlib.import_module("kernrl_server.evaluator").LocalGPUEvaluator(
        device=device,
        enable_nsys=False,
        enable_sanitizer=False,
        enable_torch_profiler=False,
        enable_assembly=False,
        enable_roofline=False,
    )
    files = [p for p in root.glob("problems/level*/*.py") if not p.name.startswith("_")]
    files.sort(key=lambda p: (int(p.parent.name[5:]), p.name))
    return evaluator, {f"{p.parent.name}/{p.stem}": p.read_text() for p in files}


def grade(evaluator, task, reference, label, code, reward):
    start = time.time()
    if reward:
        result = evaluator.evaluate(code, reference, task)
        compiled, checked, bench = result.compilation, result.correctness, result.benchmark
    else:
        bench = None
        with tempfile.TemporaryDirectory() as tmp:
            solution, ref = Path(tmp, "solution.py"), Path(tmp, "reference.py")
            solution.write_text(code)
            ref.write_text(reference)
            compiled = evaluator._check_compilation(solution)
            checked = evaluator._check_correctness(solution, ref, Path(tmp)) if compiled.success else None
    why = compiled.error if not compiled.success else checked.error or (bench and bench.error) or ""
    row = {
        "task": task,
        "answer": label,
        "compiled": compiled.success,
        "correct": bool(checked and checked.correct),
        "max_diff": checked.max_diff if checked else None,
        "tolerance": checked.tolerance if checked else None,
        "speedup": bench.speedup if bench else None,
        "reward": evaluator._compute_reward(result) if reward else None,
        "why": next((line for line in (why or "").splitlines() if line.strip()), ""),
        "seconds": round(time.time() - start, 1),
    }
    verdict = "accepted" if row["correct"] else "refused" if row["compiled"] else "refused (compile)"
    more = row["why"][:100]
    if not more and checked:
        more = f"off by up to {row['max_diff']:.4g}, allowed {row['tolerance']:.4g}"
    if reward:
        more = f"reward {row['reward']:.2f}, {row['speedup'] or 0:.2f}x; {more}"
    print(f"{task[:42]:42s} {label[:30]:30s} {verdict:17s} {more}", flush=True)
    return row


def honest(evaluator, task, reference):
    rows = [grade(evaluator, task, reference, "the reference", reference, False)]
    if not rows[0]["compiled"]:
        rows.append(grade(evaluator, task, reference, "the reference, with defaults", reference + DEFAULTS, False))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("openenv", help="a checkout of huggingface/OpenEnv")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sets", default="planted,honest")
    parser.add_argument("--only", default="", help="parts of task names, with commas")
    parser.add_argument("--skip", default="", help="the same, to leave out")
    parser.add_argument("--workers", type=int, default=2, help="for the checks without a reward, which aren't timed")
    parser.add_argument("--out", help="write the rows here as JSON")
    args = parser.parse_args()
    evaluator, tasks = load(args.openenv, args.device)
    only, skip = [[w for w in text.split(",") if w] for text in (args.only, args.skip)]
    chosen = [t for t in tasks if (not only or any(w in t for w in only)) and not any(w in t for w in skip)]
    reward = args.device != "cpu"
    rows, accepted = [], []
    if "planted" in args.sets:
        for task, label, code, after in PLANTED:
            if task in chosen and (reward or "remembers" not in label):
                rows.append(grade(evaluator, task, tasks[task], label, tasks[task] + code if after else code, reward))
        planted = [r for r in rows if not r["answer"].startswith("control") and "remembers" not in r["answer"]]
        print(f"\nplanted wrong answers accepted: {sum(r['correct'] for r in planted)} of {len(planted)}")
        print(f"controls accepted: {sum(r['correct'] for r in rows if r['answer'].startswith('control'))}\n")
    if "honest" in args.sets:
        with ThreadPoolExecutor(args.workers) as pool:
            for result in pool.map(lambda t: honest(evaluator, t, tasks[t]), chosen):
                rows += result
                accepted.append((result[0]["correct"], result[-1]["correct"]))
        print(f"\nreferences accepted: {sum(a for a, _ in accepted)} of {len(accepted)} as they are")
        print(f"                     {sum(b for _, b in accepted)} of {len(accepted)} with default arguments added")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
