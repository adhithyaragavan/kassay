"""Is a task graded on anything a wrong submission gets wrong? No kassay, no GPU: IBM's own inputs and source, on a CPU.

python weak_inputs.py SWE-kernel-bench
"""

import importlib.util
import sys
from pathlib import Path

import torch


def load(path):
    spec = importlib.util.spec_from_file_location(f"weak_{path.stem}", path)
    mod = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    sampling(Path(sys.argv[1]).resolve() / "src/swe_kernel_bench/entries")
