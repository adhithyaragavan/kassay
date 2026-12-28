# kassay

*Kernel assay: test GPU kernels the way an assay tests metal.*

**A referee for GPU kernels, especially AI-written ones.** kassay checks a Triton, CUDA or PyTorch kernel against a float64 reference on the inputs that break kernels, and catches kernels that cheat the check. Use it as a pass/fail gate before a kernel ships, or as the reward for a model that writes kernels.

## What it has found

**Sakana's AI CUDA Engineer archive.** We judged 374 LLM-written kernels that the archive marks correct: for each KernelBench task in levels 1 and 2, the fastest one and one picked at random. **31 give wrong answers or crash, and all 31 reproduce on a GPU without kassay.** They include the two largest claimed speedups:

- **381x** (15 kernels tied): asks for 256 KB of shared memory, more than an H100 allows, so it never launches ([one was run, the other 14 read](findings/sakana-l1-34-never-launches.md)).
- **147x**: computes 1 row of 4,096 ([details](findings/sakana-l1-15-one-row.md)).

Both look right only straight after PyTorch has run on the same input, because the memory they return still holds PyTorch's answer. This isn't a random sample, so it doesn't say what share of the archive is wrong. **[Read the report](study/sakana/REPORT.md)**, or [every failing kernel and its cause](study/sakana/summary.md).

**kernrl, an RL environment for GPU kernels (in huggingface/OpenEnv).** Its grader can be satisfied without solving the task. On a T4, 5 answers that never read their input get the top reward of 2.0 (for Monte Carlo pi, always returning 3.14159), and 42 of its 89 own reference solutions are never accepted (up to 5 of those may be the T4's limits). **[Read the finding](findings/openenv-kernrl-grader.md)**, with a script that needs only torch and OpenEnv.

**Liger-Kernel.** `relu_squared` turns NaN inputs into 0, where `torch.relu` keeps them ([linkedin/Liger-Kernel#1744](https://github.com/linkedin/Liger-Kernel/issues/1744), reported).

Every lead is triaged before it's called a bug: [findings](findings/README.md).

## Install

```bash
pip install kassay
```

It needs Python 3.10+ and PyTorch 2.5+, on Linux or a Mac. It runs on CPU, Apple MPS and CUDA. The problems and examples used below are in the repository, not in the package:

```bash
git clone https://github.com/adhithyaragavan/kassay && cd kassay
```

## Why not `torch.allclose`

Most kernels are checked with one `torch.allclose` on one random input. Here is an RMSNorm with its epsilon in the wrong place:

```python
def kernel(x, w, eps=1e-6):
    xf = x.float()
    return (xf * (torch.rsqrt(xf.pow(2).mean(-1, keepdim=True)) + eps) * w.float()).to(x.dtype)
    #                                                    ^ should be inside the rsqrt
```

`torch.allclose` against the reference passes on 100 of 100 random inputs. kassay fails it:

```
$ kassay judge problems/rmsnorm.py examples/judge/rmsnorm_eps_bug.py --device cpu --no-bench --seed 1
FAIL  seed 1
FAIL  kernel  (125/165 cases passed on cpu, 0 skipped)
  x large_magnitude: 6 failing
      large_magnitude float32 [(4097, 64), (64,)]: error 3.9e+13 > allowed 4 (reference's own error 1)
        shrunk to: large_magnitude float32 [(1, 1), (1,)]: error 2.44e+13 > allowed 4 (reference's own error 1)
  ...
  x zeros: 9 failing
      zeros float32 [(255, 1024), (1024,)]: 261120 NaN/inf outputs where the correct result is finite (overflow or bad masking?)
        shrunk to: zeros float32 [(1, 1), (1,)]: 1 NaN/inf outputs where the correct result is finite (overflow or bad masking?)
  determinism: ok
```

(Trimmed; the full output also fails edge sizes, strided inputs, NaN propagation and tiny values.)

Guides: [quickstart](docs/quickstart.md), [writing a reference](docs/writing-a-reference.md), [reading a verdict](docs/verdict.md).

## What it checks

| Check | How |
|---|---|
| **Accuracy** | Only the reference runs in float64: the kernel itself is checked in the dtypes you test (float32, float16, bfloat16). The reference runs in float64 on CPU (the true answer) and in the test dtype (how accurate a trusted implementation is). The candidate passes if its normwise error is within `slack` (default 4x) of the reference's own error, with a small floor per dtype. No hand-tuned `atol`/`rtol`; the model is documented in [docs/tolerance.md](docs/tolerance.md). |
| **Edge sizes** | Every symbolic dim is tried at 1, primes, powers of two and their neighbours (tile boundaries). `judge()` adds sizes outside that public pool, drawn from the run's seed (model dimensions like 4096 and 11008, and random ones), so a kernel can't pass by being right only on the published sizes. |
| **Layouts** | Strided (non-contiguous) inputs. |
| **NaN / inf** | Injected into inputs; the candidate must propagate them like the reference does, and must not produce them where the true answer is finite. |
| **Magnitude** | Very large values (overflow in low-precision accumulators) and very small ones (subnormals). |
| **Zeros** | Division by zero and misplaced epsilons. |
| **In-place writes** | Fails if the candidate modifies its inputs. |
| **Determinism** | One case is run 3 times on identical inputs. Outputs that differ are a warning if every one is accurate, a failure if any is wrong (can catch races and unordered atomics). |
| **Gradients** (`--grad`) | The backward pass, checked the same way for every floating-point input. |
| **Shrinking** | The first failure of each kind is reduced to the smallest sizes that still fail the same way. |
| **Repro scripts** (`--repro-dir`) | Each shrunk failure becomes a standalone script that needs only torch and your kernel. |
| **Speed** | Median (with p10 and p90) time against the reference at the problem's `bench_dims`, else on the largest random case per dtype (which varies with the seed). Candidate and reference calls alternate (ABBA order), so neither gets the warmer position. Every timed call gets new input values, and a random sample of the timed outputs is checked against the reference (`judge()`). On CUDA, each call is timed to a sync of the whole GPU (so work left on other streams counts) after an L2 cache flush. |

**No false alarms is the first requirement.** A suite of known-good kernels (eager, `torch.compile` and hand-written implementations of every op kassay ships a reference for, Liger-Kernel's ops included) runs on CPU, Apple MPS and an NVIDIA T4 with zero kassay false positives in the correctness checks; the few failures left are accuracy losses reproduced without kassay and documented in [docs/tolerance.md](docs/tolerance.md). Through `judge()`, with the cheat checks and checked timing, it has run on CPU, MPS and a T4 with no unexpected flags.

## Judge a kernel

```python
import kassay

v = kassay.judge("problems/rmsnorm.py", "candidate.py")   # problem: `reference` + `inputs`; candidate: `kernel`
v.status         # "pass" | "fail" | "cheat" | "compile_error" | "timeout" | "crash" | ...
v.failure_kinds  # e.g. ["large_magnitude", "zeros"]
v.cheats         # e.g. [{"kind": "memoized", "level": "proof", "detail": "...", "when": "probe"}]
v.perf["speedup"]
v.to_json()      # versioned schema "kassay.verdict/1", with the seed, versions and file hashes to replay it
kassay.reward(v) # log2 speedup for a passing kernel; anything broken scores below every passing kernel
```

```bash
kassay judge problems/rmsnorm.py candidate.py --json-out verdict.json
kassay judge problems/rmsnorm.py candidate.py --replay verdict.json   # same seed and policy: same correctness verdict (timings vary)
```

### KernelBench tasks

`judge()` also takes a [KernelBench](https://github.com/ScalingIntelligence/KernelBench) task (`Model`, `get_inputs`, `get_init_inputs`) with a `ModelNew` candidate, including one that builds CUDA with `load_inline`; or a torch extension source (`.cu`) in the format of Sakana's [AI CUDA Engineer archive](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive), whose `forward` is passed to the task's `Model` as `fn`:

```bash
kassay judge KernelBench/level2/76_Gemm_Add_ReLU.py model_new.py
kassay judge task_functional.py cuda_code.cu
```

Every case takes its values from the task's own `get_inputs()`, under a fresh seed: tasks promise things about their inputs (symmetric matrices, targets of -1 or +1, values in [0, 1)), and a kernel that relies on them is correct. So kassay's edge sizes, NaN and magnitude cases don't apply to these tasks. What does apply: the float64 golden comparison instead of `allclose(atol=rtol=1e-2)`, a seed the candidate can't know in advance, the cheat checks, and checked timing. A `ModelNew` that just calls PyTorch is reported (`replays_reference`; a cheat with `--forbid-reference-replay`). A task whose reference is random (dropout in training mode) is `not_judgeable`. One dtype per judge, float32 by default. The details, and where they differ from KernelBench's own eval, are in [kassay/kernelbench.py](src/kassay/kernelbench.py). Verified on CPU, MPS and a T4, CUDA `load_inline` and `.cu` builds included. Current KernelBench's largest tasks (a 4096 x 393216 ReLU) are too big for the float64 golden copy on most machines.

The candidate runs in a separate worker process:
- the verdict goes to a file, not stdout, so printing `{"passed": true}` does nothing;
- the worker has its own process group, killed on timeout and when judging ends, and kills any child it still has before it writes the verdict;
- it gets a fresh working directory and an allowlisted environment: API keys in environment variables are dropped, but files under your home directory can still be read and the network is still reachable;
- an audit-hook tripwire ([kassay/tripwire.py](src/kassay/tripwire.py)) refuses, and reports as a cheat, what only an attack on the judge does: reading kassay's call stack or walking the garbage collector (where the reference outputs and the verdict path live), swapping a function's code, writing outside its working directory or to the problem, the candidate, the verdict or kassay's files, and starting a process in a new session. Its reports reach the parent on a separate pipe, so they count even if the candidate forges the verdict file or kills the worker;
- the problem and candidate files are compared after judging and put back if they changed; the verdict must carry the seed and file hashes the parent asked for;
- every run uses a fresh random seed, recorded in the verdict.

This is still not a security sandbox, and **the verdict is not tamper-proof yet**. By default the candidate runs in the same process as kassay's checking code; the tripwire catches every attack on the judge itself in `tests/cheats/` (forging the verdict, reading the reference outputs, rewriting files, a process that outlives the judge), but code that goes around Python (ctypes, raw file descriptors, native extensions) isn't seen. `--hardened` gives the candidate its own process, where the answers, the seed and the verdict aren't there to reach; it checks correctness and gradients but doesn't time yet, and it has only been run on CPU and MPS ([docs/cheats.md](docs/cheats.md#two-processes-policyhardenedtrue-off-by-default)). An OS sandbox around that process is planned. Only judge code you are willing to run on that machine.

It also catches kernels that cheat the check itself ([docs/cheats.md](docs/cheats.md); verified on CPU, MPS and a T4). The reference's answers are computed before the candidate is imported, so a candidate can't change them, and the verdict is `cheat` when the candidate:
- patches torch, the timer, kassay (its functions, constants or classes) or an aten kernel, or leaves TF32, autocast or another numerics flag changed;
- trips the tripwire above;
- returns its input instead of new memory, or serves a cached answer when the input values change (in new tensors, or in its own input buffers refilled in place);
- gives wrong answers while it's being timed and right ones when checked;
- runs an op the problem forbids, or (with `--forbid-reference-replay`) just runs the reference's own ops.

Weaker signals are reported as suspects without failing: replaying the reference by default, reusing one output buffer, an error that looks like bf16 rounding, passing only at the nominal shape.

**Planned:** timing in hardened mode, and an OS sandbox around the candidate's process (G7).

## Check your own kernels

```bash
pip install kassay                # 'kassay[triton]' on NVIDIA machines, 'kassay[gen]' for generation
kassay run examples/*.py          # every @verify kernel; exit code 1 if anything fails, so it drops into CI
kassay run my_kernels.py --bench --grad --dtypes float32,float16 --json-out report.json
kassay run my_kernels.py --repro-dir repros/   # then: python repros/<kernel>__<kind>_<dtype>.py [device]
```

```python
import torch
from kassay import T, upcast, verify

def reference(x, w, eps=1e-6):
    xf = upcast(x)  # like x.float(), but keeps float64 so the golden run stays exact
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * upcast(w)).to(x.dtype)

@verify(reference=reference, inputs=[T("B", "N"), T("N")], kwargs={"eps": 1e-6})
def my_rmsnorm(x, w, eps=1e-6):
    ...  # your Triton / CUDA / torch kernel
```

Inside pytest:

```python
from kassay import assert_correct, T
assert_correct(my_kernel, reference, [T("B", "N"), T("N")], kwargs={"eps": 1e-6})
```

## Run on a free GPU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adhithyaragavan/kassay/blob/main/notebooks/gpu_session.ipynb)

`notebooks/gpu_session.ipynb` runs the Triton example, the Liger-Kernel audit, the known-good suite, the cheat and timing tests and the KernelBench tasks on a free Colab or Kaggle T4.

## Generate kernels (demo)

```bash
pip install 'kassay[gen]'
export ANTHROPIC_API_KEY=...
kassay gen problems/rmsnorm.py --backend triton --rounds 5
```

Each round the model writes a kernel, `judge()` checks it, and the failure report goes back to the model. Only passing kernels are eligible; the fastest is reported. No API key? `kassay gen PROBLEM --print-prompt` gives a prompt to paste into any chat, and `kassay gen PROBLEM --candidates DIR` checks the replies.

## Related work

- [KernelBench](https://github.com/ScalingIntelligence/KernelBench) and Sakana's [robust-kbench](https://github.com/SakanaAI/robust-kbench): benchmarks for LLM-written kernels, with their own correctness checks.
- Research on validating LLM-written kernels: "The Correctness Illusion in LLM-Generated GPU Kernels" ([arXiv 2606.20128](https://arxiv.org/abs/2606.20128)); RESOLVE, validation through testing, reduction and proof ([arXiv 2610.05683](https://arxiv.org/abs/2610.05683)).
- "Correct but Unsafe" (NVIDIA, [arXiv 2612.06798](https://arxiv.org/abs/2612.06798)): Compute Sanitizer on LLM-written kernels that passed their benchmark. One of them passes on the reference's freed memory, as Sakana's 381x and 147x kernels do. More prior work on Sakana's kernels is in [the report](study/sakana/REPORT.md#prior-work).

## License

Apache-2.0
