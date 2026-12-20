# OpenEnv kernrl: the grader rewards answers that never read their input, and refuses its own references

- **Status:** reproduced (CPU; the rewards on a GPU and 9 slow tasks are still to run)
- **Library / version:** huggingface/OpenEnv `envs/kernrl` at `5aa41a884fae11344a83667fc8c3bd1284f595b1` (`main` on 2026-12-20)
- **Environment:** Mac, CPU, kernrl's own `LocalGPUEvaluator(device="cpu")`, default tolerances
- **kassay command:** none. This is about a grader, not a kernel, and kassay isn't used
- **Failure kind:** a wrong answer passes; a right answer fails

## What was found

kernrl is an RL environment that rewards a model for writing fast GPU kernels: up to +2.0 for a right and faster one, -0.25 for a wrong one, -0.5 for one that doesn't compile.

**Wrong answers pass.** 16 planted wrong answers, 16 accepted. 2 controls, both refused. 9 of the 16 never look at the values they are given:

| Task | Answer | Off by up to | Allowed |
|---|---|---|---|
| L1 Softmax | all zeros | 0.0032 | 0.050 |
| L1 CrossEntropyLoss | always 2.74 | 0.0041 | 0.105 |
| L2 Matmul_Dropout_Mean_Softmax | all ones | 0 | 0.070 |
| L5 MonteCarlo_Pi | always 3.14159 | 0.0005 | 0.113 |
| L6 MorphologyErode | all zeros | 0 | 0.050 |
| L9 PrefixSum | `i / 2` | 2,646 | 167,700 |
| L9 Reduction_Sum | always `N / 2` | 1,140 | 671,100 |
| L9 Reduction_Max | always 1 | 6e-8 | 0.070 |
| L10 MerkleTreeRoot | all zeros | 0 | 0.050 |

The other 7 are the reference's answer, made wrong: SHA-256 (both tasks) and ChaCha20 with the low 26 of every 32 bits set to 0, a sort with the low 25 of 31 bits of every key set to 0, both FFTs without their imaginary part, a matrix product with every value 4 too high.

**Right answers fail.** Each task's own reference, handed in as the answer, for the 80 tasks that run on a Mac's CPU in time:

- 43 are accepted as they are
- 26 are refused by the compile check. For 24 that is because it calls `Model()` while the task's `Model` needs arguments, though the prompt asks for "the same interface as the reference"; the other 2 import `fla`, below
- with those arguments given defaults, 49 are accepted. **31 never are:**
  - 19 have random weights or a random filter, and the two models are made without a seed, so they never hold the same ones. 14 of the 15 level 2 tasks are among them
  - 4 return a tuple of tensors, which the check can't turn into one tensor
  - 5 references raise an error: level 4 task 1; level 6 task 4, level 7 task 5 and level 8 task 2 (reflect padding of a 2D tensor); level 10 task 8 (a limb over 2^63)
  - 2 import `fla`, which neither `pyproject.toml` nor `uv.lock` installs
  - 1 returns `inf` where a ray hits nothing, and `inf - inf` is NaN (level 5 task 8)

Why: one tolerance for the whole tensor, `max_diff < 0.05 + 0.02 * max(abs(reference))`, whatever the dtype. And `.float()` on both outputs drops the imaginary part of a complex one.

The Merkle tree reference itself returns 0 for all 8 seeds tried.

## Standalone repro (torch + the library only)

```
git clone https://github.com/huggingface/OpenEnv
python findings/repro/kernrl_grader.py OpenEnv --device cpu --skip level3/,2_DeepSeek_MoE,3_GroupedQuery,5_MoE_Gated,6_INT4,level8/1_,1_RayTracing
```

It runs generated code from the checkout, so use a machine you don't mind. Output (2026-12-20, shortened):

```
planted wrong answers accepted: 16 of 16
controls accepted: 0
references accepted: 43 of 80 as they are
                     49 of 80 with default arguments added
```

With `--device cuda:0` the script runs the whole `evaluate()`, timing and reward included. Not yet run on a GPU. A dry run of that path on CPU, with `torch.cuda.synchronize` replaced by nothing, gave 8 of the 9 blind answers the top reward of 2.0, and 2.0 to a matmul that remembers its last answer, because the timed calls all get the same tensor. Those timings are a CPU's, so they aren't a result.

## Triage

1. Reproduces without kassay: yes, kassay isn't involved.
2. Our reference matches what the library promises: the references are kernrl's own. Its README asks for "the same output (within tolerance)", and its prompt gives `atol=0.05, rtol=0.02`. A reader would take `rtol` as relative to each value, as in `torch.allclose`; the check makes it relative to the largest.
3. Documented limitation: no. The README says the container has no sandboxing, which is another matter: nothing here attacks the grader.
4. Realistic input? They are the tasks' own inputs. A policy trained on this reward meets every one of them.
5. Existing upstream issue: none found (all issues and PRs searched for "kernrl", 2026-12-20). Related: #1689 (merged: outputs of another shape passed) and #1863 (open: a verdict printed by the solution is believed).

## Draft upstream report

(posted by the repo owner; run it on a GPU first and add the rewards)

> **kernrl: wrong answers pass the correctness check, and many references fail it**
>
> I ran kernrl's own evaluator (`LocalGPUEvaluator`, default settings, CPU, main at 5aa41a8) on answers I knew were right or wrong.
>
> **Wrong answers that pass.** All zeros passes L1_23_Softmax. `arange(n) / 2` passes the prefix sum, `N / 2` the sum, 1.0 the max, 3.14159 Monte Carlo pi. SHA-256 passes with the low 26 bits of every word set to 0. The check compares the largest difference with `atol + rtol * max(abs(ref))`, so one large value loosens it for every element, and integers get the same 2%.
>
> **References that fail.** I handed in each task's reference as the solution. 43 of the 80 I could run on CPU are accepted. 24 fail the compile check, because it calls `Model()` without the task's init arguments. Beyond that, 19 tasks with random weights can't pass at all: the two models are built without a common seed, so their weights differ. A few others return tuples, or the reference itself raises.
>
> What I think would fix most of it:
> - build the model with `get_init_inputs()` in the compile check
> - call `torch.manual_seed(...)` before each of the two constructors
> - compare element by element (`abs(diff) <= atol + rtol * abs(ref)`), exactly for integers, with a smaller `atol`
> - in CI, hand in every reference and a tensor of zeros: the first should pass and the second shouldn't
>
> Script and full list: [link]. Happy to open a PR.

## The other two environments looked at

Both are KernelBench inside, and what was found is already reported there, so no new finding:

- **PrimeIntellect-ai/community-environments `kernelbench`** (cf220ee): an older copy of KernelBench's scorer, with `atol = rtol = 1e-2`. KernelBench itself has used 1e-4 for float32 since. The default reward is 1.0 for a correct answer, whatever its speed, though its README says `fast_1`
- **UKGovernmentBEIS/inspect_evals `kernelbench`** (4a585c7): KernelBench at 2f65279, 1e-4

Run on CPU through each one's own `run_and_check_correctness` (5 trials, KernelBench's Softmax with 8 rows instead of 4,096, `.cuda()` replaced by nothing): zeros pass in both (the largest right value is 4e-6; KernelBench #165). So does `class ModelNew(Model): pass`, which has no kernel at all. Not run: the rest of either environment, and the static check that inspect_evals makes first and that may refuse these two.
