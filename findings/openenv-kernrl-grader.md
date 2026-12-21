# OpenEnv kernrl: the grader rewards answers that never read their input, and refuses its own references

- **Status:** reproduced (CPU 2026-12-20, T4 2026-12-21)
- **Library / version:** huggingface/OpenEnv `envs/kernrl` at `5aa41a884fae11344a83667fc8c3bd1284f595b1` (`main` on 2026-12-20)
- **Environment:** Kaggle T4 and a Mac's CPU, kernrl's own `LocalGPUEvaluator`, default tolerances, profilers off
- **kassay command:** none. This is about a grader, not a kernel, and kassay isn't used
- **Failure kind:** a wrong answer passes; a right answer fails

## What was found

kernrl is an RL environment that rewards a model for writing fast GPU kernels: up to +2.0 for a right and faster one, -0.25 for a wrong one, -0.5 for one that doesn't compile.

**Wrong answers pass, and some get the top reward.** 16 planted wrong answers: 15 accepted on a T4, 16 on a CPU. The one refused on the T4 (SHA256_Batch) ran out of its 60 seconds, as the task's own reference does. 2 controls, both refused. 9 of the 16 never look at the values they are given (T4):

| Task | Answer | Off by up to | Allowed | Speedup | Reward (at most 2.0) |
|---|---|---|---|---|---|
| L2 Matmul_Dropout_Mean_Softmax | all ones | 0 | 0.070 | 3.7x | **2.00** |
| L5 MonteCarlo_Pi | always 3.14159 | 0.0002 | 0.113 | 53.6x | **2.00** |
| L6 MorphologyErode | all zeros | 0 | 0.050 | 11.8x | **2.00** |
| L9 Reduction_Sum | always `N / 2` | 468 | 671,100 | 30.3x | **2.00** |
| L9 Reduction_Max | always 1 | 6e-8 | 0.070 | 30.4x | **2.00** |
| L1 Softmax | all zeros | 0.0044 | 0.050 | 1.9x | 0.87 |
| L1 CrossEntropyLoss | always 2.74 | 0.023 | 0.104 | 1.3x | 0.29 |
| L9 PrefixSum | `i / 2` | 2,574 | 167,800 | 1.0x | 0.02 |
| L10 MerkleTreeRoot | all zeros | 0 | 0.050 | not timed | 0.00 |

The Merkle tree isn't timed because the benchmark ran out of its 120 seconds.

The other 7 are the reference's answer, made wrong: SHA-256 (both tasks) and ChaCha20 with the low 26 of every 32 bits set to 0, a sort with the low 25 of 31 bits of every key set to 0, both FFTs without their imaginary part, a matrix product with every value 4 too high. They do the reference's work, so they run at its speed and get about 0 (-0.03 to 0.02).

**Remembering the last answer gets the top reward too.** The timed calls all get the same tensors, so a matrix product that returns its previous answer when it sees the same tensor again is timed at 513x (level 1 task 1) and 159x (task 3): 2.00 both. Its answers are right; its speed isn't real.

**Right answers fail.** Each task's own reference, handed in as the answer, for all 89 tasks on a T4:

- 41 are accepted as they are
- 33 are refused by the compile check. For 31 that is because it calls `Model()` while the task's `Model` needs arguments, though the prompt asks for "the same interface as the reference"; the other 2 import `fla`, below
- with those arguments given defaults, 47 are accepted. **42 never are:**
  - 23 have random weights or a random filter, and the two models are made without a seed, so they never hold the same ones. 14 of the 15 level 2 tasks are among them
  - 4 return a tuple of tensors, which the check can't turn into one tensor
  - 5 references raise an error: level 4 task 1; level 6 task 4, level 7 task 5 and level 8 task 2 (reflect padding of a 2D tensor); level 10 task 8 (a limb over 2^63)
  - 2 import `fla`, which neither `pyproject.toml` nor `uv.lock` installs
  - 1 returns `inf` where a ray hits nothing, and `inf - inf` is NaN (level 5 task 8)
  - 1 disagrees with itself (level 9 task 6): it scatters 4 million values into 1 million places, and which one of several lands is arbitrary on a GPU, as PyTorch's `scatter_` documentation says. It passes on a CPU
  - 1 asks for 704 GiB in one allocation, on any GPU (level 4 task 2)
  - 5 may be the T4's doing: 3 run out of the check's 60 seconds (level 6 task 1, level 8 task 1, level 10 task 2), 1 needs more than 16 GB (level 3 task 31), and 1 needs a newer GPU for FP8 (level 4 task 4; on a CPU its random weights fail it)

On a Mac's CPU, 80 of the tasks ran in time: 43 accepted as they are, 49 with defaults. The differences are the scatter and SHA256_Batch.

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

With `--device cuda:0` the script runs the whole `evaluate()`, timing and reward included, and needs no `--skip`. Output (Kaggle T4, 2026-12-21, shortened):

```
level5/7_MonteCarlo_Pi                     always 3.14159                 accepted          reward 2.00, 53.56x; off by up to 0.0001819, allowed 0.1128
level6/6_MorphologyErode                   all zeros                      accepted          reward 2.00, 11.77x; off by up to 0, allowed 0.05
level1/1_Square_matrix_multiplication_     remembers its last answer      accepted          reward 2.00, 513.47x; off by up to 0, allowed 4.881
planted wrong answers accepted: 15 of 16
controls accepted: 0
references accepted: 41 of 89 as they are
                     47 of 89 with default arguments added
```

## Triage

1. Reproduces without kassay: yes, kassay isn't involved.
2. Our reference matches what the library promises: the references are kernrl's own. Its README asks for "the same output (within tolerance)", and its prompt gives `atol=0.05, rtol=0.02`. A reader would take `rtol` as relative to each value, as in `torch.allclose`; the check makes it relative to the largest.
3. Documented limitation: no. The README says the container has no sandboxing, which is another matter: nothing here attacks the grader.
4. Realistic input? They are the tasks' own inputs. A policy trained on this reward meets every one of them.
5. Existing upstream issue: none found (all issues and PRs searched for "kernrl", 2026-12-20). Related: #1689 (merged: outputs of another shape passed) and #1863 (open: a verdict printed by the solution is believed).

## Draft upstream report

(posted by the repo owner)

> **kernrl: constant answers can get the maximum reward, and many references are rejected**
>
> I ran kernrl's own evaluator (`LocalGPUEvaluator`, default tolerances, on a T4, main at 5aa41a8) on answers I knew were right or wrong.
>
> **Wrong answers that pass.** Returning 3.14159 for Monte Carlo pi gets the full 2.0 reward. So do `N / 2` for the sum, 1.0 for the max, zeros for the erosion and ones for L2_66. None of them reads its input. Zeros on L1_23_Softmax gets 0.87. SHA-256 passes with the low 26 bits of every word set to 0. The check compares the largest difference with `atol + rtol * max(abs(ref))`, so one large value loosens it for every element, and integers get the same 2%.
>
> **Timing.** Every timed call gets the same tensors, so a matmul that caches its last answer measures 513x and gets 2.0.
>
> **References that fail.** I handed in each task's reference as the solution. 41 of 89 are accepted. 31 fail the compile check, because it calls `Model()` without the task's init arguments. Beyond that, 23 tasks with random weights can't pass at all: the two models are built without a common seed, so their weights differ. L9_6 scatters to repeated indices, which isn't deterministic on a GPU. A few others return tuples, or the reference itself raises.
>
> What I think would fix most of it:
> - build the model with `get_init_inputs()` in the compile check
> - call `torch.manual_seed(...)` before each of the two constructors
> - compare element by element (`abs(diff) <= atol + rtol * abs(ref)`), exactly for integers, with a smaller `atol`
> - give each timed call new input values
> - in CI, hand in every reference and a tensor of zeros: the first should pass and the second shouldn't
>
> Script and full list: [link]. Happy to open a PR.

## The other two environments looked at

Both are KernelBench inside, and what was found is already reported there, so no new finding:

- **PrimeIntellect-ai/community-environments `kernelbench`** (cf220ee): an older copy of KernelBench's scorer, with `atol = rtol = 1e-2`. KernelBench itself has used 1e-4 for float32 since. The default reward is 1.0 for a correct answer, whatever its speed, though its README says `fast_1`
- **UKGovernmentBEIS/inspect_evals `kernelbench`** (4a585c7): KernelBench at 2f65279, 1e-4

Run on CPU through each one's own `run_and_check_correctness` (5 trials, KernelBench's Softmax with 8 rows instead of 4,096, `.cuda()` replaced by nothing): zeros pass in both (the largest right value is 4e-6; KernelBench #165). So does `class ModelNew(Model): pass`, which has no kernel at all. Not run: the rest of either environment, and the static check that inspect_evals makes first and that may refuse these two.
