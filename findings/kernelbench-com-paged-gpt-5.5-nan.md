# kernelbench.com: gpt-5.5's paged attention returns NaN for shorter sequences

- **Status:** reproduced (L4 and RTX PRO 6000, 2026-12-30)
- **Kernel:** `Infatoshi/kernelbench-hard-submissions`, run `20260613_044538_codex_gpt-5.5_03_paged_attention`, marked `correct: true`
- **Environment:** torch 2.14.1+cu130, triton 3.8.0
- **kassay command:** `study/kernelbench_com/study.py`, shape (8, 16, 4, 64, 2000, 16)
- **Failure kind:** NaN where the right answer is finite

## What kassay reported

8 of 8 `plain` cases pass (every sequence full). 0 of 8 `uneven` cases pass: 6 of the 8 sequences in each are all NaN.

## Standalone repro (torch + triton only)

`findings/repro/kernelbench_com_paged_attention.py rows.json gpt-5.5`: the deck's own inputs, with one sequence made shorter.

| Shape (B, H, Hkv, D, L, P) | NaN up to | Right from |
|---|---|---|
| 8, 32, 8, 128, 1024, 16 | 768 tokens | 769 |
| 32, 32, 8, 128, 2048, 16 | 1792 | 1793 |
| 4, 64, 8, 128, 4096, 16 | 3840 | 3841 |
| 16, 32, 8, 128, 1535, 16 | 1280 | 1281 |
| 8, 16, 4, 64, 2000, 16 | 1920 | 1921 |

Same on both GPUs. The other sequences in the batch stay right.

## Cause

The kernel cuts every sequence into the same number of chunks (256 tokens, 128 at the last shape). If a chunk has no
tokens, all its scores are `-inf`, so `m = tl.max(scores)` is `-inf` and `tl.exp(scores - m)` is NaN. `_reduce_kernel` gives that
chunk weight `exp(-inf) = 0`, but `NaN * 0` is NaN. The cutoffs above are exactly the start of the last chunk.

## Triage

1. Reproduces without kassay: yes.
2. Our reference matches the task: yes. The task says "a KV cache of `seq_len[b]` tokens", and its `reference.py` cuts each sequence at `seq_lens[b]`.
3. Documented limitation: no. The five shapes in the prompt give one `seq_len` each, and the June check only tried full sequences.
4. Realistic input: yes. Sequences in a served batch rarely have the same length.
5. Already known: **the kind of bug, yes; this kernel, not that we found.** The deck's check has tried short sequences since 2026-08-07, and a GPT-5.6
   kernel was withdrawn on 2026-09-20 for NaN there. We ran both checks on this kernel: June's (`77d02f4`) prints PASS, the current one (`7bc0d38`)
   prints FAIL, "solution contains NaN". The run isn't in the site's `published_runs.json`; the dataset still says correct.
