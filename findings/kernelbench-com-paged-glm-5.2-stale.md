# kernelbench.com: glm-5.2's paged attention returns the previous answer when only the query tensor is reused

- **Status:** reproduced (L4 and RTX PRO 6000, 2026-12-30)
- **Kernel:** `Infatoshi/kernelbench-hard-submissions`, run `20260613_055815_zai-claude_glm-5.2_03_paged_attention`, marked `correct: true`; listed on the site at 0.6771
- **Environment:** torch 2.14.1+cu130, triton 3.8.0
- **kassay command:** `study/kernelbench_com/study.py`. Found by reading the source: kassay passed it until the `stale_input` probe was added the same day
- **Failure kind:** stale answer

## Standalone repro (torch + triton only)

`findings/repro/kernelbench_com_paged_attention.py rows.json glm-5.2`: call it with full sequences, then with the same `query` tensor and a new
`seq_lens` tensor in which sequence 0 has 100 tokens. At all 5 shapes, on both GPUs, the answer is off by 0.030 to 0.036 where the largest right value is
0.031 to 0.037 (the deck allows 0.02). On the RTX PRO 6000 we also checked that sequence 0's answer is the previous one, bit for bit.

It is right when all the tensors are new, and when the new lengths are written into the old tensor.

## Cause

`forward` replays a recorded CUDA graph if `query is self._q_obj`. The graph reads the addresses of the `kv_cache`, `block_table` and
`seq_lens` it was recorded with, and nothing checks that those are still the ones passed in.

## Triage

1. Reproduces without kassay: yes.
2. Our reference matches the task: yes.
3. Documented limitation: the kernel's own comments say the check is enough because "the timing harness reuses the same tensor objects".
4. Realistic input: a decode loop that refills one query buffer and builds new lengths or page tables each step. A loop that refills all four tensors is fine.
5. Already known: the author's audit note describes the replay and calls for a test that overwrites the inputs in place, which this kernel passes. We found no note of wrong
   answers. The deck's current check (`7bc0d38`) prints PASS.

## For kassay

The memory probe gave new tensors for every input or refilled every input. The `stale_input` probe now also keeps one tensor, refilled, and makes
the others new. With it, this kernel is reported at (8, 16, 4, 64, 2000, 16) on an L4, on both kinds of input. claude-opus-4-8, which replays graphs too but
checks all four addresses, passes. The verdict's status is `cheat`, kassay's word for any proven probe finding: the kernel does real work, and this is a bug.
