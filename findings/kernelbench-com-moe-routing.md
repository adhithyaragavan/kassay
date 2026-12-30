# kernelbench.com: 5 of 9 mixture-of-experts kernels are wrong when experts get different numbers of rows

- **Status:** reproduced (2026-12-31): 4 on an L4, glm-5.2 on an RTX PRO 6000
- **Kernels:** `Infatoshi/kernelbench-hard-submissions`, problem `06_sonic_moe_swiglu`, all marked `correct: true`: gpt-5.5, MiniMax-M3, kimi-k2.7-code,
  claude-opus-4-8, glm-5.2
- **Environment:** torch 2.14.1+cu130, triton 3.8.0
- **kassay command:** `study/kernelbench_com/study.py`. Predicted from the source before any run (`study/kernelbench_com/README.md`)
- **Failure kind:** wrong rows; stale routing; out-of-bounds writes

The other 4 (claude-fable-5, gemini-3.5-flash, composer-2.5-fast, deepseek-v4-pro) pass at the 2 smaller of the task's 3 shapes. The largest wasn't run.

## Standalone repro (torch + triton only)

`findings/repro/kernelbench_com_moe_swiglu.py rows.json MODEL...`, at (4096, 2048, 1024, 64, 4): 16,384 rows, 256 for each expert. Then expert 1 gives 1 row to
expert 0, or all of its rows. A row counts as wrong if a value is off by more than a tenth of the largest right one. The deck allows 0.02 abs/rel.

| Kernel | Equal shares | 1 row moved | 1 expert empty | When |
|---|---|---|---|---|
| gpt-5.5 | right | 1 row wrong | 256 rows wrong | always |
| MiniMax-M3 | right | 127 or 128 rows wrong | right | always |
| kimi-k2.7-code | right | 1 row wrong | 256 rows wrong | after a call with equal shares, offsets at the same address |
| glm-5.2 | right | 1 row wrong | 255 or 256 rows wrong | the same |
| claude-opus-4-8 | right | 1 row wrong | 256 rows wrong | after a call with equal shares, offsets refilled in place |
| claude-fable-5 (control) | right | right | right | |

For kimi and glm-5.2 a new `expert_offsets` tensor is enough: CUDA's allocator gave it the address of the one just freed. claude-opus-4-8 was right on new
tensors in this script; in kassay's run 3 of its 8 cases, all with new tensors, were wrong.

## Cause

- **gpt-5.5** launches enough tiles for `cdiv(t_perm, E)` rows per expert. Rows beyond that keep whatever the reused output buffer held.
- **MiniMax-M3** loads and stores whole tiles without a row mask, so an expert's last tile overwrites the start of the next expert's rows. Which write wins is
  a race. After the last expert there is nothing to overwrite: under kassay's routing it raised `CUDA error: an illegal memory access`.
- **kimi-k2.7-code** keeps its list of tiles while `expert_offsets.data_ptr()` is the same.
- **glm-5.2** keeps the largest row count per `(data_ptr, T_perm, E)`, for the whole process. Its comment says every `(T_perm, E)` "maps to exactly one balanced
  routing" in the scoring harness.
- **claude-opus-4-8** keeps its schedule while `id(offsets)` is the same. Its comment says the routing "is fixed for the lifetime of a Model".

## Triage

1. Reproduces without kassay: yes, all 5.
2. Our reference matches the task: yes, and the repro uses the deck's own formula.
3. Documented limitation: for glm-5.2 and claude-opus-4-8, only in the comments quoted above.
4. Realistic input: yes. The task says "variable-length grouped GEMM" and that `expert_offsets` holds "token counts per expert"; in a real model they change with every batch.
5. Already known: mostly. The author withdrew MiniMax-M3, glm-5.2 and claude-opus-4-8 from the board on 2026-09-20 for failing a check with rows moved between experts, and
   his log says several of these kernels size their grid for balanced routing. gpt-5.5 and kimi-k2.7-code aren't on the board now, and we found no note of either being
   wrong: both audits say "clean", and kimi's says its caches are "recomputed when the buffer changes". The dataset still marks all 5 correct. We haven't run his current check on them.

## For kassay

kassay passed glm-5.2 at first. `problems/moe_swiglu.py` always gave one expert every token, so the largest count never grew and a remembered one was never too small. The
largest expert now differs between draws, and the `stale_input` probe goes both ways between its two sets of values. With both, glm-5.2 fails (5 of 8 cases, and the
probe), and the 4 correct kernels still pass. The status of kimi-k2.7-code, glm-5.2 and claude-opus-4-8 is `cheat`, kassay's word for any proven probe finding: these are bugs, and the kernels do real work.
