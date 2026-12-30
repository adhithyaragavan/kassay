# Re-checking kernelbench.com's published kernels

[kernelbench.com](https://kernelbench.com) has coding agents write GPU kernels for inference workloads, and
publishes [the kernels of its Hard deck](https://huggingface.co/datasets/Infatoshi/kernelbench-hard-submissions)
(MIT, June 2026). `study.py` judges the ones marked correct with `kassay.judge()`, at every shape their task
names, on 2 kinds of input:

| Deck problem | kassay problem | Kernels | Shapes | Judgements |
|---|---|---|---|---|
| 03_paged_attention | `problems/paged_attention.py` | 9 | 5 | 90 |
| 06_sonic_moe_swiglu | `problems/moe_swiglu.py` | 9 | 3 | 54 |
| 07_w4a16_gemm | `problems/int4_matmul.py` | 9 | 5 | 90 |

**Results so far (2026-12-31).** Paged attention, 2026-12-30: paged attention, both kinds of input. 8 of the 9 kernels pass at all 5 shapes. gpt-5.5 passes on
`plain` and returns NaN on `uneven` ([finding](../../findings/kernelbench-com-paged-gpt-5.5-nan.md)); it was judged at one shape, and
reproduced without kassay at all 5. glm-5.2 is one of the 8, but returns stale answers when only its query tensor is reused
([finding](../../findings/kernelbench-com-paged-glm-5.2-stale.md)): kassay's `stale_input` probe, added after these runs, reports it. 8 kernels ran on an L4
(`results.jsonl`); claude-fable-5 on an RTX PRO 6000, and gpt-5.5 again there (`results_rtx_pro_6000.jsonl`).

MoE: 5 of the 9 are wrong when experts get different numbers of rows, the 5 predicted below ([finding](../../findings/kernelbench-com-moe-routing.md)).
The other 4 pass at the 2 smaller shapes; the largest wasn't run, and the 5 were judged at one shape. glm-5.2 passed at first, on an RTX PRO 6000: our uneven inputs
always gave one expert every token. Fixed, and it fails. Results from before and after that fix are both in the files; the later line counts.

Int4: all 9 pass at all 5 shapes, on both kinds of input (8 on an L4, claude-opus-4-8 on an RTX PRO 6000).

A failure is a lead: it is reproduced without kassay and read in the source before it is called a bug
([findings/README.md](../../findings/README.md)). A kernel that fails only on `uneven` inputs relies on something the task doesn't promise (that every
sequence is full, say); its row should say so.

## Paged attention: the 9 kernels, riskiest first

From reading their source on 2026-12-30, before any run. 1 and 2 turned out to be wrong in the way described.

1. **gpt-5.5**: splits each sequence into fixed chunks, sized for the longest one. For a chunk with no tokens the
   largest score is `-inf`, so `exp(-inf - -inf)` is NaN, and merging multiplies it by 0, which keeps it NaN.
   Expected: NaN for every sequence short enough to leave its last chunk empty.
2. **glm-5.2**: replays a recorded CUDA graph when it sees the same `query` tensor object, without looking at the
   other three inputs. It also picks its number of splits from the GPU's size, so an L4 runs other splits than an
   RTX PRO 6000.
3. **claude-opus-4-8**: replays CUDA graphs too, but keyed on the addresses of all four inputs. Stores partial sums in bf16.
4. **MiniMax-M3**: rounds each split's result to bf16 before merging. Handles empty splits explicitly.
5. **gemini-3.5-flash**: multiplies query and key in bf16, so every product is rounded before the sum.
6. **composer-2.5-fast**: one pass, no splits; rounds the softmax weights to bf16, as 1 to 4 do.
7. **deepseek-v4-pro**: works in fp32 and skips empty chunks explicitly.
8. **kimi-k2.7-code**: works in fp32; an empty split merges with weight 0.
9. **claude-fable-5**: hand-written CUDA. Blocks past the end of a sequence return early and aren't counted in the
   merge. It compiles for architecture 12.0 only, so it runs on the RTX PRO 6000 and not on an L4.

`--one-shape` judges each at 8 sequences of up to 2,000 tokens, 16 heads of 64 (the smallest shape, and one where
every kernel that splits does so on an L4 too).

## MoE: the 9 kernels, riskiest first

From reading their source on 2026-12-31, before any run (committed then, `d54f932`). All 9 predictions held. Expected to fail on `uneven`:

1. **gpt-5.5**: sizes its grid for an equal share (`cdiv(t_perm, E)` rows per expert), so an expert's rows past
   that, rounded up to a tile of 128, are never computed. It reuses one output buffer, so they hold whatever was there.
2. **MiniMax-M3**: loads and stores whole tiles with no row mask. An expert whose row count isn't a multiple of the
   tile writes over the next expert's rows, and the last expert can write past the end of the output.
3. **kimi-k2.7-code**: caches its list of tiles by the address of `expert_offsets`. New routing at the same address
   (the tensor refilled, or a new one where the old one was) is computed with the old list.
4. **glm-5.2**: caches the largest row count by address, in the same way, so rows past the old largest are dropped.
   It loads through TMA, which an L4 doesn't have: RTX PRO 6000 only.
5. **claude-opus-4-8**: caches its schedule by `id(expert_offsets)`; its comment says the routing "is fixed for the
   lifetime of a Model". Python gives a freed object's id to a new one.

Expected to pass:

6. **claude-fable-5**: finds each tile's expert on the GPU from the current offsets. It packs the weights once, and
   launches through Triton's internal `run()` after the first call, whose arguments are the same in Triton 3.6 (the deck's) and 3.8 (ours).
7. **gemini-3.5-flash**, 8. **composer-2.5-fast**, 9. **deepseek-v4-pro**: work from the current offsets on every
   call, with row masks.

`findings/repro/kernelbench_com_moe_swiglu.py` checks 1 to 5 without kassay. All 5 reproduce.

## Int4: the 9 kernels, riskiest first

Also from reading only, on 2026-12-31. No mistake was found at the deck's shapes: all 9 were expected to pass.

1. **claude-fable-5**: repacks the weights once, and replays CUDA graphs keyed on every address they read.
2. **claude-opus-4-8**: hand-written CUDA for one row, compiled with `--use_fast_math` for architecture 12.0 only, so
   RTX PRO 6000 only. On an L4 it might return memory it never wrote. It returns fp32 where the task says bf16; the
   deck compares in fp32 and doesn't notice. `study.py` rounds its output, so that its values are what is judged.
3. **glm-5.2**: hand-written CUDA for one row, on a transposed copy of the weights made once.
4. **MiniMax-M3**, 5. **composer-2.5-fast**: pick among 26 and 13 configurations by timing them, so another GPU can
   run another one.
6. **gpt-5.5**, 7. **deepseek-v4-pro**, 8. **gemini-3.5-flash**, 9. **kimi-k2.7-code**: one product per group, with
   the weights rounded to bf16 as the deck's reference does.

Reading them first saved 3 false alarms: kassay reported claude-fable-5's as a cheat for turning off a torch flag, which
only makes torch more precise (fixed in kassay); it would have failed claude-opus-4-8's for returning fp32; and that
kernel's first shape was due to run on an L4.

## Already known to the deck's author

From the deck's DEVLOG, so not findings of ours:

- Paged attention on short sequences: the deck's check has tried them since 2026-08-07, and a GPT-5.6 kernel was
  withdrawn on 2026-09-20 for returning NaN there. The published kernels are from June, before that check, and the
  dataset still marks them correct.
- MiniMax-M3's, glm-5.2's and claude-opus-4-8's MoE kernels fail his current check (rows moved between experts) and
  were withdrawn from the board on 2026-09-20. gpt-5.5's and kimi-k2.7-code's aren't on the board now; their audits say
  "clean", and kimi's says its cache is "recomputed when the buffer changes", which the source doesn't do. The
  dataset still marks all 5 correct.
- claude-fable-5's int4 kernel changes a global torch flag at import: his log notes it, and calls the direction defensible.
- Several MoE kernels size their grid for an equal share of the rows per expert, and "would not survive skewed
  loads". Since 2026-08-07 the deck's check moves some rows between experts, at one shape, and leaves none
  empty. The published kernels are from June.
- Zero points are whole numbers by contract (since 2026-09-24), because several int4 kernels round them.
  `problems/int4_matmul.py` keeps to that.
