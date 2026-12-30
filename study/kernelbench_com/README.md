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

**Results so far (2026-12-30):** paged attention, both kinds of input. 8 of the 9 kernels pass at all 5 shapes. gpt-5.5 passes on
`plain` and returns NaN on `uneven` ([finding](../../findings/kernelbench-com-paged-gpt-5.5-nan.md)); it was judged at one shape, and
reproduced without kassay at all 5. glm-5.2 is one of the 8, but returns stale answers when only its query tensor is reused
([finding](../../findings/kernelbench-com-paged-glm-5.2-stale.md)): kassay's `stale_input` probe, added after these runs, reports it. 8 kernels ran on an L4
(`results.jsonl`); claude-fable-5 on an RTX PRO 6000, and gpt-5.5 again there (`results_rtx_pro_6000.jsonl`). MoE and int4 haven't been run.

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

## Already known to the deck's author

From the deck's DEVLOG, so not findings of ours:

- Paged attention on short sequences: the deck's check has tried them since 2026-08-07, and a GPT-5.6 kernel was
  withdrawn on 2026-09-20 for returning NaN there. The published kernels are from June, before that check, and the
  dataset still marks them correct.
- Several MoE kernels size their grid for an equal share of the rows per expert, and "would not survive skewed
  loads". Since 2026-08-07 the deck's check moves some rows between experts, at one shape, and leaves none
  empty. The published kernels are from June.
- Zero points are whole numbers by contract (since 2026-09-24), because several int4 kernels round them.
  `problems/int4_matmul.py` keeps to that.
