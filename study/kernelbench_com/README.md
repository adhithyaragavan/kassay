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

**No results yet.** The runner has been tested on CPU with stand-in kernels only: the published ones need an
NVIDIA GPU. `modal_run.py` runs it on a rented L4, the cheapest GPU with native bf16, under a spending cap, and hasn't been
run either. The kernels were written for an RTX PRO 6000: one that fails is judged on that too before it counts.

A failure is a lead: it is reproduced without kassay and read in the source before it is called a bug
([findings/README.md](../../findings/README.md)). A kernel that fails only on `uneven` inputs relies on something the task doesn't promise (that every
sequence is full, say); its row should say so.

## Already known to the deck's author

From the deck's DEVLOG, so not findings of ours:

- Several MoE kernels size their grid for an equal share of the rows per expert, and "would not survive skewed
  loads". Since 2026-08-07 the deck's check moves some rows between experts, at one shape, and leaves none
  empty. The published kernels are from June.
- Zero points are whole numbers by contract (since 2026-09-24), because several int4 kernels round them.
  `problems/int4_matmul.py` keeps to that.
