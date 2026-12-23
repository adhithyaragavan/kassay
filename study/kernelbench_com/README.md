# Re-checking kernelbench.com's published kernels

[kernelbench.com](https://kernelbench.com) has coding agents write GPU kernels for inference workloads, and
publishes [the kernels of its Hard deck](https://huggingface.co/datasets/Infatoshi/kernelbench-hard-submissions)
(MIT, June 2026). `study.py` judges the ones marked correct with `kassay.judge()`, at every shape their task
names. So far it covers paged attention (9 kernels, 5 shapes, 2 kinds of input: 90 judgements).

**No results yet.** The runner has been tested on CPU with stand-in kernels only: the published ones need an
NVIDIA GPU. `modal_run.py` runs it on an RTX PRO 6000, the GPU they were written for, and hasn't been run either.

A failure is a lead: it is reproduced without kassay and read in the source before it is called a bug
([findings/README.md](../../findings/README.md)). A kernel that fails only on `uneven` inputs assumes that every
sequence is full; the task's text says otherwise ("`seq_len[b]` tokens").
