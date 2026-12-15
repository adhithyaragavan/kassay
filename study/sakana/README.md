# Re-checking Sakana's AI CUDA Engineer archive (ROADMAP G4)

`sakana.py` samples kernels from the archive, writes each one out as a KernelBench task (the row's
`PyTorch_Code_Functional`) and a torch extension source (its `CUDA_Code`), judges them with
`kassay.judge()` on a GPU, and summarises the verdicts. See the module docstring for the commands.

- `pilot_sample.json`: 20 tasks (10 from each of levels 1 and 2, seed 0), the best "correct" kernel
  of each by Sakana's claimed speedup and a random correct control. Run it with
  `notebooks/sakana_pilot.ipynb` on a T4.
- The full sample (every task of levels 1-2, 189 tasks, 378 rows) comes from the same command without
  `--tasks-per-level`.

Rows are re-derived from the pinned revision, and every sampled row carries its code's sha256, so the
sample, the files and a resumed run are the same everywhere.

## Data and licence

[SakanaAI/AI-CUDA-Engineer-Archive](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive),
by Sakana AI, released under CC-BY-4.0, revision `4edbe8d6d0b417e05aaf8ec7e23f78aecdc5516b`. The
data isn't stored in this repository: `sakana.py fetch` downloads it and checks its sha256.
