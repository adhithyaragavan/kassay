# kassay: notes for Claude

How to work is in CONTRIBUTING.md; what to work on is in ROADMAP.md.

- A false positive (a correct kernel reported as failing) is the worst bug this project can have. Investigate it before anything else. Never loosen a tolerance to hide one without writing down why.
- Never call something a bug in another library until it reproduces without kassay and the reference has been checked against that library's docs (findings/README.md).
- No Claude co-author trailers or "Generated with Claude Code" footers in commits or PRs.
- Pushing code the owner asked for is fine. Anything that speaks for the owner (issues, comments, PRs on other repos, upstream reports) is drafted and handed over, never posted. Keep drafts short and human.
- The owner works on a Mac (CPU + MPS, no CUDA). GPU runs happen on a Colab/Kaggle T4 (no native bf16) through the notebooks. Say plainly what was only checked on CPU/MPS.
