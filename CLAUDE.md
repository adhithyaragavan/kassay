# kassay: notes for Claude

Read ROADMAP.md and CONTRIBUTING.md first. They define what to work on and how.

## Working rules

- Work on the lowest unfinished goal in ROADMAP.md unless asked otherwise. Say which goal a change serves.
- Test first: a failing test before the fix. New checks need a planted-bug kernel and a correct kernel.
- Run `make check` before every commit. Never claim something works without having run it. Say plainly what was only verified on CPU/MPS and still needs a GPU.
- A false positive (correct kernel reported as failing) is the worst bug this project can have. Investigate it before anything else, and never "fix" it by loosening tolerances without documenting why.
- Update ROADMAP.md checkboxes and CHANGELOG.md in the same commit as the change.

## Git and GitHub

- No Claude co-author trailers or "Generated with Claude Code" footers in commits or PRs.
- Pushing code the owner asked for is fine. Anything that speaks for the owner (issues, PR descriptions on other repos, comments, upstream bug reports) is drafted and handed over, never posted directly. Keep drafts short and human.

## Findings about other projects

Follow findings/README.md exactly. Never call something a bug in another library until it reproduces without kassay and the reference has been checked against that library's docs.

## Environment

- Owner develops on a Mac (CPU + MPS, no CUDA). GPU work runs on Colab/Kaggle T4 via notebooks/gpu_session.ipynb; T4 has no native bf16.
- `make dev` sets up `.venv`.
