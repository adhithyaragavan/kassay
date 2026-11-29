# Findings

Every failure kassay reports against someone else's code is a **lead**, not a bug, until it passes the steps below. One file per lead: `findings/<library>-<op>-<short-name>.md`, copied from [TEMPLATE.md](TEMPLATE.md).

## Triage steps (in order, stop at the first "no")

1. **Reproduce standalone.** Write a script that uses only `torch` and the library (no kassay) and shows the wrong result. If it doesn't reproduce, it's a kassay bug: file it here and fix it.
2. **Check the reference.** Is our reference actually what the library promises to match? Read the library's docs, docstring and tests. If our reference is wrong, fix the reference.
3. **Check whether it's documented.** Unsupported dtypes, contiguity requirements and known limitations are not bugs. Note them and move on.
4. **Check whether it matters.** Could this input happen in a real model (size, dtype, layout, value range)? Write down when it would happen.
5. **Search upstream.** Look for an existing issue or PR before writing a new one.
6. **Draft the report.** Short, with the standalone repro, expected vs actual, environment (GPU, torch, triton, library versions). The draft goes to the repo owner, who posts it.

## Status values

`lead` → `reproduced` → `confirmed` (maintainer agreed) / `fixed` (fix merged) / `not-a-bug` (with the reason) / `kassay-bug`

`not-a-bug` findings stay in this folder. They're evidence that kassay's triage is honest.
