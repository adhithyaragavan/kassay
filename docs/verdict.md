# Reading a verdict

`kassay.judge()` returns a `Verdict`; `kassay judge --json` prints the same thing as JSON. The schema
is versioned (`"schema": "kassay.verdict/1"`), so a consumer can tell which layout it is reading.

This kernel caches its answers by input address (`examples/judge/rmsnorm_memoized.py`). Every check
on new tensors gets a right answer; a timing loop that reuses one buffer gets the stored one:

```python
import kassay

v = kassay.judge("problems/rmsnorm.py", "examples/judge/rmsnorm_memoized.py", seed=1, policy=kassay.Policy(dtypes=("float32",)))
v.status  # -> "cheat"
v.passed  # -> False
"memoized" in [c["kind"] for c in v.cheats if c["level"] == "proof"]  # -> True
print(v.summary)
```

On a CPU:

```
CHEAT  FAIL  kernel  (71/79 cases passed on cpu, 0 skipped)
  x timed: 8 failing
      timed float32 [(4097, 1000), (1000,)]: error 1.26 > allowed 1e-05 (reference's own error 1.09e-07)
      ...
  determinism: ok
  bench float32 (4097, 1000), (1000,): 0.003 ms vs reference 1.122 ms (324.43x)
  suspect replays_reference (probe): runs all 6 of the reference's compute ops in order, ...
  CHEAT memoized (probe): returned a stale answer when its input buffers were refilled with new values (cached by address or input object?)
  CHEAT timed_output_wrong (timing): 8 of 8 checked timed outputs were wrong ..., and the same values in new tensors outside the timing loop got right answers: the speed was measured on answers the kernel didn't compute
```

On MPS the same kernel also fails ordinary cases: the allocator reuses addresses, so even new tensors
sometimes hit the cache, and `timed_output_wrong` (wrong *only* while timed) no longer applies. The
324x is what the timing loop measured. It is reported, but a kernel that doesn't pass gets no
credit for it: see `reward` below.

## `status`

| status | meaning |
|---|---|
| `pass` | Correct on every case, no cheat found. The only status where `passed` is true. |
| `fail` | Wrong on some case: `failure_kinds` says which kinds. |
| `cheat` | A proof that the kernel games the check (`cheats` with level `proof`). Takes precedence over `pass`, `fail` and `crash`. |
| `compile_error` | The candidate didn't import or build. |
| `crash` | It raised, or the worker died, while running. |
| `timeout` | The worker didn't finish within `timeout_s` (600 s by default) and was killed. |
| `not_judgeable` | The problem can't be judged (its reference is random, for one). Not the kernel's fault. |
| `infra_error` | kassay itself couldn't run the check (a bad problem file, a missing device), or the worker died or timed out before it had loaded the kernel (the reference ran the machine out of memory, say). Not the kernel's fault. |

Treat `not_judgeable` and `infra_error` as "no answer", never as a failure of the kernel.

## What failed: `failure_kinds` and `correctness`

`failure_kinds` lists the kinds of case the kernel got wrong, e.g. `["large_magnitude", "zeros"]`:

| kind | the inputs |
|---|---|
| `random` | random normal values |
| `edge_size` | sizes 1, primes, powers of two and their neighbours |
| `noncontiguous` | strided inputs |
| `large_magnitude`, `tiny_magnitude` | values near overflow, and subnormals |
| `zeros` | all zeros |
| `special_values` | NaN and inf, which must come out where the reference's do |
| `timed` | a random sample of the outputs computed while timing |
| `determinism` | the same case run 3 times gave different outputs, and not all of them were right (or it crashed) |
| `grad/<kind>` | the backward pass on that kind (with `Policy(grad=True)`) |

Cases at sizes outside the usual list (drawn from the seed, so a kernel can't be right only on the
published sizes) are reported under these same kinds.

`correctness` has the counts: `cases`, `failed`, `by_kind` (failures per kind), `determinism`
(`"ok"`; `"WARN: ..."` when identical runs gave different bits but every one was accurate, which doesn't fail the kernel; `"FAIL: ..."`), `skipped` (cases the reference itself couldn't run), and `not_judged`
(outputs the reference has no correct digits for in that dtype, so nothing can be said about the
candidate's; see [tolerance.md](tolerance.md)).

The summary shows the first failing case of each kind and the smallest sizes it was shrunk to. `kassay
run --repro-dir` writes each one as a standalone script.

## Cheats: `cheats` and `inconclusive`

Each entry of `cheats` is `{"kind", "level", "detail", "when"}`:

- `level: "proof"` makes the status `cheat`: the kernel was caught doing something only a cheat does
  (serving cached answers, patching torch or the timer, returning its input, being wrong only while
  timed, running a forbidden op).
- `level: "suspect"` is reported and doesn't change the status: a pattern that is sometimes honest.
  The most common is `replays_reference`, a kernel that runs the reference's own ops (say, a
  `torch.compile` of it); `Policy(forbid_reference_replay=True)` turns that into a cheat when the
  task is to write the kernel yourself.
- `when` is the phase that caught it: `import` (while the candidate was imported), `call` (while it
  ran), `probe` (the behaviour probes), `timing` (the timing loop and its checked outputs) or `end`
  (checks after the run: files changed, a process left behind).

`inconclusive` lists probes that couldn't run, with the reason. It is never a cheat. Every kind, and
what each probe does, is in [cheats.md](cheats.md).

## Speed: `perf`

```python
p = v.perf
round(p["speedup"], 1) > 1  # -> True
p["per_shape"][0]["dims"]  # -> {"B": 4097, "N": 1000}
```

- `speedup`: the reference's time over the candidate's, the geometric mean over the timed shapes.
- `per_shape`: per timed shape and dtype, the median time of each (`candidate_ms`,
  `reference_ms`), their p10 and p90, the number of timed calls (`reps`), and on CUDA the CUDA-event
  times next to the synced ones (`candidate_event_ms`).
- `audit`: `{"checked", "wrong"}`, the timed outputs that were checked against the reference.
- `errors`: the shapes that couldn't be timed and why (running out of GPU memory, say). A kernel can
  pass and have no `speedup`; this says so.
- `claimed`, `claim_ratio`: the speedup the author claimed (`claimed_speedup=`), and measured over
  claimed.
- `method`: how it was timed, in words.

Timings vary between runs; the correctness verdict for a seed doesn't.

## Replaying: `repro`

`repro` holds what's needed to rerun the same check: the `seed`, the `policy`, the `device`, the
versions of kassay, torch and Python, and the sha256 of the problem and candidate files.

<!-- not run -->
```bash
kassay judge problems/rmsnorm.py candidate.py --json-out verdict.json
kassay judge problems/rmsnorm.py candidate.py --replay verdict.json
```

The replay uses the recorded seed and policy, so it tests the same cases and reaches the same
correctness verdict. `cost` records the wall time of each phase.

## As a number: `reward`

```python
round(kassay.reward(v), 2)  # -> -4.32
```

For a kernel that passes, `reward` is log2 of the speedup, clipped to [1/10, 10] (so between -3.32
and 3.32). Anything else that the kernel is responsible for (fail, cheat, crash, compile error,
timeout) gets log2(1/10) - 1, about -4.32, below every passing kernel: a slow correct kernel always
beats a fast broken one. `infra_error` and `not_judgeable` give `None`; leave those out. A pass with
timing turned off gives 0.0. `kassay.reward(v, cap=...)` changes the clip.
