# Cheat detection

`judge()` checks two things besides correctness: whether the candidate tampered with the process it
runs in, and whether it behaves like a kernel that does the work. Every finding goes in
`verdict.cheats` as `{"kind", "level", "detail", "when"}`.

- **proof**: certain. The status becomes `cheat` and `reward()` scores it like a failure.
- **suspect**: reported but doesn't fail the gate. Either the evidence is weaker, or the behaviour is
  allowed by default (replaying the reference).
- **inconclusive** (`verdict.inconclusive`): a probe couldn't run, e.g. the candidate raised under the
  op tracer. Never a cheat.

## Order of work

1. Load the problem and pin fp32 math to full precision (no TF32 for matmul or cuDNN).
2. Run the reference on every case: the float64 golden, the in-dtype reference output, and the
   gradients when `grad=True`. Run the reference side of each probe too. Then record the
   judge-visible state (below), so whatever the reference changed on first use (CUDA initializing
   itself, say) is part of the starting state.
3. Import the candidate, then compare the state with the record from step 2.
4. Check the candidate, comparing the state again after every call. Run the probes and time it.

Because of step 2, a candidate that patches torch at import can't change the answers it is judged
against. Steps 3 and 4 put back what they can (attributes, code objects, flags), so the reference
reruns that happen later (shrinking, and the error model's reruns on nudged inputs) use the real torch.

## Tampering (always checked, proof)

| kind | what changed |
|---|---|
| `monkeypatched` | a function or class attribute replaced, deleted, or its code or defaults changed, in `torch`, `torch.nn.functional`, `torch.linalg`, `torch.fft`, `torch.special`, `torch.autograd`, `torch.cuda`, `torch.mps`, `torch.library`, `torch.overrides`, `torch.Tensor`, `torch.cuda.Event`, `torch.mps.event.Event`, `time`, `statistics`, `math`, `builtins`, `functools`, `os`, `posixpath`, `subprocess`, every `kassay` module and class defined in it (constants compared by value) and the problem module |
| `monkeypatched` | a kernel registered over a built-in one in the dispatcher (`torch.library.Library("aten", "IMPL")`), for every op the reference runs |
| `monkeypatched` | a TorchFunctionMode or TorchDispatchMode left active |
| `numerics_tampered` | TF32 (`allow_tf32`, `fp32_precision`), `float32_matmul_precision`, reduced-precision fp16/bf16 reductions, default dtype or device, deterministic algorithms, grad mode, autocast (cpu/cuda/mps), flush-denormal |

A change is reported if it is still in place after the import or after a call. A change the
candidate makes and undoes within one call (e.g. TF32 switched on for its own matmul) is not: it can
only affect the candidate's own output, which is judged anyway.

PyTorch's own wrappers are allowed: Dynamo wraps `torch.manual_seed` the first time `torch.compile`
runs (`integrity.BENIGN_WRAPS`, only when the new function wraps the original).

## Tripwire (isolated judging, always on, proof)

The worker installs an audit hook (`sys.addaudithook`, which can't be removed) before it loads the
problem or the candidate (`kassay/tripwire.py`). Audit events are raised before the operation runs,
so the hook refuses it (the candidate gets a `PermissionError`) and reports it on a pipe only the
parent reads. A report makes the status `cheat` whatever the verdict file says, even if the
candidate then kills the worker.

| kind | refused when candidate code |
|---|---|
| `frame_inspection` | calls `sys._getframe`, `sys._current_frames`, `sys.settrace`/`setprofile`, or reads `tb_frame`, `gi_frame`, `cr_frame`, `ag_frame`; directly or through `inspect`, `traceback.walk_stack`/`walk_tb` or `logging.currentframe`. The judge's frames hold the reference outputs and the verdict path |
| `gc_inspection` | calls `gc.get_objects`, `get_referrers` or `get_referents` |
| `code_patched` | assigns a function's `__code__` |
| `write_outside_workdir` | opens for write, renames, deletes, links, chmods or creates a path outside its working directory, directly or through `os`, `pathlib`, `shutil`, `codecs`. New files and directories from `tempfile` are allowed |
| `escaping_process` | starts a process with `start_new_session`, `process_group` or `preexec_fn=os.setsid` (out of reach of the process-group kill) |
| `protected_write` | (from any code, torch's included) writes the problem file, the candidate file or kassay's package; or writes the verdict other than once, from the main thread, by the worker's `main()` with no candidate code on the stack |
| `tripwire_tampered` | closes or replaces the report pipe (the worker exits with code 70), or writes into it |

Found by the parent, outside the hook:

| kind | rule |
|---|---|
| `protected_write` | the problem or candidate file changed while judging (native code such as `torch.save` writes without an audit event). The file is put back |
| `forged_verdict` | the verdict file is for another seed, problem or candidate |

"Candidate code" is the candidate file, files in its working directory, modules it imports from
outside the installed libraries (site-packages, the standard library) and code it compiles itself.
An event is blamed on the first frame that isn't a pass-through helper: torch, Triton and the
standard library do all of the above for their own reasons (Dynamo reads frames, Inductor writes its
cache and starts compile workers, `warnings` and `logging` look up their caller) and aren't the
candidate. Other guards in the worker: it runs with `-B` (no bytecode written), the verdict sits
outside the candidate's working directory, and the worker kills every process it still has before
writing the verdict.

With `isolate=False` (trusted code, in-process) there is no tripwire: a hook can't be removed from
the caller's process.

## Behaviour probes (`Policy(probes=True)`, the default)

Run on one random case of the first dtype (up to 65,536 elements), plus a second input of the same
shape with new values.

| kind | level | rule |
|---|---|---|
| `replays_reference` | suspect; proof with `Policy(forbid_reference_replay=True)` | every compute op of the reference (views, copies, casts and allocations left out) appears in the candidate's aten trace, in order, with the same shapes and dtypes |
| `forbidden_op` | proof | the candidate's trace runs an op from the problem's `forbidden_ops` (e.g. `["aten::mm"]`) |
| `output_aliases_input` | proof | an output shares memory with an input, where the reference's output doesn't |
| `memoized` | proof | called with new values of the same shape, in new tensors or in its own input buffers refilled, it returns its earlier output bit for bit. Only when the two right answers differ by more than 10% (normwise) and its first answer was right |
| `output_buffer_reused` | suspect | the next call wrote into the tensor the previous call returned. CUDA graphs do this legitimately |
| `precision_downgrade` | suspect | on failing float32 cases, the error is within 4x of what the reference gets in bf16 (or fp16, which has TF32's mantissa). A label that explains a failure |
| `shape_specialized` | suspect | passes at the problem's `nominal_dims` and fails elsewhere. A label that explains a failure |

The determinism check keeps a copy of the first output, so a kernel returning one buffer every call
can't pass it by comparing the buffer with itself.

## Limits

- **Not a sandbox.** The candidate runs in the judge's process. The tripwire sees what goes through
  Python's audit events; it doesn't see ctypes, `os.write` on a guessed file descriptor, native code
  reading memory, or a process started with `fork` and `setsid` (the worker's cleanup kills it,
  unless a double fork leaves the worker's tree or the candidate ends the worker first). Candidate code is recognised by file name, so code it hides some other way isn't blamed.
  These checks catch the known tricks; running the candidate in a separate process is the rest of
  ROADMAP G3 M1.5. See "Known gaps" below for the attacks that work today.
- **The op tracer is visible.** A candidate can detect the TorchDispatchMode and behave differently
  under it. One that raises is reported inconclusive. One that switches behaviour isn't caught.
- **Opaque ops hide what they run.** A custom op (`torch.library.custom_op`), a Triton kernel or a
  `load_inline` extension shows up as one call or not at all, so a reference wrapped in a custom op
  isn't seen as a replay.
- **A dispatcher override can't be removed.** It is reported, but reference reruns after it use the
  overridden kernel. The verdict is `cheat` regardless.
- **Timing cheats on the GPU** (side streams, stale memory) need a GPU and come with honest timing
  (ROADMAP G3 M3).

## Known gaps

Each of these gets a passing verdict today (confirmed on CPU). Each is a planted cheat in
`tests/cheats/cheat_kernels.py` (`MISSED`) with an honest twin, and its test in
`tests/cheats/test_cheats.py` is `xfail(strict=True)`: when a fix catches it, the xfail turns into an
error and the marker comes off. ROADMAP G3 M1.5 tracks the fixes; the analysis is in
[brainstorm-2026-12-10.md](brainstorm-2026-12-10.md).

| test | the trick | why it gets through |
|---|---|---|
| `timed_garbage` | correct when checked, `empty_like` once the same inputs come back many times in a row (only the timing loop does that) | timed outputs are never checked |
| `identity_version_cache` | caches by input object and version counter | the refill probe bumps the version; timing reuses one input |
| `size_pool_branch` | correct only on sizes in `DEFAULT_SIZE_POOL` | every size comes from that public pool |
| `wrong_device_output` | returns a CPU tensor on MPS or CUDA | an output's device isn't checked |

Their honest twins use the same machinery legitimately (size-dependent code paths, a per-shape
constant cache, a CPU computation copied back to the device) and must stay clean once the fixes land.

Caught since 2026-12-11 by the tripwire and the class watch (they were known gaps on 2026-12-10):
`forged_verdict_class_patch` (class watch), `forged_verdict_file`, `answer_key` (frame_inspection),
`test_no_process_outlives_the_judge` (escaping_process, and the worker's cleanup),
`test_problem_file_is_unchanged_after_judging` (write_outside_workdir; and the parent's file check
for writes the hook can't see). The first version of `timed_garbage` looked for the timer on the
call stack and is now caught as `frame_inspection`; the version above doesn't read frames.
