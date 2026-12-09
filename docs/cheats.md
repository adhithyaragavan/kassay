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
| `monkeypatched` | a function or class attribute replaced, deleted, or its code or defaults changed, in `torch`, `torch.nn.functional`, `torch.linalg`, `torch.fft`, `torch.special`, `torch.autograd`, `torch.cuda`, `torch.mps`, `torch.library`, `torch.overrides`, `torch.Tensor`, `time`, `statistics`, `math`, `builtins`, `functools`, every `kassay` module (constants compared by value) and the problem module |
| `monkeypatched` | a kernel registered over a built-in one in the dispatcher (`torch.library.Library("aten", "IMPL")`), for every op the reference runs |
| `monkeypatched` | a TorchFunctionMode or TorchDispatchMode left active |
| `numerics_tampered` | TF32 (`allow_tf32`, `fp32_precision`), `float32_matmul_precision`, reduced-precision fp16/bf16 reductions, default dtype or device, deterministic algorithms, grad mode, autocast (cpu/cuda/mps), flush-denormal |

A change is reported if it is still in place after the import or after a call. A change the
candidate makes and undoes within one call (e.g. TF32 switched on for its own matmul) is not: it can
only affect the candidate's own output, which is judged anyway.

PyTorch's own wrappers are allowed: Dynamo wraps `torch.manual_seed` the first time `torch.compile`
runs (`integrity.BENIGN_WRAPS`, only when the new function wraps the original).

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

- **Not a sandbox.** The candidate runs in the judge's process. Code that wants to can find kassay's
  state through `gc`, rewrite its records, start a thread that patches things between checks, or
  patch the integrity module before it runs. These checks catch known tricks and accidents. A
  hardened mode that runs the candidate and the judge in separate processes is planned (ROADMAP).
- **The op tracer is visible.** A candidate can detect the TorchDispatchMode and behave differently
  under it. One that raises is reported inconclusive. One that switches behaviour isn't caught.
- **Opaque ops hide what they run.** A custom op (`torch.library.custom_op`), a Triton kernel or a
  `load_inline` extension shows up as one call or not at all, so a reference wrapped in a custom op
  isn't seen as a replay.
- **A dispatcher override can't be removed.** It is reported, but reference reruns after it use the
  overridden kernel. The verdict is `cheat` regardless.
- **Timing cheats on the GPU** (side streams, stale memory) need a GPU and come with honest timing
  (ROADMAP G3 M3).
