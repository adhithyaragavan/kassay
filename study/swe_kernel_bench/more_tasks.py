"""The other 16 tasks with a PyTorch source that suit a T4, in the form tasks.py runs. Eight are Triton, eight are CUDA C++.

Each entry of MORE is (task, argument names, draw or specs, fixed arguments, dtypes, adapt, reference). `adapt` turns the
tensors kassay passes into the task's own arguments, with fresh copies of whatever the kernel writes in place. `reference`
is None when the task's PyTorch source can be used as it is, which needs it to compute in the precision it is given.
"""

import random

import torch

from kassay import T

I32, I64 = torch.int32, torch.int64
F32, F16 = [torch.float32], [torch.float16]


def _gen(seed):
    return torch.Generator().manual_seed(seed), random.Random(seed)


def _lengths(r, pairs, top, low=0):
    """2 * pairs lengths in [low, top], different in every draw, always with the same sum (so shapes stay the same)."""
    first = [r.randint(low, top) for _ in range(pairs)]
    return [n for f in first for n in (f, top + low - f)]


def _ptr(lengths):
    return torch.tensor([0, *lengths]).cumsum(0).to(I32)


def _wide(t):
    return t.to(torch.promote_types(t.dtype, torch.float32))


# FlashInfer 1025: pad the rows of a ragged tensor to a multiple, and pack them again


def pad(seed, dim=100, low=1):
    g, r = _gen(seed)
    ptr = _ptr(_lengths(r, 4, 70, low))
    return [torch.randn(int(ptr[-1]), dim, generator=g), ptr]


def pack(seed, dim=100, low=1, multiple=16):
    g, r = _gen(seed)
    lengths = _lengths(r, 4, 70, low)
    room = _ptr([-(-n // multiple) * multiple for n in lengths])
    return [torch.randn(4 * 96 * 2, dim, generator=g), room, _ptr(lengths)]  # the padding holds random values, not 0


# vLLM 39458: one row per decoded token


def uniform_decode(seed, reqs=5, steps=4, width=1100):
    g, _ = _gen(seed)
    return [torch.randint(steps, 9000, (reqs,), generator=g, dtype=I32), torch.randint(0, 10**6, (reqs, width), generator=g, dtype=I32)]


def uniform_decode_args(a, steps=4):
    lens, table = a["seq_lens"], a["block_table"]
    reqs, total, dev = len(lens), len(lens) * steps, lens.device
    out = dict(a, decode_lens=torch.full((reqs,), steps, dtype=I32, device=dev), decode_lens_cpu=torch.full((reqs,), steps, dtype=I32))
    out.update(
        query_start_loc=torch.arange(0, total, steps, dtype=I32, device=dev), arange_buffer=torch.arange(total, dtype=I32, device=dev)
    )
    for s in "ab":
        out[f"decode_seq_lens_buffer_{s}"] = torch.zeros(total + 9, dtype=I32, device=dev)
        out[f"expanded_block_table_buffer_{s}"] = torch.zeros(total + 9, table.shape[1], dtype=I32, device=dev)
        out[f"decode_lens_buffer_{s}"] = torch.zeros(total + 9, dtype=I32, device=dev)
    return dict(out, num_decodes=reqs, num_decode_tokens=total, max_decode_len=steps)


# vLLM 14930: speculative decoding. A request of length 0 has no draft tokens


def greedy(seed, vocab=500, top=5):
    g, r = _gen(seed)
    counts = [top, *_lengths(r, 4, top)]
    logits = torch.randn(sum(counts) + len(counts), vocab, generator=g)
    ends = torch.tensor([n + 1 for n in counts]).cumsum(0) - 1  # each request's last row is the bonus token's
    rows = torch.ones(len(logits), dtype=torch.bool).index_fill_(0, ends, False)
    best = logits[rows].argmax(-1)
    wrong = torch.rand(len(best), generator=g) < 0.25
    return [logits, torch.where(wrong, (best + 1) % vocab, best).to(I32), torch.tensor(counts, dtype=I32)]


def greedy_args(a):
    logits, draft, counts = a["logits"], a["draft"], a["counts"].tolist()
    ends = torch.tensor([n + 1 for n in counts], device=logits.device).cumsum(0) - 1
    rows = torch.ones(len(logits), dtype=torch.bool, device=logits.device).index_fill_(0, ends, False)
    return dict(
        draft_token_ids_list=[x.tolist() for x in draft.cpu().split(counts)],
        draft_token_ids=draft,
        num_draft_tokens=counts,
        max_spec_len=max(counts),
        cu_num_draft_tokens=a["counts"].cumsum(0).to(I32),
        target_probs=logits[rows].contiguous(),
        flat_target_probs=logits,
        bonus_token_ids=logits[ends].argmax(-1).to(I32),
    )


def recover(seed, ngram=False, vocab=500, top=4):
    """The answer is one index, the largest of prob / q. Rows where the best two are within 1e-3 of each other are redrawn:
    there the index is a matter of rounding, and a mismatch would say nothing."""
    g, r = _gen(seed)
    counts = [top, *_lengths(r, 3, top)]
    n, owner = sum(counts), torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    while True:
        target, draft = (torch.softmax(2 * torch.randn(n, vocab, generator=g), -1) for _ in range(2))
        q, ids = torch.empty(len(counts), vocab).exponential_(generator=g), torch.randint(0, vocab, (n,), generator=g, dtype=I32)
        left = target.double().scatter(1, ids[:, None].long(), 0) if ngram else (target.double() - draft.double()).clamp(min=0)
        best = (left / q[owner].double()).topk(2, -1).values
        if (best[:, 1] < best[:, 0] * (1 - 1e-3)).all():
            return [target, q, ids, torch.tensor(counts, dtype=I32), *([] if ngram else [draft])]


def recover_args(a):
    target, counts, ids, draft = a["target"].clone(), a["counts"], a["ids"], a.get("draft")  # target is written and restored
    dev, n, steps, vocab = target.device, counts.long(), int(counts.max()), target.shape[1]
    ends, position = n.cumsum(0), torch.arange(steps, device=dev)
    valid, flat = position[None] < n[:, None], (ends - n)[:, None] + position[None]
    ids_2d = torch.full((len(n), steps), -1, dtype=I64, device=dev)
    ids_2d[valid] = ids.long()
    target_3d = torch.zeros(len(n), steps + 1, vocab, dtype=target.dtype, device=dev)
    target_3d[:, :steps][valid] = target
    draft_3d = None
    if draft is not None:
        draft_3d = torch.zeros(len(n), steps, vocab, dtype=target.dtype, device=dev)
        draft_3d[valid] = draft
    return dict(
        draft_token_ids_2d=ids_2d,
        draft_probs_3d=draft_3d,
        target_probs_3d=target_3d,
        valid_mask=valid,
        flat_index=flat,
        draft_token_ids=ids,
        draft_probs=draft,
        target_probs=target,
        cu_num_draft_tokens=ends.to(I32),
        num_draft_tokens=counts.tolist(),
        max_spec_len=steps,
        q=a["q"],
    )


# TransformerEngine 2790/e3: mHC's scaling, forward and backward. The source casts to fp32, so it is written out again


def mhc(seed, m=300):
    g, _ = _gen(seed)
    x = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return [x(m, 32), x(3), x(1, 24), x(m).abs() + 1, x(m, 32)]


def mhc_reference(H_padded, alpha, beta, ms, grad_out, n):
    N, eps = 2 * n + n * n, torch.finfo(torch.float32).eps
    with torch.enable_grad():
        h, a, b, m = (_wide(t).detach().requires_grad_(True) for t in (H_padded[:, :N], alpha, beta, ms))
        by_part = torch.cat([a[0].expand(n), a[1].expand(n), a[2].expand(n * n)])
        z = h * by_part / torch.sqrt(m + eps)[:, None] + b
        pre, post, res = torch.sigmoid(z[:, :n]), 2 * torch.sigmoid(z[:, n : 2 * n]), z[:, 2 * n :]
        grads = torch.autograd.grad(torch.cat([pre, post, res], -1), (h, a, b, m), _wide(grad_out[:, :N]))
    return tuple(t.detach().to(H_padded.dtype) for t in (pre, post, res, *grads))


# TensorRT-LLM 12642/e1: causal attention over a paged cache. The source ignores the cache, so this is written out again


def context(seed, uneven=False, b=4, heads=8, kv_heads=2, dim=64, page=16):
    """uneven: a cached prefix, prompts of different lengths, pages in a random order, random values in unused slots."""
    g, r = _gen(seed)
    new = _lengths(r, b // 2, 150, 1) if uneven else [75] * b
    old = _lengths(r, b // 2, 60) if uneven else [0] * b
    pages = [-(-(n + o) // page) for n, o in zip(new, old)]
    slots = b * 14 + 5
    order = torch.randperm(slots, generator=g) if uneven else torch.arange(slots)
    q = torch.randn(sum(new), heads, dim, generator=g)
    cache = torch.randn(slots, 2, kv_heads, page, dim, generator=g)
    return [q, cache, order.to(I32), _ptr(new), _ptr(pages), torch.tensor([n + o for n, o in zip(new, old)], dtype=I32)]


def context_args(a):
    q, page, total = a["q"], a["kv_cache"].shape[3], a["seq_len_with_cache"]
    return dict(a, k=q[:, : a["kv_cache"].shape[2]], v=None, kv_last_page_len=((total - 1) % page + 1).to(I32))


def context_reference(q, kv_cache, kv_indices, qo_indptr, kv_indptr, seq_len_with_cache, sm_scale, **_):
    out = torch.empty_like(q)
    share = q.shape[1] // kv_cache.shape[2]
    for s, total in enumerate(seq_len_with_cache.tolist()):
        a, b = qo_indptr[s : s + 2].tolist()
        i, j = kv_indptr[s : s + 2].tolist()
        kv = kv_cache[kv_indices[i:j].long()].permute(1, 2, 0, 3, 4).flatten(2, 3)[:, :, :total]  # 2, kv_heads, total, dim
        k, v = _wide(kv).repeat_interleave(share, 1)
        logits = _wide(q[a:b]).transpose(0, 1) @ k.transpose(1, 2) * sm_scale
        first = total - (b - a)  # the first new token's position
        seen = torch.arange(total, device=q.device)[None] <= torch.arange(first, total, device=q.device)[:, None]
        out[a:b] = (torch.softmax(logits.masked_fill(~seen, float("-inf")), -1) @ v).transpose(0, 1).to(q.dtype)
    return out


# vLLM 29703: sampling penalties. The source needs a CUDA op, so this is written out again


def penalties(seed, reqs=9, vocab=9000):
    """Every request has its own penalties here (one in three has none of a kind); in the workloads all are the same."""
    g, _ = _gen(seed)
    seen = lambda: torch.randint(0, 40, (2 * reqs, vocab), generator=g, dtype=I32).sub_(36).clamp_(min=0)  # noqa: E731
    some = lambda off, lo, hi: torch.where(torch.rand(reqs, generator=g) < 1 / 3, off, lo + (hi - lo) * torch.rand(reqs, generator=g))  # noqa: E731
    slots = torch.randperm(2 * reqs, generator=g)[:reqs].to(I32)
    return [
        5 * torch.randn(reqs, vocab, generator=g),
        slots,
        seen(),
        seen(),
        some(1.0, 0.5, 2.0),
        some(0.0, -2.0, 2.0),
        some(0.0, -2.0, 2.0),
    ]


def penalties_args(a):
    return dict(a, logits=a["logits"].clone(), prompt_token_ids=None, output_token_ids=None)


def penalties_reference(
    logits, idx_mapping, prompt_bin_counts, output_bin_counts, repetition_penalty, frequency_penalty, presence_penalty, **_
):
    rows = idx_mapping.long()
    prompt, output = prompt_bin_counts[rows], output_bin_counts[rows]
    rep = torch.where((prompt > 0) | (output > 0), repetition_penalty[:, None], torch.ones_like(logits))
    out = torch.where(logits > 0, logits / rep, logits * rep)
    return out - frequency_penalty[:, None] * output - presence_penalty[:, None] * (output > 0)


# The CUDA ones


def future_ids(seed, n=1001, size=8192):
    g, _ = _gen(seed)
    return [torch.randint(-size + 1, 50000, (n,), generator=g), torch.randint(0, 50000, (size,), generator=g)]


def advance(seed, seqs=300, queries=290, width=24, block=16):
    g, _ = _gen(seed)
    ids = lambda n: torch.randint(0, 32000, (n,), generator=g)  # noqa: E731
    lens = torch.randint(1, width * block, (seqs,), generator=g, dtype=I32)
    return [ids(seqs), ids(queries)[:, None], ids(seqs), lens, ids(seqs), torch.randint(0, 4096, (seqs, width), generator=g, dtype=I32)]


def advance_args(a):
    return {k: v.clone() for k, v in a.items()} | dict(num_seqs=len(a["seq_lens"]), num_queries=len(a["sampled_token_ids"]), block_size=16)


def gather(seed, starts=False, b=6, entry=130, block=16, blocks=64):
    g, r = _gen(seed)
    table = torch.stack([torch.randperm(blocks, generator=g) for _ in range(b)]).to(I32)
    first = torch.tensor([r.randint(0, 200) if starts else 0 for _ in range(b)], dtype=I32)
    return [torch.randn(blocks, block, entry, generator=g), table, _ptr(_lengths(r, b // 2, 300)), first]


def gather_args(a):
    cache = a["src_cache"]
    dst = torch.zeros(int(a["cu_seq_lens"][-1]), cache.shape[2], dtype=cache.dtype, device=cache.device)
    return dict(a, dst=dst, batch_size=len(a["cu_seq_lens"]) - 1)


def mla_append(seed, uneven=False, b=6, page=16, pages=5):
    """uneven: pages in a random order, and new tokens that start anywhere in a sequence. The caches hold random values."""
    g, r = _gen(seed)
    slots = b * pages
    new = _lengths(r, b // 2, 40, 1)
    at = [r.randint(0, page * pages - n) if uneven else 0 for n in new]
    order = torch.randperm(slots, generator=g) if uneven else torch.arange(slots)
    rows = torch.repeat_interleave(torch.arange(b), torch.tensor(new))
    where = torch.cat([torch.arange(p, p + n) for p, n in zip(at, new)])
    n, x = sum(new), lambda *s: torch.randn(*s, generator=g)
    return [x(n, 512), x(n, 64), rows.to(I32), where.to(I32), x(slots, page, 512), x(slots, page, 64), order.to(I32), _ptr([pages] * b)]


def mla_append_args(a):
    last = torch.full((len(a["kv_indptr"]) - 1,), 16, dtype=I32, device=a["kv_indptr"].device)
    return dict(a, ckv_cache=a["ckv_cache"].clone(), kpe_cache=a["kpe_cache"].clone(), kv_last_page_len=last)


def rope(seed, n=77, heads=6, kv_heads=2, dim=128):
    g, _ = _gen(seed)
    return [
        torch.randn(n, heads, dim, generator=g),
        torch.randn(n, kv_heads, dim, generator=g),
        torch.randint(0, 4096, (n,), generator=g, dtype=I32),
    ]


def rope_args(a):  # the tables are fp32 in the task, so they are fp32 for the reference too
    dim = a["q"].shape[-1]
    freqs = 1.0 / (1e4 ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.arange(4096).float()[:, None] * torch.cat([freqs, freqs])
    return dict(a, cos_cache=angles.cos().to(a["q"].device), sin_cache=angles.sin().to(a["q"].device))


def rmsnorm_bwd_reference(dz, x, rsigma, gamma):
    dz_, x_, rs, g = _wide(dz), _wide(x), _wide(rsigma)[:, None], _wide(gamma)
    y, dy = x_ * rs, g * dz_
    return (rs * (dy - (dy * y).mean(-1, keepdim=True) * y)).to(x.dtype), (dz_ * y).sum(0).to(gamma.dtype)


def sample_prob(seed, one_hot=False, rows=13, d=8200):
    """one_hot: as in the workloads, where the random number can't matter. Otherwise u is put well inside the interval of a
    token with a probability above 1e-3: at the edge of one, the index is a matter of how the sum was rounded."""
    g, _ = _gen(seed)
    if one_hot:
        return [torch.nn.functional.one_hot(torch.randint(0, d, (rows,), generator=g), d).float(), torch.rand(rows, generator=g)]
    p = torch.softmax(3 * torch.randn(rows, d, generator=g), -1)
    token = torch.multinomial(p * (p > 1e-3), 1, generator=g)
    inside = 0.25 + 0.5 * torch.rand(rows, 1, generator=g)
    p64 = p.double()
    return [p, (p64.cumsum(-1).gather(1, token) - inside * p64.gather(1, token)).squeeze(1).float()]


def one_query(seed, tokens=7, heads=3, dim=64, block=16, blocks=40, top=150):
    g, r = _gen(seed)
    lens = torch.tensor([top, *(r.randint(1, top) for _ in range(tokens - 1))], dtype=I32)
    table = torch.randint(0, blocks, (tokens, -(-top // block)), generator=g, dtype=I32)
    x = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return [x(tokens, heads, dim), x(blocks, heads, dim // 8, block, 8), x(blocks, heads, dim, block), table, lens]


MHC = [T("M", 32), T(3, allow_noncontiguous=False), T(1, 24), T("M", low=0.1, high=10.0), T("M", 32)]  # alpha is read as contiguous
RMS = [T("M", "N"), T("M", "N"), T("M", low=0.1, high=10.0, dtype=torch.float32), T("N")]
CONTEXT = "q kv_cache kv_indices qo_indptr kv_indptr seq_len_with_cache"
PENALTIES = "logits idx_mapping prompt_bin_counts output_bin_counts repetition_penalty frequency_penalty presence_penalty"
ADVANCE = "input_tokens sampled_token_ids input_positions seq_lens slot_mapping block_tables"
GATHER = "src_cache block_table cu_seq_lens seq_starts"
MLA = "append_ckv append_kpe batch_indices positions ckv_cache kpe_cache kv_indices kv_indptr"
ONE_QUERY = "query key_cache value_cache block_tables context_lens"

MORE = {
    "pad": ("flashinfer-ai_flashinfer/1025/e0", "ragged_tensor indptr", pad, {"multiple_of": 32}, F16, None, None),
    "pad+": (
        "flashinfer-ai_flashinfer/1025/e0",
        "ragged_tensor indptr",
        lambda s: pad(s, low=0),
        {"multiple_of": 32},
        F16,
        None,
        None,
    ),  # empty rows
    "pack": ("flashinfer-ai_flashinfer/1025/e1", "padded_tensor padded_indptr original_indptr", pack, {}, F16, None, None),
    "pack+": (
        "flashinfer-ai_flashinfer/1025/e1",
        "padded_tensor padded_indptr original_indptr",
        lambda s: pack(s, low=0),
        {},
        F16,
        None,
        None,
    ),
    "uniform_decode": ("vllm-project_vllm/39458/e0", "seq_lens block_table", uniform_decode, {}, F32, uniform_decode_args, None),
    "greedy": ("vllm-project_vllm/14930/e1", "logits draft counts", greedy, {}, F32, greedy_args, None),
    "recover": ("vllm-project_vllm/14930/e2", "target q ids counts draft", recover, {}, F32, recover_args, None),
    "recover_ngram": ("vllm-project_vllm/14930/e2", "target q ids counts", lambda s: recover(s, True), {}, F32, recover_args, None),
    "mhc": ("NVIDIA_TransformerEngine/2790/e3", "H_padded alpha beta ms grad_out", mhc, {"n": 4}, F32, None, mhc_reference),
    "mhc+": (
        "NVIDIA_TransformerEngine/2790/e3",
        "H_padded alpha beta ms grad_out",
        MHC,
        {"n": 4},
        F32,
        None,
        mhc_reference,
    ),  # any value, strided
    "context": ("NVIDIA_TensorRT-LLM/12642/e1", CONTEXT, context, {"sm_scale": 0.125}, F16, context_args, context_reference),
    "context+": (
        "NVIDIA_TensorRT-LLM/12642/e1",
        CONTEXT,
        lambda s: context(s, True),
        {"sm_scale": 0.125},
        F16,
        context_args,
        context_reference,
    ),
    "penalties": ("vllm-project_vllm/29703/e0", PENALTIES, penalties, {}, F32, penalties_args, penalties_reference),
}
# These need nvcc as well as a GPU (cuda_home.sh)
CUDA = {
    "future_ids": ("sgl-project_sglang/20976/e0", "input_ids future_token_ids_map", future_ids, {}, F32, lambda a: dict(a, input_ids=a["input_ids"].clone()), None),
    "advance": ("vllm-project_vllm/6338/e0", ADVANCE, advance, {}, F32, advance_args, None),
    "advance+": (  # more rows than 256 per SM: 10,240 on a T4
        "vllm-project_vllm/6338/e0", ADVANCE, lambda s: advance(s, 12000, 11990), {}, F32, advance_args, None),
    "gather": ("vllm-project_vllm/23791/e1", GATHER, gather, {}, F32, gather_args, None),
    "gather+": ("vllm-project_vllm/23791/e1", GATHER, lambda s: gather(s, True), {}, F32, gather_args, None),  # starts anywhere in a block
    "mla_append": ("flashinfer-ai_flashinfer/888/e0", MLA, mla_append, {}, F16, mla_append_args, None),
    "mla_append+": ("flashinfer-ai_flashinfer/888/e0", MLA, lambda s: mla_append(s, True), {}, F16, mla_append_args, None),
    "rope": ("flashinfer-ai_flashinfer/585/e0", "q k pos_ids", rope, {}, F16, rope_args, None),
    "rmsnorm_bwd": ("NVIDIA_TransformerEngine/45/e1", "dz x rsigma gamma", RMS, {}, [torch.float32, torch.float16], None, rmsnorm_bwd_reference),
    "sample_prob": ("flashinfer-ai_flashinfer/207/e3", "probs uniform_samples", lambda s: sample_prob(s, True), {}, F32, None, None),
    "sample_prob+": ("flashinfer-ai_flashinfer/207/e3", "probs uniform_samples", sample_prob, {}, F32, None, None),
    "one_query": (
        "vllm-project_vllm/3/e0", ONE_QUERY, one_query, {"scale": 0.125, "block_size": 16, "max_context_len": 150}, F16, None, None),
}  # fmt: skip
