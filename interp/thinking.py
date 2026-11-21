"""Thinking-mode patching: the trace is generated on the (patched) cache and the answer scored after it.

With thinking on, the probe ends inside an open think block. Each run (clean, corrupted, and every patched run)
generates its own trace from its own cache, closes it as the benchmark does ("</think>\\n\\n", then the answer
prefill) and is scored by the logit difference at the answer, so recovery keeps its no-thinking definition.

Sampling uses the benchmark's thinking settings (temperature, top-k, top-p) but with common random numbers: every
run of a trial draws the same uniform at step t, and the token is read off the inverse CDF of the filtered
distribution in token-id order. Two runs therefore write the same tokens until the patch moves the distribution
enough to change one, so a trace difference is the patch's doing and not sampling noise. The bench's own traces
come from torch's sampler, so these traces are not the benchmark's, only drawn from the same distribution.

Traces are kept as token ids end to end (the bench decodes and re-tokenizes them, which can differ at a boundary).
"""
import hashlib

import torch

from interp.harness import fork_cache


def uniforms(trial_seed, n):
    """The trial's shared uniforms, one per generation step, seeded like the bench's think() (sha256 of the seed)."""
    g = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(str(trial_seed).encode()).digest()[:8], "big") % 2**63)
    return torch.rand(n, generator=g, dtype=torch.float64).tolist()


def sample(logits, u, cfg):
    """One token: temperature, then top-k, then top-p (as transformers orders them), then inverse CDF at u."""
    top = torch.topk(logits.float() / cfg["temperature"], cfg["top_k"])
    probs = torch.softmax(top.values, -1)                        # descending
    keep = (torch.cumsum(probs, -1) - probs) < cfg["top_p"]      # smallest set reaching top_p; the first always kept
    ids, p = top.indices[keep], probs[keep].double()
    order = torch.argsort(ids)
    ids, cdf = ids[order], torch.cumsum(p[order] / p.sum(), -1)
    k = int((cdf < u).sum())
    return int(ids[min(k, len(ids) - 1)])


@torch.no_grad()
def step(h, cache, tokens, pos):
    """Feed text tokens at positions pos.. onto the cache; logits at the last one."""
    dev = h.model.get_input_embeddings().weight.device
    ids = torch.tensor([tokens], device=dev)
    position_ids = torch.arange(pos, pos + len(tokens), device=dev).view(1, 1, -1).expand(3, 1, -1).contiguous()
    out = h.model(input_ids=ids, position_ids=position_ids, mm_token_type_ids=torch.zeros_like(ids),
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[0, -1]


@torch.no_grad()
def probe(h, prompt, cache, hooks=()):
    """Run the probe (ending in the open think block) onto `cache`; hooks apply to the probe positions only."""
    with h.hooked(hooks):
        out = h.model(**h.part(prompt, "probe"), past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[0, -1], int(prompt.position_ids[:, 0, -1].max()) + 1


def close_ids(h, trace_ids, prefill):
    """The bench's close: "</think>\\n\\n" after a trace ending in a newline, else "\\n</think>\\n\\n"; then the prefill."""
    ends_nl = h.tokenizer.decode(trace_ids[-1:]).endswith("\n") if trace_ids else False
    text = ("</think>\n\n" if ends_nl else "\n</think>\n\n") + (prefill or "")
    return h.tokenizer.encode(text, add_special_tokens=False)


def patched_fork(cache, patches):
    fork = fork_cache(cache)
    for patch in patches:
        patch.apply(fork)
    return fork


@torch.no_grad()
def free_run(h, prompt, cache, patches, hooks, us, prefill):
    """Generate a trace on a patched fork of `cache` and score the answer after it: (answer logits, ids, stop)."""
    fork = patched_fork(cache, patches)
    logits, pos = probe(h, prompt, fork, hooks)
    ids, stop = [], "budget"
    for u in us:
        tok = sample(logits, u, h.ev.thinking)
        if tok == h.ev.think_end_id:
            stop = "closed"
            break
        if tok in h.ev.eos_token_id:
            stop = "eos"
            break
        ids.append(tok)
        logits = step(h, fork, [tok], pos)
        pos += 1
    logits = step(h, fork, close_ids(h, ids, prefill), pos)
    del fork
    return logits.float(), ids, stop


@torch.no_grad()
def forced_run(h, prompt, cache, patches, hooks, trace_ids, prefill):
    """Answer logits on a patched fork of `cache` with a given trace teacher-forced after the probe."""
    fork = patched_fork(cache, patches)
    _, pos = probe(h, prompt, fork, hooks)
    logits = step(h, fork, list(trace_ids) + close_ids(h, trace_ids, prefill), pos)
    del fork
    return logits.float()


def diverge(a, b):
    """First index where two traces differ (the shorter one's length if one extends the other); None if equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))
