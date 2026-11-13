"""Token-by-token generation (prefill + decode) with per-step routing / miss recording."""

from __future__ import annotations
import time
import numpy as np
import torch
from transformers import DynamicCache

def _sample(logits, gen, temperature, top_k, top_p):
    if temperature <= 0:
        return int(torch.argmax(logits, dim=-1))
    logits = logits.float() / temperature
    if top_k:
        v, ix = torch.topk(logits, top_k)
    else:
        v, ix = torch.sort(logits, descending=True)
    p = torch.softmax(v, dim=-1)
    if top_p < 1.0:
        c = torch.cumsum(p, dim=-1)
        keep = (c - p) < top_p
        p = p * keep
        p = p / p.sum()
    j = torch.multinomial(p, 1, generator=gen)
    return int(ix[j])

@torch.inference_mode()
def routing_trace(om, ids: list[int], chunk=3072):
    """Teacher-forced forward over `ids` (prompt + generated tokens) in chunks; returns the router's top-k for
    every position and layer: uint8 [len(ids), n_layers, top_k] (router order)."""
    rec = om.recorder
    om.reset_caches()
    rec.capture_topk = [[] for _ in range(om.n_layers)]
    cache = DynamicCache(config=om.cfg)
    try:
        for a in range(0, len(ids), chunk):
            x = torch.tensor([ids[a : a + chunk]], device=om.device)
            rec.phase = "prefill"
            om.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        out = np.stack([np.concatenate(c, axis=0) for c in rec.capture_topk], axis=1)
    finally:
        rec.capture_topk = None
        del cache
    return out

@torch.inference_mode()
def run_sequence(
    om,
    prompt_ids: list[int],
    max_new_tokens=2048,
    temperature=1.0,
    top_k=64,
    top_p=0.95,
    seed=0,
    forced_tokens: list[int] | None = None,
    stop_ids=(1, 106, 50),
    progress=None,
    thinking_budget: int | None = None,
    think_open: int | None = None,
    think_close: int | None = None,
    budget_close_ids: list[int] | None = None,
):
    """Generate (or replay `forced_tokens`) and return a dict with tokens, routing trace and miss counts.

    Thinking budget: once `thinking_budget` tokens have been generated inside the thinking channel
    (opened by `think_open`), the tokens `budget_close_ids` (a short wrap-up sentence ending with
    `think_close`) are injected instead of sampled, so the model moves on to its final answer.
    The expert caches are reset first (cold start per sequence)."""
    model, dev, rec = om.model, om.device, om.recorder
    om.reset_caches()
    cache = DynamicCache(config=om.cfg)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    torch.cuda.synchronize()
    t0 = time.time()
    rec.phase = "prefill"
    ids = torch.tensor([prompt_ids], device=dev)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    logits = out.logits[0, -1]
    torch.cuda.synchronize()
    t_prefill = time.time() - t0

    tokens, step_times = [], []
    n_steps = len(forced_tokens) if forced_tokens is not None else max_new_tokens
    in_think, n_think, inject, budget_hit_at = False, 0, [], None
    for i in range(n_steps):
        if forced_tokens is not None:
            nxt = forced_tokens[i]
        elif inject:
            nxt = inject.pop(0)
        else:
            nxt = _sample(logits, gen, temperature, top_k, top_p)
            if in_think and thinking_budget is not None and n_think >= thinking_budget and nxt != think_close:
                budget_hit_at = len(tokens)
                inject = list(budget_close_ids or [think_close])
                nxt = inject.pop(0)
        if nxt == think_open:
            in_think = True
        elif nxt == think_close:
            in_think = False
        elif in_think:
            n_think += 1
        tokens.append(nxt)
        if forced_tokens is None and nxt in stop_ids:
            break
        if forced_tokens is not None and i == n_steps - 1 and nxt in stop_ids:
            break
        ts = time.time()
        rec.begin_decode_step(len(tokens) - 1)  # this step routes token `nxt` (position prompt+i)
        out = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True)
        logits = out.logits[0, -1]
        step_times.append(time.time() - ts)
        if progress is not None:
            progress(i, nxt)
    torch.cuda.synchronize()
    total = time.time() - t0

    T = len(rec.decode_misses)
    return dict(
        tokens=tokens,
        budget_hit_at=budget_hit_at,
        decode_misses=np.array(rec.decode_misses, dtype=np.uint8).reshape(T, om.n_layers),
        decode_topk=np.array(rec.decode_topk, dtype=np.uint8).reshape(T, om.n_layers, om.top_k),
        prefill_misses=np.array(rec.prefill_misses, dtype=np.int32),
        prefill_accesses=np.array(rec.prefill_accesses, dtype=np.int32),
        steps=[list(s) for s in rec.steps],
        oracle_mismatch=rec.oracle_mismatch,
        copy_bytes=rec.copy_bytes,
        t_prefill=t_prefill,
        t_total=total,
        step_times=np.array(step_times, dtype=np.float32),
    )