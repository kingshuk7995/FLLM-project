"""Sensitivity curves for calibrated substitution.

For each layer and rule setting, the rule is switched on at that one layer, against a logical cache. We measure the
misses it saves (simulated at that layer) and the output KL (teacher-forced, against the stored teacher
distributions). Routing in later layers shifts a little too, but those misses are not counted for this layer
(additivity is checked on dev). On 2x T4 this only runs on a dev subset with short windows; the cost is
discussed in docs/decisions.md.
"""

from __future__ import annotations

import numpy as np
import torch

from ..sim.cache import prefill_steps, simulate
from ..sim.policies import LogicalCache
from . import RoutingOverride


def output_kl(engine, h, teacher_ids, teacher_lp, teacher_tail, chunk=128):
    """Mean KL(teacher || model) over positions, on the teacher top-64 plus one tail bucket."""
    dev = engine.devices[0]
    ids = torch.as_tensor(np.asarray(teacher_ids).astype(np.int64), device=dev)
    lp_t = torch.as_tensor(np.asarray(teacher_lp).astype(np.float32), device=dev)
    tail_t = torch.as_tensor(np.asarray(teacher_tail).astype(np.float32), device=dev)[..., None]
    total, n = 0.0, 0
    for a in range(0, h.shape[0], chunk):
        lg = engine.logits(h[a : a + chunk]).log_softmax(-1)
        lp_s = lg.gather(-1, ids[a : a + chunk])
        tail_s = torch.log1p(-lp_s.exp().sum(-1).clamp(max=1 - 1e-6))[..., None]
        t = torch.cat([lp_t[a : a + chunk], tail_t[a : a + chunk]], -1)
        s = torch.cat([lp_s, tail_s], -1)
        total += float((t.exp() * (t - s)).sum())
        n += h[a : a + chunk].shape[0]
    return total / max(n, 1)


def entropy_for_gate(tr):
    """Teacher entropy at the previous position for every decode token (the gate input), or None without teacher
    data."""
    if "teacher_lp" not in tr.z:
        return None
    from ..train.teacher_cache import normalized_entropy

    return np.concatenate([[0.0], normalized_entropy(tr.z["teacher_lp"], tr.z["teacher_tail"])[:-1]])


def layer_rule_pass(engine, ids, P, tr, layer, rule, theta, policy, capacity, tau=None, chunk=3072):
    """Teacher-forced pass (no grad) with the rule active at `layer` only.

    Returns (routes of that layer [T, 8], decode hidden states).
    """
    from ..model.gemma4_router import mix_weights

    cache = LogicalCache(capacity, engine.L, engine.E, policy)
    cache.prefill(layer, tr.prompt_routes[:, layer])
    override = RoutingOverride(rule, {0: cache}, theta=theta, layers=[layer], tau=tau, K=engine.K)
    entropy = entropy_for_gate(tr) if tau is not None else None
    picked, st = [], engine.state

    def select(l, scores, probs, pes, ctx):
        if l != layer:
            _, idx = torch.topk(probs, k=engine.K, dim=-1)
            return idx, mix_weights(probs, idx, pes)
        out = []
        for t in range(scores.shape[0]):  # positions in order, one event per token
            a = ctx["start"] + t
            if a < P:  # prompt token: original routing, already cached
                out.append(torch.topk(probs[t : t + 1], k=engine.K, dim=-1).indices)
                continue
            act = dict(active=[0], entropy=None if entropy is None else [entropy[a - P]])
            i, _ = override(l, scores[t : t + 1], probs[t : t + 1], pes, act)
            e = i[0].to("cpu").numpy()
            cache.access(layer, e)
            picked.append(e)
            out.append(i)
        idx = torch.cat(out, 0)
        return idx, mix_weights(probs, idx, pes)

    st.select, st.ctx = select, dict(start=0)
    c, hs = engine.new_cache(), []
    try:
        for a in range(0, len(ids), chunk):
            st.ctx["start"] = a
            x = torch.tensor([ids[a : a + chunk]], device=engine.devices[0])
            hs.append(engine.forward(x, cache=c)[0, max(P - a, 0) :])
    finally:
        st.select, st.ctx = None, None
    return np.stack(picked), torch.cat(hs, 0)


def miss_saving(routes_base, routes_new, layer, prefill, capacity, policy):
    """Demand misses saved at `layer` by the modified routes, under the deployed eviction policy."""
    kw = dict(capacity=int(capacity), prefill=[prefill])
    return (
        simulate(routes_base[:, layer : layer + 1], policy, **kw).demand
        - simulate(routes_new[:, None, :], policy, **kw).demand
    )


@torch.inference_mode()
def sensitivity_curves(
    engine, traces, rule, thetas, policy="lru", capacity=29, max_tokens=800, layers=None, tau=None, log=print
):
    """Misses saved and KL per token, each [len(layers), len(thetas)], averaged over the given traces.

    Every trace is cut to its first max_tokens decode tokens.
    """
    layers = list(range(engine.L)) if layers is None else list(layers)
    dm, kl = np.zeros((len(layers), len(thetas))), np.zeros((len(layers), len(thetas)))
    for n, tr in enumerate(traces):
        ids = tr.z["input_ids"][: tr.P + max_tokens].tolist()
        T = len(ids) - tr.P
        base = tr.routes[:T]
        tt = tr.z["teacher_ids"][:T], tr.z["teacher_lp"][:T], tr.z["teacher_tail"][:T]
        pre = prefill_steps(tr.prompt_routes)
        for a, l in enumerate(layers):
            for b, th in enumerate(thetas):
                routes, h = layer_rule_pass(engine, ids, tr.P, tr, l, rule, th, policy, capacity, tau)
                dm[a, b] += miss_saving(base, routes, l, pre[l], capacity, policy) / max(T, 1)
                kl[a, b] += output_kl(engine, h, *tt)
        tr.release()
        log(f"[sensitivity] {n + 1}/{len(traces)} traces done")
    m = max(len(traces), 1)
    return layers, list(thetas), dm / m, kl / m
