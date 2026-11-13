"""Offline cache simulation over a recorded routing trace.

The trace of one sequence is, per layer, the list of steps (prefill: one expert per step in ascending id;
decode: the 8 experts of each generated token).  Because the cached expert weights are exact copies, the
replacement policy never changes the model's outputs, so a single generation's trace is valid for every
policy and every k.  Uses the very same SlotBook / policy classes as the live GPU cache.
"""

from __future__ import annotations

import numpy as np

from expert_cache import SlotBook, make_policy


def simulate_layer(steps, k, policy):
    """Returns per-step miss counts (np.uint8) for one layer."""
    book = SlotBook(k, make_policy(policy, steps if policy == "belady" else None))
    out = np.zeros(len(steps), dtype=np.uint8)
    for t, s in enumerate(steps):
        _, loads = book.access_step(list(s))
        out[t] = len(loads)
    return out


def expert_miss_counts(steps_per_layer, n_prefill_steps, k, policy, n_experts=128):
    """Decode-phase misses attributed to the expert that had to be loaded: [n_layers, n_experts]."""
    out = np.zeros((len(steps_per_layer), n_experts), dtype=np.int32)
    for l, steps in enumerate(steps_per_layer):
        book = SlotBook(k, make_policy(policy, steps if policy == "belady" else None))
        p = n_prefill_steps[l]
        for t, s in enumerate(steps):
            _, loads = book.access_step(list(s))
            if t >= p:
                for e, _ in loads:
                    out[l, e] += 1
    return out


def simulate(steps_per_layer, n_prefill_steps, k, policy):
    """steps_per_layer: list[n_layers] of list of steps; n_prefill_steps: list[n_layers] (# prefill steps).
    Returns dict(prefill_misses [L], decode_misses [T, L])."""
    L = len(steps_per_layer)
    pre = np.zeros(L, dtype=np.int32)
    dec = None
    for l, steps in enumerate(steps_per_layer):
        m = simulate_layer(steps, k, policy)
        p = n_prefill_steps[l]
        pre[l] = int(m[:p].sum())
        if dec is None:
            dec = np.zeros((len(m) - p, L), dtype=np.uint8)
        dec[:, l] = m[p:]
    return dict(prefill_misses=pre, decode_misses=dec)


def _worker(args):
    steps, npre, k, pol = args
    r = simulate(steps, npre, k, pol)
    return (k, pol, r)


def sweep(steps_per_layer, n_prefill_steps, ks, policies=("fifo", "lru", "belady"), processes=None):
    """Simulate every (k, policy).  Returns {(k, policy): result}.  Uses a process pool if processes>1."""
    jobs = [(steps_per_layer, n_prefill_steps, k, p) for k in ks for p in policies]
    if processes and processes > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(processes) as pool:
            res = pool.map(_worker, jobs)
    else:
        res = [_worker(j) for j in jobs]
    return {(k, p): r for k, p, r in res}