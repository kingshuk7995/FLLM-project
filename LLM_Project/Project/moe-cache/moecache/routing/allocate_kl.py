"""Per-layer KL budget: a multiple-choice knapsack, solved by sweeping a Lagrange price on KL."""

from __future__ import annotations

import numpy as np


def lagrangian_allocate(dmiss, kl, eps, n_lambda=200):
    """dmiss [L, S], kl [L, S] -> (choice [L], total_kl, total_saved, price). choice -1 = rule off at that layer."""
    L, _ = dmiss.shape
    best = None
    for lam in np.concatenate([[0.0], np.geomspace(1e-6, 1e6, n_lambda)]):
        val = dmiss - lam * kl
        ch = np.argmax(val, axis=1)
        take = val[np.arange(L), ch] > 0
        tot_kl = kl[np.arange(L), ch][take].sum()
        tot_save = dmiss[np.arange(L), ch][take].sum()
        if tot_kl <= eps and (best is None or tot_save > best[2]):
            best = (np.where(take, ch, -1), float(tot_kl), float(tot_save), float(lam))
    return best if best is not None else (np.full(L, -1), 0.0, 0.0, float("inf"))


def layer_weights_from_allocation(dmiss, kl, choice):
    """Per-layer weight for L_miss: layers where misses are cheap to remove weigh more.

    The weights have mean 1 and are clipped to [0.1, 10].
    """
    L = dmiss.shape[0]
    w = np.zeros(L)
    for l in range(L):
        if choice[l] >= 0:
            w[l] = dmiss[l, choice[l]] / max(kl[l, choice[l]], 1e-9)
    return np.clip(w / w.mean(), 0.1, 10.0) if w.max() > 0 else np.ones(L)
