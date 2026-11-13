"""SMoE substitution (arXiv 2508.18983)."""

from __future__ import annotations

import numpy as np


def smoe(logits, resident, K=8, alpha=0.2, probs=None, **_):
    """Swap selected experts with score < (1 + alpha) * S9 for unselected residents with score >= (1 - alpha) * S9.

    S9 is the score of the 9th-ranked expert.
    """
    p = np.exp(logits - logits.max()) if probs is None else probs
    order = np.argsort(-p)
    sel, rest = list(order[:K]), order[K:]
    s9 = p[order[K]]
    subs = [e for e in rest if resident[e] and p[e] >= (1 - alpha) * s9]
    for i in range(K - 1, -1, -1):  # lowest selected first
        e = sel[i]
        if not subs or p[e] >= (1 + alpha) * s9:
            break
        if not resident[e]:
            sel[i] = subs.pop(0)
    return np.array(sel)
