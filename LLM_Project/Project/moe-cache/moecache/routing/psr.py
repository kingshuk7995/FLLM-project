"""Prefetch-steered routing and the temporal constraint."""

from __future__ import annotations

import numpy as np

from .bias import cache_bias


def psr_lite(logits, resident, K=8, beta=0.5, predicted=None, **_):
    """Bias toward the logical cache: resident experts plus the predictor's top-n for the next token."""
    mask = resident.copy()
    if predicted is not None:
        mask[predicted] = True
    return cache_bias(logits, mask, K, beta)


def temporal_constraint(logits, resident, K=8, prev=None, **_):
    """Keep K-1 of the previous token's experts (those with the highest current logits); pick the last one freely."""
    order = np.argsort(-logits)
    if prev is None:
        return order[:K]
    prev_rank = sorted(prev, key=lambda e: -logits[e])
    keep = list(prev_rank[: K - 1])
    for e in order:
        if e not in keep:
            keep.append(e)
            break
    return np.array(keep)
