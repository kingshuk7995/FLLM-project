"""Cache-aware routing rules. Each rule handles one event in numpy and is deterministic given the cache."""

from __future__ import annotations

import numpy as np


def _top(logits, K=8):
    return np.argsort(-logits)[:K]


def cache_bias(logits, resident, K=8, beta=0.5, **_):
    """Add beta to the logits of resident experts before top-8."""
    return _top(logits + beta * resident, K)


def top_j(logits, resident, K=8, J=4, M=16, **_):
    """Keep the original top-J, fill up with resident experts from the original top-M, then by logit."""
    order = np.argsort(-logits)
    keep = list(order[:J])
    keep += [e for e in order[J:M] if resident[e]][: K - J]
    for e in order[J:]:
        if len(keep) >= K:
            break
        if e not in keep:
            keep.append(e)
    return np.array(keep[:K])
