"""Paired statistics over problems."""

from __future__ import annotations

import numpy as np


def paired_bootstrap_diff(a, b, n=10000, seed=0):
    """Mean difference a - b with a paired bootstrap CI. a and b are 1-D arrays aligned by problem."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return dict(diff=float((a - b).mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), n=len(a))


def paired_bootstrap_ratio(a, b, n=10000, seed=0):
    """Ratio of means a / b with a paired bootstrap CI over problems."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1).clip(min=1e-9)
    return dict(
        ratio=float(a.mean() / max(b.mean(), 1e-9)), lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5))
    )


def equivalent(ci, margin=0.03):
    """Equivalence test: the 95% CI of the difference lies inside +-margin."""
    return ci["lo"] >= -margin and ci["hi"] <= margin
