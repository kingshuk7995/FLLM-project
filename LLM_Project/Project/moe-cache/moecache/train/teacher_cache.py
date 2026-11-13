"""Helpers for the teacher targets stored with each trace."""

from __future__ import annotations

import numpy as np


def normalized_entropy(lp, tail):
    """Teacher entropy over the top-64 plus the tail bucket, divided by log(65). Returns [T] float32."""
    p = np.exp(np.concatenate([lp.astype(np.float32), tail.astype(np.float32)[..., None]], -1))
    h = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(-1)
    return np.clip(h / np.log(p.shape[-1]), 0.0, 1.0).astype(np.float32)


def token_gate(lp, tail):
    """g_t = 1 - H~_{t-1}, g_0 = 1: tokens right after an uncertain (high-entropy) step get a small routing penalty."""
    return np.concatenate([[1.0], 1.0 - normalized_entropy(lp, tail)[:-1]]).astype(np.float32)


def rank_mask(top_idx, r0, E=128):
    """[T, L, E] bool, True for the teacher router's top-r0 experts of each event (these are never penalised).

    top_idx must be sorted by descending logit.
    """
    T, L, _ = top_idx.shape
    m = np.zeros((T, L, E), bool)
    np.put_along_axis(m, top_idx[:, :, :r0].astype(np.int64), True, -1)
    return m
