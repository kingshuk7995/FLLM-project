"""Predictor features and targets from a trace. Online and offline use the same definitions.

Features at (layer l, token t): projected router input, sparse router probabilities (softmax over the top-M),
EMA of past expert usage, and a thinking/answer flag.
Target: y_{l,t}(e) = sum_{j=1..c} gamma^(j-1) 1[e in top8(l, t+j)] / sum_j gamma^(j-1).
"""

from __future__ import annotations

import numpy as np

EMA_BETAS = (0.1, 0.01)  # ~10-token and ~100-token memory; eviction also needs long-range usage


def usage_matrix(routes, E=128):
    """One-hot usage: routes [T, 8] -> bool [T, E]."""
    T = routes.shape[0]
    u = np.zeros((T, E), dtype=bool)
    u[np.arange(T)[:, None], routes.astype(np.int64)] = True
    return u


def ema_usage(u, beta=EMA_BETAS[0]):
    """EMA of usage up to and including token t, i.e. what is known online at token t."""
    from scipy.signal import lfilter

    return lfilter([beta], [1.0, -(1.0 - beta)], u.astype(np.float32), axis=0).astype(np.float32)


def future_target(u, c=8, gamma=0.8):
    """Discounted future use over t+1..t+c, shape [T, E]. Near the end the horizon is cut short and renormalised."""
    T, E = u.shape
    w = gamma ** np.arange(c)
    # cum[t] = sum_{j=0}^{c-1} w[j] * u[t+1+j], computed with a backward recursion over the truncated horizon
    y = np.zeros((T, E), np.float32)
    denom = np.zeros(T, np.float32)
    uf = u.astype(np.float32)
    for j, wj in enumerate(w):
        if T - 1 - j > 0:
            y[: T - 1 - j] += wj * uf[1 + j :]
            denom[: T - 1 - j] += wj
    return y / np.maximum(denom, 1e-9)[:, None]


def sparse_probs(top_idx, top_logit, E=128):
    """Softmax over the stored top-M logits, scattered into a dense [N, E] array (zero elsewhere)."""
    v = top_logit.astype(np.float32)
    v = v - v.max(-1, keepdims=True)
    p = np.exp(v)
    p = p / p.sum(-1, keepdims=True)
    out = np.zeros((top_idx.shape[0], E), np.float32)
    np.put_along_axis(out, top_idx.astype(np.int64), p, -1)
    return out


def layer_inputs(tr, l, E=128, feat_dim=64):
    """Dense arrays for one layer of one trace: (feat[T', D], probs[T', E], ema[T', E], phase[T'], tokens[T']).

    T' are the tokens that have stored features (feat_tokens). Without stored features, only route-based inputs are
    used.
    """
    z = tr.z
    routes = tr.routes[:, l]
    T = routes.shape[0]
    u = usage_matrix(routes, E)
    ema = np.concatenate([ema_usage(u, b) for b in EMA_BETAS], -1)  # [T, 2E]
    phase = (z["phases"][:T] == ord("A")).astype(np.int64)
    if "feat" in z:
        toks = z["feat_tokens"].astype(np.int64)
        feat = z["feat"][:, l].astype(np.float32) / 32.0
    else:
        toks = np.arange(T)
        feat = np.zeros((T, feat_dim), np.float32)
    if "top_idx" in z:
        probs = sparse_probs(z["top_idx"][toks, l], z["top_logit"][toks, l], E)
    else:  # only the top-8 is known: use 1/rank pseudo-probs
        probs = np.zeros((len(toks), E), np.float32)
        rank = 1.0 / (np.arange(8) + 1.0)
        np.put_along_axis(probs, routes[toks].astype(np.int64), rank[None, :] / rank.sum(), -1)
    return feat, probs, ema[toks], phase[toks], toks, u


def sample_batches(traces, c=8, gamma=0.8, per_trace=128, batch=2048, seed=0, feat_dim=64, E=128):
    """Yield training batches (feat, probs, ema, phase, layer, y), sampling (t, l) pairs from each trace."""
    rng = np.random.default_rng(seed)
    buf = {k: [] for k in ("feat", "probs", "ema", "phase", "layer", "y")}
    n = 0
    for tr in rng.permutation(np.array(traces, dtype=object)):
        L = tr.routes.shape[1]
        for l in rng.choice(L, size=min(L, 12), replace=False):
            feat, probs, ema, phase, toks, u = layer_inputs(tr, int(l), E, feat_dim)
            y = future_target(u, c, gamma)[toks]
            idx = rng.choice(len(toks), size=min(per_trace, len(toks)), replace=False)
            buf["feat"].append(feat[idx])
            buf["probs"].append(probs[idx])
            buf["ema"].append(ema[idx])
            buf["phase"].append(phase[idx])
            buf["layer"].append(np.full(len(idx), l, np.int64))
            buf["y"].append(y[idx])
            n += len(idx)
        tr.release()
        if n >= batch:
            arr = {k: np.concatenate(v) for k, v in buf.items()}
            perm = rng.permutation(len(arr["y"]))
            for a in range(0, len(perm) - batch + 1, batch):
                i = perm[a : a + batch]
                yield {k: arr[k][i] for k in arr}
            buf = {k: [] for k in buf}
            n = 0
