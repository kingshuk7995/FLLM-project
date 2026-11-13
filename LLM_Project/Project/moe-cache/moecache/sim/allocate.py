"""Per-layer slot allocation: pick k_l to minimise total misses, with sum(k_l) = 870 and k_l >= 8."""

from __future__ import annotations

import numpy as np

from .cache import prefill_steps, simulate


def layer_miss_curves(traces, policy="lru", ks=range(8, 65, 2), **sim_kw):
    """Total decode misses per layer for each capacity in ks, shape [L, len(ks)]."""
    ks = list(ks)
    out = None
    for tr in traces:
        routes, pre = tr.routes, prefill_steps(tr.prompt_routes)
        for j, k in enumerate(ks):
            kw = dict(sim_kw)
            if policy == "mrs":
                kw["mrs_scores"] = tr.mrs_scores()
            m = simulate(routes, policy, capacity=k, prefill=pre, **kw).misses.sum(0)
            if out is None:
                out = np.zeros((routes.shape[1], len(ks)), dtype=np.float64)
            out[:, j] += m
    return ks, out


def interpolate_curves(ks, curves, kmin=8, kmax=64):
    """Interpolate the sampled curves linearly onto every integer capacity in kmin..kmax."""
    grid = np.arange(kmin, kmax + 1)
    return grid, np.stack([np.interp(grid, ks, c) for c in curves])


def is_convex(curves, tol=1e-9):
    """Discrete convexity of each layer's curve (decreasing marginal gains)."""
    return bool((np.diff(curves, n=2, axis=1) >= -tol).all())


def greedy_allocate(grid, curves, total):
    """Give each extra slot to the layer that gains the most from it. Optimal when the curves are convex."""
    L, n = curves.shape
    idx = np.zeros(L, dtype=np.int64)
    left = total - L * int(grid[0])
    assert left >= 0, "total below the per-layer minimum"
    for _ in range(left):
        gain = np.full(L, -np.inf)
        ok = idx < n - 1
        gain[ok] = curves[np.arange(L)[ok], idx[ok]] - curves[np.arange(L)[ok], idx[ok] + 1]
        l = int(np.argmax(gain))
        if not np.isfinite(gain[l]):
            break
        idx[l] += 1
    return grid[idx]


def dp_allocate(grid, curves, total):
    """Exact allocation by dynamic programming, for curves of any shape."""
    L, n = curves.shape
    kmin = int(grid[0])
    budget = total - L * kmin
    INF = 1e30
    dp = np.full(budget + 1, INF)
    dp[0] = 0.0
    choice = np.zeros((L, budget + 1), dtype=np.int32)
    for l in range(L):
        nd = np.full(budget + 1, INF)
        for extra in range(min(n, budget + 1)):
            cand = dp[: budget + 1 - extra] + curves[l, extra]
            better = cand < nd[extra:]
            nd[extra:][better] = cand[better]
            choice[l, extra:][better] = extra
        dp = nd
    b = int(np.argmin(dp))
    out = np.zeros(L, dtype=np.int64)
    for l in range(L - 1, -1, -1):
        out[l] = choice[l, b]
        b -= out[l]
    return grid[0] + out


def allocate(grid, curves, total):
    """Greedy if the curves are convex, the exact DP otherwise. Leftover slots go to the layers with most misses."""
    k = greedy_allocate(grid, curves, total) if is_convex(curves) else dp_allocate(grid, curves, total)
    spare = total - int(k.sum())
    order = np.argsort(-curves[:, 0])
    i = 0
    while spare > 0:
        l = order[i % len(order)]
        if k[l] < grid[-1]:
            k[l] += 1
            spare -= 1
        i += 1
    return k


def phase_rule(traces, min_ratio=0.5):
    """Return demote [L, E]: experts used less than min_ratio as often in the answer as in the thinking phase."""
    L, E = traces[0].routes.shape[1], 128
    think, ans = np.zeros((L, E)), np.zeros((L, E))
    nt, na = 0, 0
    for tr in traces:
        r = tr.routes
        is_t = tr.z["phases"] == ord("T")
        for l in range(L):
            think[l] += np.bincount(r[is_t, l].ravel(), minlength=E)
            ans[l] += np.bincount(r[~is_t, l].ravel(), minlength=E)
        nt += int(is_t.sum())
        na += int((~is_t).sum())
    rt, ra = think / max(nt, 1), ans / max(na, 1)
    return (ra < min_ratio * rt) & (rt > 0)
