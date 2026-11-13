"""Event-atomic expert-cache simulator.

An *event* is one (token, layer) routing decision. The rules match SlotBook in moe_offload/expert_cache.py:
  * hits are counted against the set of resident experts at the start of the event;
  * every needed expert that is not resident is a demand miss and gets loaded;
  * victims are only picked among residents that the current event does not use;
  * prefill is replayed one expert at a time in ascending id order, as in the original report.

`simulate()` is the entry point. All policies share one numba kernel, so they can't drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    from numba import njit
except ImportError:  # no numba: same results, just much slower

    def njit(f=None, **_):
        return f if callable(f) else (lambda g: g)


FIFO, LRU, LFU, LFRU, MRS, BELADY, BELADY_LA, PROB_BELADY = range(8)
POLICY_IDS = dict(
    fifo=FIFO, lru=LRU, lfu=LFU, lfru=LFRU, mrs=MRS, belady=BELADY, belady_la=BELADY_LA, prob_belady=PROB_BELADY
)
NEVER = np.iinfo(np.int64).max // 4


@njit(cache=True)
def _next_use(ev, n_ids):
    """out[n, i] = index of the next event after n that uses expert ev[n, i], or NEVER."""
    N, K = ev.shape
    nxt = np.full(n_ids, NEVER, dtype=np.int64)
    out = np.full((N, K), NEVER, dtype=np.int64)
    for n in range(N - 1, -1, -1):
        for i in range(K):
            e = ev[n, i]
            if e >= 0:
                out[n, i] = nxt[e]
        for i in range(K):
            e = ev[n, i]
            if e >= 0:
                nxt[e] = n
    return out, nxt


@njit(cache=True)
def _sim_core(
    ev,
    ev_t,
    ev_g,
    cap,
    n_ids,
    n_per_group,
    policy,
    decay,
    h,
    mrs_idx,
    mrs_val,
    scores,
    pf_topp,
    pf_margin,
    switch_event,
    demote,
    preload,
    record_resident,
):
    """Run one event sequence through the cache.

    ev [N, K]   expert ids per event, padded with -1
    ev_t [N]    decode token of the event (-1 during prefill)
    ev_g [N]    group (layer) of the event
    scores      [T, G, E] predictor scores, only used by prob_belady and prefetching

    Returns (misses[N], prefetch_loads[N], prefetches_used, resident[N, n_ids] or an empty array).
    """
    N, K = ev.shape
    next_after, _first = (
        _next_use(ev, n_ids) if policy in (BELADY, BELADY_LA) else (np.empty((0, 0), np.int64), np.empty(0, np.int64))
    )
    pos = np.full(n_ids, -1, dtype=np.int64)  # index in res, -1 if absent
    res = np.empty(max(cap, 1), dtype=np.int64)
    n_res = 0
    ins = np.zeros(n_ids, dtype=np.int64)  # FIFO: insertion tick
    last = np.zeros(n_ids, dtype=np.int64)  # LRU: access tick
    nu = np.full(n_ids, NEVER, dtype=np.int64)  # Belady: next use after the latest access
    freq = np.zeros(n_ids, dtype=np.float64)  # LFU/LFRU/MRS accumulated score (scale-invariant)
    inc = 1.0
    stamp = np.zeros(n_ids, dtype=np.int64)  # == n+1 when protected by event n
    demoted = np.zeros(n_ids, dtype=np.bool_)
    prefetched = np.zeros(n_ids, dtype=np.bool_)
    tick = 1
    misses = np.zeros(N, dtype=np.int32)
    pf = np.zeros(N, dtype=np.int32)
    pf_used = 0
    resident = np.zeros((N, n_ids), dtype=np.uint8) if record_resident else np.zeros((0, 0), dtype=np.uint8)
    needs_score = policy == PROB_BELADY or pf_topp > 0
    G = scores.shape[1] if needs_score else 1
    E = n_per_group

    for n in range(N):
        if record_resident:
            for j in range(n_res):
                resident[n, res[j]] = 1
        if n == switch_event:  # phase rule: thinking -> answer
            for j in range(n_res):
                if demote[res[j]]:
                    demoted[res[j]] = True
        t = ev_t[n]
        g = ev_g[n]
        for i in range(K):  # the event's experts are protected
            if ev[n, i] >= 0:
                stamp[ev[n, i]] = n + 1
        for i in range(K):  # hits first
            e = ev[n, i]
            if e < 0 or pos[e] < 0:
                continue
            tick += 1
            last[e] = tick
            demoted[e] = False
            if prefetched[e]:
                pf_used += 1
                prefetched[e] = False
        if policy in (BELADY, BELADY_LA):
            for i in range(K):
                e = ev[n, i]
                if e >= 0 and pos[e] >= 0:
                    nu[e] = next_after[n, i]
        if policy in (LFU, LFRU, MRS):
            inc /= decay
            if inc > 1e200:
                freq /= inc
                inc = 1.0
            if policy == MRS:
                for i in range(mrs_idx.shape[1]):
                    e = mrs_idx[n, i]
                    if e >= 0:
                        freq[e] += inc * mrs_val[n, i]
            else:
                for i in range(K):
                    e = ev[n, i]
                    if e >= 0:
                        freq[e] += inc
        for i in range(K):  # misses
            e = ev[n, i]
            if e < 0 or pos[e] >= 0:
                continue
            misses[n] += 1
            if n_res >= cap:
                v = _victim(
                    res,
                    n_res,
                    stamp,
                    n + 1,
                    policy,
                    ins,
                    last,
                    nu,
                    freq,
                    inc,
                    n,
                    h,
                    demoted,
                    scores,
                    t,
                    g,
                    G,
                    E,
                    needs_score,
                    tick,
                    float(K),
                )
                j = pos[v]
                n_res -= 1
                res[j] = res[n_res]
                pos[res[j]] = j
                pos[v] = -1
                prefetched[v] = False
                demoted[v] = False
            pos[e] = n_res
            res[n_res] = e
            n_res += 1
            tick += 1
            ins[e] = tick
            last[e] = tick
            demoted[e] = False
            if policy in (BELADY, BELADY_LA):
                nu[e] = next_after[n, i]

        if n == switch_event:  # phase rule: optional pre-load (costs transfers)
            for e in preload:
                if pos[e] >= 0 or n_res >= cap and not _any_evictable(res, n_res, stamp, n + 1):
                    continue
                if n_res >= cap:
                    v = _victim(
                        res,
                        n_res,
                        stamp,
                        n + 1,
                        policy,
                        ins,
                        last,
                        nu,
                        freq,
                        inc,
                        n,
                        h,
                        demoted,
                        scores,
                        t,
                        g,
                        G,
                        E,
                        needs_score,
                        tick,
                        float(K),
                    )
                    j = pos[v]
                    n_res -= 1
                    res[j] = res[n_res]
                    pos[res[j]] = j
                    pos[v] = -1
                    prefetched[v] = False
                pos[e] = n_res
                res[n_res] = e
                n_res += 1
                tick += 1
                ins[e] = tick
                last[e] = tick
                nu[e] = NEVER
                pf[n] += 1

        if pf_topp > 0 and t >= 0:  # prefetch: top-p predicted for this group, not resident
            row = scores[t, g]
            order = np.argsort(-row)
            done = 0
            for x in order:
                if done >= pf_topp:
                    break
                e = g * E + int(x)
                if pos[e] >= 0:
                    continue
                if n_res >= cap:
                    v = _victim(
                        res,
                        n_res,
                        stamp,
                        n + 1,
                        policy,
                        ins,
                        last,
                        nu,
                        freq,
                        inc,
                        n,
                        h,
                        demoted,
                        scores,
                        t,
                        g,
                        G,
                        E,
                        needs_score,
                        tick,
                        float(K),
                    )
                    if _score_of(v, scores, t, g, G, E) >= row[x] - pf_margin:
                        break  # nothing cheap enough to evict
                    j = pos[v]
                    n_res -= 1
                    res[j] = res[n_res]
                    pos[res[j]] = j
                    pos[v] = -1
                    prefetched[v] = False
                pos[e] = n_res
                res[n_res] = e
                n_res += 1
                tick += 1
                ins[e] = tick
                last[e] = tick
                prefetched[e] = True
                pf[n] += 1
                done += 1
    return misses, pf, pf_used, resident


@njit(cache=True)
def _any_evictable(res, n_res, stamp, now):
    for j in range(n_res):
        if stamp[res[j]] != now:
            return True
    return False


@njit(cache=True)
def _score_of(e, scores, t, g, G, E):
    eg = e // E
    if t < 0:
        return -np.inf
    row = t if eg <= g else t - 1  # layers after g have not been routed at token t yet
    if row < 0:
        return -np.inf
    return float(scores[row, eg, e % E])


@njit(cache=True)
def _victim(
    res, n_res, stamp, now, policy, ins, last, nu, freq, inc, n, h, demoted, scores, t, g, G, E, needs_score, tick, K_ev
):
    """Lowest priority resident outside the current event.  Demoted experts are always evicted first."""
    best = -1
    best_dem = False
    k1 = 0.0
    k2 = 0
    for j in range(n_res):
        e = res[j]
        if stamp[e] == now:
            continue
        dem = demoted[e]
        if policy == FIFO:
            a, b = 0.0, ins[e]
        elif policy == LRU:
            a, b = 0.0, last[e]
        elif policy == LFU:
            a, b = freq[e] / inc, last[e]
        elif policy == LFRU:
            age = max(float(tick - last[e]) / K_ev, 0.0)  # events since last use
            a, b = (freq[e] / inc) / (1.0 + age), last[e]
        elif policy == MRS:
            a, b = freq[e] / inc, last[e]
        elif policy == BELADY:
            a, b = -float(nu[e]), e  # furthest next use first; ties: lowest id
        elif policy == BELADY_LA:
            if nu[e] > n + h:
                a, b = -1e30, last[e]  # beyond the horizon: LRU among them
            else:
                a, b = -float(nu[e]), e
        else:
            a, b = _score_of(e, scores, t, g, G, E), last[e]
        if best < 0 or (dem and not best_dem) or (dem == best_dem and (a < k1 or (a == k1 and b < k2))):
            best, best_dem, k1, k2 = e, dem, a, b
    return best


# ------------------------------------------------------------------------------------------------- public API
@dataclass
class SimResult:
    misses: np.ndarray  # [T, L] demand misses of decode tokens
    prefill_misses: np.ndarray  # [L]
    prefetch: np.ndarray = None  # [T, L] prefetch loads
    prefetch_used: int = 0
    resident: list = field(default_factory=list)  # per layer [T, E] uint8 (record_resident only)

    @property
    def demand(self):
        return int(self.misses.sum())

    @property
    def transfers(self):
        return self.demand + (int(self.prefetch.sum()) if self.prefetch is not None else 0)

    def miss_rate(self, k=8):
        T, L = self.misses.shape
        return self.demand / max(T * L * k, 1)


def prefill_steps(topk_prompt):
    """Prefill as in the original report: per layer, the prompt's distinct experts, one at a time, ascending id."""
    return [np.unique(topk_prompt[:, l]) for l in range(topk_prompt.shape[1])]


def _pad(routes):
    return routes.astype(np.int32) if routes.dtype != np.int32 else routes


def _mrs_arrays(mrs_scores, routes, T, L, K):
    """Return (idx [T, L, M] int32, val [T, L, M] float32) for MRS.

    mrs_scores is an (idx, values) pair; None falls back to 1/rank pseudo-scores.
    """
    if mrs_scores is None:
        idx = routes.astype(np.int32)
        val = np.broadcast_to(1.0 / (np.arange(K, dtype=np.float32) + 1.0), (T, L, K))
        return idx, val
    return np.asarray(mrs_scores[0], dtype=np.int32), np.asarray(mrs_scores[1], dtype=np.float32)


def simulate(
    routes,
    policy="fifo",
    capacity=29,
    mode="per_layer",
    prefill=None,
    h=16,
    decay=0.99,
    mrs_alpha=0.8,
    mrs_scores=None,
    scores=None,
    pf_topp=0,
    pf_margin=0.0,
    switch_t=-1,
    demote=None,
    preload=None,
    record_resident=False,
    n_experts=128,
) -> SimResult:
    """Simulate one sequence under `policy`.

    routes    [T, L, K] experts picked by each decode token (K = 8, pad with -1 if fewer)
    capacity  slots per layer (int or per-layer array) in "per_layer" mode, total slots in "shared" mode
    prefill   per-layer arrays of prompt experts, or None for a cold cache
    scores    [T, L, E] predictor scores, needed by prob_belady and prefetching
    demote    bool [L, E] and preload (per-layer expert arrays) both take effect at decode token switch_t
    """
    pid = POLICY_IDS[policy]
    T, L, K = routes.shape
    routes = routes.astype(np.int32)
    caps = np.full(L, capacity, dtype=np.int64) if np.isscalar(capacity) else np.asarray(capacity, dtype=np.int64)
    if pid in (MRS,):
        m_idx, m_val = _mrs_arrays(mrs_scores, routes, T, L, K)
        d = mrs_alpha
    else:
        m_idx, m_val = np.zeros((T, L, 1), np.int32) - 1, np.zeros((T, L, 1), np.float32)
        d = decay
    pre = prefill if prefill is not None else [np.empty(0, dtype=np.int64)] * L
    empty_scores = np.zeros((1, 1, n_experts), np.float32)
    S = np.asarray(scores, np.float32) if scores is not None else empty_scores
    if pid == PROB_BELADY or pf_topp > 0:
        assert scores is not None, "prob_belady / prefetch need predictor scores"

    def preload_ids(l, base=0):
        arr = np.asarray(preload[l] if preload is not None else [], dtype=np.int32)
        return arr + base

    if mode == "per_layer":
        M = np.zeros((T, L), np.int32)
        PF = np.zeros((T, L), np.int32)
        Pre = np.zeros(L, np.int32)
        used, res_out = 0, []
        for l in range(L):
            p = pre[l]
            np_ = len(p)
            N = np_ + T
            ev = np.full((N, K), -1, np.int32)
            ev[:np_, 0] = p
            ev[np_:] = np.sort(routes[:, l], axis=-1)  # canonical (ascending) access order
            ev_t = np.concatenate([np.full(np_, -1, np.int32), np.arange(T, dtype=np.int32)])
            ev_g = np.zeros(N, np.int32)
            mi = np.full((N, m_idx.shape[2]), -1, np.int32)
            mv = np.zeros((N, m_idx.shape[2]), np.float32)
            mi[np_:], mv[np_:] = m_idx[:, l], m_val[:, l]
            Sl = S[:, l : l + 1] if S.shape[0] == T else S
            dem = demote[l] if demote is not None else np.zeros(n_experts, np.bool_)
            sw = np_ + switch_t if switch_t >= 0 else -1
            m, pf, u, resi = _sim_core(
                ev,
                ev_t,
                ev_g,
                int(caps[l]),
                n_experts,
                n_experts,
                pid,
                d,
                h,
                mi,
                mv,
                Sl,
                pf_topp,
                float(pf_margin),
                sw,
                dem,
                preload_ids(l),
                record_resident,
            )
            M[:, l] = m[np_:]
            PF[:, l] = pf[np_:]
            Pre[l] = int(m[:np_].sum())
            used += int(u)
            if record_resident:
                res_out.append(resi[np_:])
        return SimResult(M, Pre, PF, used, res_out)

    # shared pool: one flat event sequence (layer order within a token), ids = layer * E + expert
    if mode != "shared":
        raise ValueError(mode)
    p_ev = [(l, int(e)) for l in range(L) for e in pre[l]]
    np_ = len(p_ev)
    N = np_ + T * L
    ev = np.full((N, K), -1, np.int32)
    ev_t = np.full(N, -1, np.int32)
    ev_g = np.zeros(N, np.int32)
    for i, (l, e) in enumerate(p_ev):
        ev[i, 0] = l * n_experts + e
        ev_g[i] = l
    sorted_routes = np.sort(routes, axis=-1)
    for l in range(L):
        idx = np_ + np.arange(T) * L + l
        ev[idx] = sorted_routes[:, l] + l * n_experts
        ev_t[idx] = np.arange(T)
        ev_g[idx] = l
    mi = np.full((N, m_idx.shape[2]), -1, np.int32)
    mv = np.zeros((N, m_idx.shape[2]), np.float32)
    for l in range(L):
        idx = np_ + np.arange(T) * L + l
        valid = m_idx[:, l] >= 0
        mi[idx] = np.where(valid, m_idx[:, l] + l * n_experts, -1)
        mv[idx] = m_val[:, l]
    dem = demote.reshape(-1) if demote is not None else np.zeros(L * n_experts, np.bool_)
    pre_ids = (
        np.concatenate([preload_ids(l, l * n_experts) for l in range(L)])
        if preload is not None
        else np.empty(0, np.int32)
    )
    sw = np_ + switch_t * L if switch_t >= 0 else -1
    # one token is L events here, so the per-event decay and the look-ahead window are scaled to match
    d_ev = d ** (1.0 / L) if pid in (LFU, LFRU, MRS) else d
    m, pf, u, _ = _sim_core(
        ev,
        ev_t,
        ev_g,
        int(caps.sum() if not np.isscalar(capacity) else capacity),
        L * n_experts,
        n_experts,
        pid,
        d_ev,
        h * L,
        mi,
        mv,
        S,
        pf_topp,
        float(pf_margin),
        sw,
        dem,
        pre_ids,
        False,
    )
    M = m[np_:].reshape(T, L)
    PF = pf[np_:].reshape(T, L)
    Pre = np.zeros(L, np.int32)
    for i, (l, _e) in enumerate(p_ev):
        Pre[l] += m[i]
    return SimResult(M, Pre, PF, int(u), [])


def next_use_routes(routes):
    """Convenience for tests / analysis: [T,K] -> per-entry next use index."""
    a, _ = _next_use(routes.astype(np.int32), int(routes.max()) + 1)
    return a
