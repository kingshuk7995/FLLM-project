"""Simulator tests: hand-checkable traces, event atomicity, Belady optimality, report reproduction."""

import glob
import os

import numpy as np
import pytest

from moecache.sim.cache import prefill_steps, simulate

TRACES = glob.glob(os.path.join(os.path.dirname(__file__), "../../moe_offload/kaggle/lcb_results/trace/*.npz"))


def R(seq, k=1):
    """Token-level list of expert ids -> routes [T, L=1, K=k]."""
    return np.array(seq, dtype=np.int32).reshape(len(seq), 1, k)


def misses(seq, policy, cap, k=1, **kw):
    return simulate(R(seq, k), policy=policy, capacity=cap, **kw).misses.reshape(-1).tolist()


A, B, C, D = 0, 1, 2, 3


# ---------------------------------------------------------------- hand-written answers
def test_abab_capacity2_all_policies():
    for p in ("fifo", "lru", "lfu", "lfru", "belady", "belady_la", "mrs"):
        assert misses([A, B, A, B], p, 2) == [1, 1, 0, 0], p


def test_aabbcc_capacity2():
    for p in ("fifo", "lru", "belady"):
        assert misses([A, A, B, B, C, C], p, 2) == [1, 0, 1, 0, 1, 0], p


def test_fifo_vs_lru_differ_as_expected():
    # A B A C B: at C, FIFO evicts A (oldest load), LRU evicts B (least recently used)
    assert misses([A, B, A, C, B], "fifo", 2) == [1, 1, 0, 1, 0]
    assert misses([A, B, A, C, B], "lru", 2) == [1, 1, 0, 1, 1]


def test_belady_hand():
    # A B C A B, cap 2. At C evict B (A is used next) -> A hits, then B misses
    assert misses([A, B, C, A, B], "belady", 2) == [1, 1, 1, 0, 1]
    # FIFO: C evicts A; A evicts B; B evicts C -> everything misses
    assert misses([A, B, C, A, B], "fifo", 2) == [1, 1, 1, 1, 1]


def test_belady_never_used_again_is_evicted_first():
    assert misses([A, B, C, A, C], "belady", 2) == [1, 1, 1, 0, 0]


def test_lfru_recency_differs_from_lfu():
    # A is frequent but old; B was used once, just now. At C, LFU evicts B; LFRU (freq/age) evicts the stale A.
    seq = [A, A, A, A] + [D] * 8 + [B, C]
    lfu = simulate(R(seq + [B]), "lfu", 3, decay=1.0).misses.reshape(-1).tolist()
    lfru = simulate(R(seq + [A]), "lfru", 3, decay=1.0).misses.reshape(-1).tolist()
    assert lfu[-1] == 1, "LFU keeps frequent A and evicts recent B"
    assert lfru[-1] == 1, "LFRU keeps recent B and evicts stale A"


def test_lookahead_equals_belady_with_full_horizon():
    rng = np.random.default_rng(0)
    r = rng.integers(0, 12, size=(300, 1, 1)).astype(np.int32)
    a = simulate(r, "belady_la", 4, h=10_000).demand
    b = simulate(r, "belady", 4).demand
    assert a == b


def test_lookahead_tiebreak_is_lru_beyond_horizon():
    # h=1: at D (t=3), next token is A -> A inside horizon; B, C beyond -> LRU among them evicts B
    assert misses([A, B, C, D, A, C, B], "belady_la", 3, h=1) == [1, 1, 1, 1, 0, 0, 1]


# ---------------------------------------------------------------- event atomicity
def test_event_atomic_does_not_evict_members_of_the_same_event():
    # capacity 2, event {A,B}: replaying one-at-a-time with an eviction between them must not cost an extra miss.
    r = np.array([[[A, B]], [[C, D]], [[A, B]]], dtype=np.int32)
    res = simulate(r, "lru", 2)
    assert res.misses.reshape(-1).tolist() == [2, 2, 2]


def test_event_atomic_hits_counted_at_event_start():
    # {A,B} resident; event {A,C}: A is a hit, C a miss, B is the only legal victim even if A is older.
    r = np.array([[[A, B]], [[A, C]]], dtype=np.int32)
    assert simulate(r, "fifo", 2).misses.reshape(-1).tolist() == [2, 1]


def test_sequential_replay_would_inflate_misses():
    """A trace where one-at-a-time replay of the event evicts an expert needed later in the same event."""
    r = np.array([[[A, B]], [[B, C]], [[A, B]]], dtype=np.int32)
    atomic = simulate(r, "fifo", 2).demand
    # sequential FIFO, one expert per step: A B B C A B
    seq = simulate(r.reshape(-1, 1, 1), "fifo", 2).demand
    assert atomic == 4 and seq == 5


def test_padding_is_ignored():
    r = np.array([[[A, -1]], [[A, B]], [[-1, B]]], dtype=np.int32)
    assert simulate(r, "fifo", 2).misses.reshape(-1).tolist() == [1, 1, 0]


def test_prefill_warms_and_is_counted_separately():
    r = R([A, B])
    res = simulate(r, "fifo", 2, prefill=[np.array([A, B])])
    assert res.prefill_misses.tolist() == [2] and res.misses.reshape(-1).tolist() == [0, 0]


# ---------------------------------------------------------------- shared pool, prefetch, phase rule
def test_shared_pool_with_large_capacity_only_cold_misses():
    r = np.array([[[A], [A]], [[A], [B]]], dtype=np.int32)  # T=2, L=2: expert ids are per-layer
    res = simulate(r, "lru", 10, mode="shared")
    assert res.misses.tolist() == [[1, 1], [0, 1]]


def test_prob_belady_uses_scores():
    # At C (t=2) with cap 2 evict the lower-scored of A, B.
    S = np.zeros((4, 1, 8), np.float32)
    S[:, 0, A], S[:, 0, B] = 1.0, 0.1
    assert misses([A, B, C, A], "prob_belady", 2, scores=S) == [1, 1, 1, 0]
    S[:, 0, A], S[:, 0, B] = 0.1, 1.0
    assert misses([A, B, C, A], "prob_belady", 2, scores=S) == [1, 1, 1, 1]


def test_prefetch_counts_transfers_separately():
    S = np.zeros((3, 1, 8), np.float32)
    S[0, 0, C] = 1.0  # after A, predict C
    res = simulate(R([A, C, C]), "prob_belady", 4, scores=S, pf_topp=1, pf_margin=0.0)
    assert res.misses.reshape(-1).tolist() == [1, 0, 0]  # C is a latency hit
    assert res.prefetch_used == 1
    assert res.transfers >= 2  # ... but it cost a transfer


def test_phase_rule_demotes():
    # cap 2, A then B resident. Demote B at t=2: C must evict B although A is older.
    demote = np.zeros((1, 8), np.bool_)
    demote[0, B] = True
    res = simulate(R([A, B, C, A]), "fifo", 2, demote=demote, switch_t=2)
    assert res.misses.reshape(-1).tolist() == [1, 1, 1, 0]


def test_record_resident_is_start_of_event_state():
    res = simulate(R([A, B, A]), "lru", 2, record_resident=True)
    R0 = res.resident[0]
    assert R0[0].sum() == 0 and R0[1, A] == 1 and R0[1, B] == 0 and R0[2, B] == 1


# ---------------------------------------------------------------- optimality
@pytest.mark.parametrize("policy", ["fifo", "lru", "lfu", "lfru", "mrs", "belady_la"])
def test_belady_never_worse_on_random_traces(policy):
    rng = np.random.default_rng(42)
    for _ in range(1000):
        T, K, E = int(rng.integers(5, 40)), int(rng.integers(1, 4)), int(rng.integers(4, 14))
        cap = int(rng.integers(K, K + 5))
        r = np.stack([rng.choice(E, size=K, replace=False) for _ in range(T)])[:, None, :].astype(np.int32)
        assert simulate(r, "belady", cap).demand <= simulate(r, policy, cap, h=2).demand


def test_belady_never_worse_shared():
    rng = np.random.default_rng(7)
    for _ in range(200):
        T, K, E, L = 20, 2, 8, 3
        r = np.stack([[rng.choice(E, size=K, replace=False) for _ in range(L)] for _ in range(T)]).astype(np.int32)
        assert simulate(r, "belady", 8, mode="shared").demand <= simulate(r, "lru", 8, mode="shared").demand


# ---------------------------------------------------------------- reproduction of the original report
@pytest.mark.skipif(not TRACES, reason="moe_offload/kaggle/lcb_results/trace not available")
def test_fifo_matches_report_exactly_on_every_trace():
    total, tokens = 0, 0
    for f in TRACES:
        z = np.load(f)
        P = int(z["prompt_len"])
        topk = z["topk"]
        res = simulate(topk[P:], "fifo", int(z["k"]), prefill=prefill_steps(topk[:P]))
        assert np.array_equal(res.misses, z["fifo_decode"].astype(np.int32)), f
        assert np.array_equal(res.prefill_misses, z["fifo_prefill"].astype(np.int32)), f
        total += res.demand
        tokens += res.misses.shape[0]
    rate = total / (tokens * 30 * 8)
    assert abs(rate - 0.3705) < 0.0005
