"""The online LogicalCache and predictor plumbing must agree with the numba simulator."""

import numpy as np
import pytest

from moecache.predict.dataset import ema_usage, future_target, sparse_probs, usage_matrix
from moecache.sim.allocate import allocate, dp_allocate, greedy_allocate, is_convex
from moecache.sim.cache import simulate
from moecache.sim.policies import LogicalCache


@pytest.mark.parametrize("policy", ["fifo", "lru"])
def test_logical_cache_matches_simulator(policy):
    rng = np.random.default_rng(3)
    for _ in range(200):
        T, K, E, cap = 60, 3, 20, 7
        routes = np.stack([rng.choice(E, size=K, replace=False) for _ in range(T)])[:, None, :].astype(np.int32)
        sim = simulate(routes, policy, cap).misses.reshape(-1)
        c = LogicalCache(cap, n_layers=1, n_experts=E, policy=policy)
        online = [c.access(0, r) for r in routes[:, 0]]
        assert sim.tolist() == online


def test_logical_cache_prefill_rule_matches_simulator():
    rng = np.random.default_rng(1)
    routes = rng.integers(0, 16, size=(40, 1, 2)).astype(np.int32)
    routes[:, 0, 1] = (routes[:, 0, 0] + 1) % 16
    pre = np.array([1, 3, 3, 7, 9, 11])
    sim = simulate(routes, "fifo", 4, prefill=[np.unique(pre)])
    c = LogicalCache(4, n_layers=1, n_experts=16, policy="fifo")
    assert c.prefill(0, pre) == int(sim.prefill_misses[0])
    assert [c.access(0, r) for r in routes[:, 0]] == sim.misses.reshape(-1).tolist()


def test_logical_cache_prob_belady_uses_score():
    c = LogicalCache(2, n_layers=1, n_experts=4, policy="prob_belady")
    c.access(0, [0])
    c.access(0, [1])
    score = np.array([0.9, 0.1, 0.5, 0.2])
    c.access(0, [2], score=score)
    assert c.resident(0)[0] and not c.resident(0)[1]


def test_future_target_definition():
    routes = np.array([[0], [1], [0]])
    u = usage_matrix(routes, E=2)
    y = future_target(u, c=2, gamma=0.5)
    # t=0: j=1 -> uses 1 (weight 1), j=2 -> uses 0 (weight 0.5)
    assert y[0].tolist() == pytest.approx([0.5 / 1.5, 1.0 / 1.5])
    # t=2: no future -> zeros
    assert y[2].sum() == 0


def test_ema_and_sparse_probs():
    u = usage_matrix(np.array([[0], [0]]), E=2)
    e = ema_usage(u, beta=0.5)
    assert e[1, 0] == pytest.approx(0.75)
    p = sparse_probs(np.array([[3, 1]]), np.array([[1.0, 0.0]]), E=4)
    assert p[0, 3] > p[0, 1] and p.sum() == pytest.approx(1.0)


def test_predictor_shapes_and_skip_starts_from_frequency():
    import torch

    from moecache.predict.predictor import Predictor

    net = Predictor(feat_dim=4, n_experts=8, n_layers=3)
    N = 2
    fast = torch.tensor([[0.9] + [0.0] * 7] * N)
    slow = torch.tensor([[0.0, 0.8] + [0.0] * 6] * N)
    out = net(
        torch.zeros(N, 4),
        torch.zeros(N, 8),
        torch.cat([fast, slow], -1),
        torch.zeros(N, dtype=torch.long),
        torch.tensor([0, 2]),
    )
    assert out.shape == (N, 8)
    # The frequency/recency skip dominates the untrained net: used experts outrank the rest
    assert out[:, :2].min() > out[:, 2:].max() - 0.5


def test_allocation_greedy_and_dp_agree_on_convex_curves():
    grid = np.arange(8, 21)
    a = 1000.0 * np.exp(-0.3 * (grid - 8))
    b = 500.0 * np.exp(-0.2 * (grid - 8))
    curves = np.stack([a, b])
    assert is_convex(curves)
    assert greedy_allocate(grid, curves, 30).tolist() == dp_allocate(grid, curves, 30).tolist()
    assert allocate(grid, curves, 30).sum() == 30


def test_allocation_dp_handles_nonconvex():
    grid = np.arange(8, 13)
    c = np.array([[100, 100, 100, 100, 0], [50, 40, 30, 20, 10]], dtype=float)  # layer 0 has a cliff at k=12
    assert not is_convex(c)
    k = allocate(grid, c, 20)
    assert k.tolist() == [12, 8]
