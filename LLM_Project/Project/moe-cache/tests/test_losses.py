"""Hand-checkable tests of the routing losses and rules and of the statistics."""

import numpy as np
import pytest
import torch

from moecache.eval.stats import equivalent, paired_bootstrap_diff, paired_bootstrap_ratio
from moecache.routing import RoutingOverride
from moecache.routing.allocate_kl import lagrangian_allocate, layer_weights_from_allocation
from moecache.routing.bias import cache_bias, top_j
from moecache.routing.psr import temporal_constraint
from moecache.routing.smoe import smoe
from moecache.sim.policies import LogicalCache
from moecache.train import losses as LS
from moecache.train.teacher_cache import normalized_entropy, rank_mask, token_gate


def pi_of(logits):
    return torch.softmax(torch.tensor(logits, dtype=torch.float32), -1)


def test_kl_zero_when_equal_and_positive_otherwise():
    t = torch.log(torch.tensor([[0.5, 0.25, 0.25]]))
    tail = torch.log(torch.tensor([0.5]))
    top = t * 1.0
    # note: top 3 plus tail sum to 1.5 here; KL is still zero for identical arguments
    assert LS.kl_output(top, tail, t, tail).item() == pytest.approx(0.0, abs=1e-6)
    assert LS.kl_output(t - 0.5, tail, t, tail).item() > 0


def test_expected_miss_counts_only_nonresident_nonranked():
    pi = torch.tensor([[[0.5, 0.3, 0.2]]])
    resident = torch.tensor([[[True, False, False]]])
    rank = torch.tensor([[[False, True, False]]])
    g = torch.tensor([1.0])
    assert LS.expected_miss(pi, resident, rank, g).item() == pytest.approx(0.2, abs=1e-6)
    assert LS.expected_miss(pi, resident, rank, torch.tensor([0.0])).item() == pytest.approx(0.0)


def test_predictability_pulls_mass_toward_forecast():
    logits = torch.zeros(1, 3, 1, 4, requires_grad=True)
    pi = torch.softmax(logits, -1).reshape(3, 1, 4)
    forecast = torch.zeros(3, 1, 4)
    forecast[:, 0, 2] = 1.0
    rank = torch.zeros(3, 1, 4, dtype=torch.bool)
    loss = LS.predictability(forecast, pi, rank, torch.ones(3), c=2, gamma=0.5)
    loss.backward()
    assert logits.grad[0, 1:, 0, 2].sum() < 0 and logits.grad[0, 0, 0, :].abs().sum() == pytest.approx(0, abs=1e-9)


def test_predictability_rank_gate_stops_gradient():
    logits = torch.zeros(3, 1, 4, requires_grad=True)
    pi = torch.softmax(logits, -1)
    forecast = torch.zeros(3, 1, 4)
    forecast[:, 0, 2] = 1.0
    rank = torch.zeros(3, 1, 4, dtype=torch.bool)
    rank[:, 0, 2] = True
    assert LS.predictability(forecast, pi, rank, torch.ones(3), c=1).item() == pytest.approx(0.0, abs=1e-6)


def test_util_guard_is_a_hinge():
    uniform = torch.ones(5, 1, 4) / 4
    base = torch.tensor([float(np.log(4))])
    assert LS.util_guard(uniform, base, delta=0.0).item() == pytest.approx(0, abs=1e-6)
    collapsed = torch.zeros(5, 1, 4)
    collapsed[:, 0, 0] = 1.0
    assert LS.util_guard(collapsed, base, delta=0.1).item() == pytest.approx(np.log(4) - 0.1, abs=1e-5)


def test_joint_router_and_remoe_are_differentiable():
    logits = torch.randn(6, 2, 8, requires_grad=True)
    pi = torch.softmax(logits, -1)
    rg = torch.zeros(6, 2, 8, dtype=torch.bool)
    LS.joint_router(pi, rg, torch.ones(6), B=3).backward(retain_graph=True)
    assert logits.grad is not None
    idx = torch.topk(pi, 4, -1).indices
    LS.remoe(pi, torch.randn(6, 2, 4), idx).backward()


def test_teacher_entropy_and_gates():
    lp = np.log(np.full((2, 64), 1 / 65, np.float32))
    tail = np.log(np.array([1 / 65, 1e-6], np.float32))
    h = normalized_entropy(lp, tail)
    assert h[0] == pytest.approx(1.0, abs=1e-3) and h[1] < h[0]
    assert token_gate(lp, tail).tolist() == pytest.approx([1.0, 1 - h[0]], abs=1e-5)
    m = rank_mask(np.array([[[3, 1, 2]]]), 2, E=5)
    assert m[0, 0].tolist() == [False, True, False, True, False]


# ------------------------------------------------------------------- routing rules
ALL = np.array([9.0, 8, 7, 6, 5, 4, 3, 2, 1, 0])


def test_cache_bias_promotes_resident():
    res = np.zeros(10, bool)
    res[9] = True
    assert 9 in cache_bias(ALL, res, K=3, beta=100.0).tolist()
    assert 9 not in cache_bias(ALL, res, K=3, beta=0.0).tolist()


def test_top_j_keeps_top_j_and_fills_from_resident():
    res = np.zeros(10, bool)
    res[[5, 6]] = True
    out = top_j(ALL, res, K=4, J=2, M=8).tolist()
    assert out[:2] == [0, 1] and set(out[2:]) == {5, 6}


def test_smoe_only_replaces_near_boundary():
    p = np.array([0.4, 0.2, 0.15, 0.1, 0.05, 0.05, 0.03, 0.02])
    res = np.zeros(8, bool)
    res[3] = True
    out = smoe(np.log(p), res, K=3, alpha=0.5, probs=p).tolist()  # S9 here is p[3]=0.1 (4th ranked)
    assert 3 in out and out[0] == 0
    res = np.zeros(8, bool)
    res[7] = True
    assert 7 not in smoe(np.log(p), res, K=3, alpha=0.5, probs=p).tolist()  # too far below the boundary


def test_temporal_keeps_k_minus_1_previous():
    prev = np.array([5, 6, 7])
    out = temporal_constraint(ALL, np.zeros(10, bool), K=3, prev=prev).tolist()
    assert len(set(out) & {5, 6, 7}) == 2


def test_override_applies_only_when_gate_open():
    probs = pi_of([[3.0, 2.0, 1.0, 0.0]])
    cache = LogicalCache(2, n_layers=1, n_experts=4, policy="lru")
    cache.access(0, [3])
    ov = RoutingOverride("cache_bias", {0: cache}, theta=dict(beta=100.0), tau=0.5, K=2)
    idx, _ = ov(0, torch.log(probs), probs, torch.ones(4), dict(active=[0], entropy=[0.9]))
    assert 3 not in idx[0].tolist()  # entropy too high: no substitution
    idx, _ = ov(0, torch.log(probs), probs, torch.ones(4), dict(active=[0], entropy=[0.1]))
    assert 3 in idx[0].tolist()


# ------------------------------------------------------------------- stats + KL budget
def test_paired_bootstrap():
    a, b = np.array([1.0, 1, 0, 1]), np.array([1.0, 0, 0, 1])
    ci = paired_bootstrap_diff(a, b, n=2000)
    assert ci["diff"] == pytest.approx(0.25) and ci["lo"] <= ci["diff"] <= ci["hi"]
    assert not equivalent(ci, margin=0.03)
    assert equivalent(paired_bootstrap_diff(b, b, n=200))
    assert paired_bootstrap_ratio(a * 2, a)["ratio"] == pytest.approx(2.0)


def test_lagrangian_allocation_respects_budget():
    dm = np.array([[10.0, 11.0], [2.0, 3.0]])
    kl = np.array([[1.0, 4.0], [0.5, 2.0]])
    ch, tot_kl, save, _ = lagrangian_allocate(dm, kl, eps=1.5)
    assert ch.tolist() == [0, 0] and tot_kl <= 1.5 and save == pytest.approx(12.0)
    assert lagrangian_allocate(dm, kl, eps=0.1)[0].tolist() == [-1, -1]
    w = layer_weights_from_allocation(dm, kl, np.array([0, 0]))
    assert w.mean() == pytest.approx(1.0, rel=1e-6) and w[0] > w[1] or w[0] == w[1]
