"""Every Phase 5 configuration must run through the routing override, and partial runs must not break the report."""

import os

import numpy as np
import pytest
import torch
import yaml

from moecache.eval.generate import GenConfig
from moecache.eval.report import config_names
from moecache.routing import RoutingOverride
from moecache.sim.policies import LogicalCache

ROOT = os.path.join(os.path.dirname(__file__), "..")
MATRIX = yaml.safe_load(open(os.path.join(ROOT, "configs", "eval_matrix.yaml"), encoding="utf-8"))
L, E, K = 30, 128, 8


def theta_of(c):
    if c.get("theta") == "calibrated_smoe":  # what phase5 expands it to
        return [dict(alpha=0.35)] * L
    return c.get("theta")


@pytest.mark.parametrize("c", MATRIX["configs"], ids=lambda c: c["name"])
def test_config_routes_k_distinct_experts(c):
    cfg = GenConfig(**c, batch=MATRIX["batch"])  # unknown keys in the yaml would raise here
    rng = np.random.default_rng(0)
    cache = LogicalCache(29, L, E, "lru")
    for l in range(L):
        cache.prefill(l, rng.integers(0, E, size=(20, K)))
    ov = RoutingOverride(cfg.rule, {0: cache}, theta=theta_of(c), tau=cfg.tau, K=K)
    for step in range(3):  # later steps see `prev`, which the temporal rule needs
        for l in (0, 29):
            scores = torch.as_tensor(rng.normal(size=(1, E)), dtype=torch.float32)
            idx, _ = ov(l, scores, scores.softmax(-1), torch.ones(E), dict(active=[0], entropy=np.zeros(1)))
            assert len(set(idx[0].tolist())) == K
            cache.access(l, idx[0].numpy())


def test_report_ignores_empty_configurations(tmp_path):
    (tmp_path / "original").mkdir()
    (tmp_path / "original" / "a__s0.npz").write_bytes(b"")
    (tmp_path / "temporal").mkdir()
    (tmp_path / "figures").mkdir()
    (tmp_path / "problems.json").write_text("{}")
    assert config_names(str(tmp_path)) == ["original"]
