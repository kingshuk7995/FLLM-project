"""Temporal MoE baseline: the keep-7 constraint of routing/psr.py plus output-KL self-distillation."""

from __future__ import annotations

import torch

from ..model.gemma4_router import mix_weights
from ..routing import RoutingOverride
from ..sim.policies import LogicalCache
from .train_router import Config


def temporal_config(**kw):
    kw.setdefault("lam", 0.0)
    kw.setdefault("mu", 0.0)
    kw.setdefault("nu", 0.0)
    return Config(method="temporal", deployed_policy="lru", **kw)


def install_constraint(engine, capacity=29):
    """Enforce keep-7 in the router forward pass of the current training sequence (keeps state across tokens)."""
    cache = LogicalCache(capacity, engine.L, engine.E, "lru")
    override = RoutingOverride("temporal", {0: cache}, K=engine.K)

    def select(layer, scores, probs, pes, ctx):
        idx = torch.cat(
            [
                override(layer, scores[t : t + 1], probs[t : t + 1], pes, dict(active=[0], entropy=None))[0]
                for t in range(scores.shape[0])
            ],
            0,
        )
        return idx, mix_weights(probs, idx, pes)

    engine.state.select, engine.state.ctx = select, {}
    return override
