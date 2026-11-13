"""Cache-aware routing rules on top of a deterministic logical cache.

Routing only looks at the logical cache, never at real transfer timing, so every run is reproducible.
"""

from __future__ import annotations

import numpy as np
import torch

from .bias import cache_bias, top_j
from .psr import psr_lite, temporal_constraint
from .smoe import smoe

RULES = dict(original=None, cache_bias=cache_bias, top_j=top_j, smoe=smoe, psr=psr_lite, temporal=temporal_constraint)


class RoutingOverride:
    """Applies a cache-aware routing rule per sequence, one router call at a time.

    caches  {seq: LogicalCache}
    theta   rule parameters: one dict, or a per-layer list where None switches the rule off for that layer
    layers  the layers the rule applies to
    tau     skip the rule when the previous token's normalised entropy is above tau
    """

    def __init__(self, rule, caches, theta=None, layers=None, tau=None, K=8, predictor_top=None):
        self.rule = RULES[rule] if isinstance(rule, str) else rule
        self.caches, self.theta, self.K = caches, theta or {}, K
        self.layers = None if layers is None else set(layers)
        self.tau = tau
        self.predictor_top = predictor_top  # f(layer, seq) -> expert ids, used by psr
        self.prev = {}

    def _param(self, layer):
        return self.theta[layer] if isinstance(self.theta, (list, tuple)) else self.theta

    def __call__(self, layer, scores, probs, pes, ctx):
        from ..model.gemma4_router import mix_weights

        np_scores = scores.detach().to("cpu", dtype=torch.float32).numpy()
        np_probs = probs.detach().to("cpu", dtype=torch.float32).numpy()
        active, entropy = ctx["active"], ctx.get("entropy")
        idx = np.empty((len(active), self.K), dtype=np.int64)
        for b, seq in enumerate(active):
            cache = self.caches[seq]
            pr = self._param(layer) if self.rule is not None else None
            allow = self.rule is not None and pr is not None and (self.layers is None or layer in self.layers)
            if allow and self.tau is not None and entropy is not None and entropy[b] > self.tau:
                allow = False
            if allow:
                pred = self.predictor_top(layer, seq) if self.predictor_top is not None else None
                sel = self.rule(
                    np_scores[b],
                    cache.resident(layer),
                    K=self.K,
                    probs=np_probs[b],
                    prev=self.prev.get((seq, layer)),
                    predicted=pred,
                    **pr,
                )
            else:
                sel = np.argsort(-np_probs[b])[: self.K]
            idx[b] = sel
            self.prev[(seq, layer)] = sel
        t_idx = torch.as_tensor(idx, device=probs.device)
        return t_idx, mix_weights(probs, t_idx, pes)
