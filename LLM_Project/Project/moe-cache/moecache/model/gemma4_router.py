"""Gemma 4 26B-A4B's router, re-implemented with hooks (see docs/router.md).

With no override installed the arithmetic is the same as transformers' Gemma4TextRouter; tests/test_hooks.py checks
that the outputs match the original module bit for bit.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def mix_weights(probs, idx, per_expert_scale):
    """Mixing weights for a chosen set of experts: softmax over the set, renormalised, times the per-expert scale.

    This is exactly what Gemma4TextRouter does after its top-k.
    """
    w = probs.gather(-1, idx)
    w = w / w.sum(-1, keepdim=True)
    return w * per_expert_scale[idx]


class RouterState:
    """Shared mutable state of all hooked routers: what to capture and how to route."""

    def __init__(self, n_layers, n_experts, top_k):
        self.L, self.E, self.K = n_layers, n_experts, top_k
        self.select = None  # select(layer, logits, probs, per_expert_scale, ctx) -> (idx, w)
        self.ctx = None
        self.capture_topk = False
        self.capture_top_m = 0  # >0: store this many top logits per event
        self.feat_proj = None  # [D, H] fp32 random projection, or None
        self.capture_input = False  # keep detached router inputs (training)
        self.capture_enabled = True  # False while checkpointed layers are recomputed in backward
        self.reset()

    def reset(self):
        L = self.L
        self.topk, self.top_idx, self.top_logit, self.feat, self.inputs = ([[] for _ in range(L)] for _ in range(5))

    def set_feat_proj(self, dim, hidden, device, seed=0):
        g = torch.Generator().manual_seed(seed)
        p = torch.randn(dim, hidden, generator=g)
        self.feat_proj = (p / p.norm(dim=-1, keepdim=True)).to(device, dtype=torch.float32)


class HookedRouter(nn.Module):
    """Drop-in replacement for Gemma4TextRouter."""

    def __init__(self, orig, layer, state: RouterState):
        super().__init__()
        self.layer, self.state = layer, state
        self.config = orig.config
        self.top_k = orig.config.top_k_experts
        self.scalar_root_size = orig.scalar_root_size
        self.norm, self.proj = orig.norm, orig.proj
        self.scale, self.per_expert_scale = orig.scale, orig.per_expert_scale

    def logits_of(self, hidden):
        """Router logits [N, E] for stored router inputs; the routing losses use them outside the checkpoint."""
        return self.proj(self.norm(hidden) * self.scale * self.scalar_root_size)

    def forward(self, hidden_states):
        s = self.state
        normed = self.norm(hidden_states)
        s.normed = normed.detach()  # the online predictor reads the router input
        expert_scores = self.proj(normed * self.scale * self.scalar_root_size)
        probs = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
        if s.select is None:
            w, idx = torch.topk(probs, k=self.top_k, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True)
            w = w * self.per_expert_scale[idx]
        else:
            idx, w = s.select(self.layer, expert_scores, probs, self.per_expert_scale, s.ctx)
        self._capture(normed, expert_scores, idx, hidden_states)
        return probs, w, idx

    def _capture(self, normed, scores, idx, hidden):
        s, l = self.state, self.layer
        if not s.capture_enabled:
            return
        if s.capture_topk:
            s.topk[l].append(idx.detach().to("cpu").numpy().astype(np.uint8))
        if s.capture_top_m:
            v, i = torch.topk(scores.detach(), k=s.capture_top_m, dim=-1)
            s.top_idx[l].append(i.to("cpu").numpy().astype(np.uint8))
            s.top_logit[l].append(v.to("cpu", dtype=torch.float16).numpy())
        if s.feat_proj is not None:
            # stored as int8: the input is RMS-normed (about unit variance), so x32 covers +-4 sigma
            y = F.linear(normed.detach().float(), s.feat_proj.to(normed.device))
            s.feat[l].append((y * 32.0).round().clamp(-127, 127).to("cpu", dtype=torch.int8).numpy())
        if s.capture_input:
            s.inputs[l].append(hidden.detach())


def install_router_hooks(text_model, state: RouterState):
    """Replace every layer.router by HookedRouter (in place)."""
    routers = []
    for i, layer in enumerate(text_model.layers):
        layer.router = HookedRouter(layer.router, i, state)
        routers.append(layer.router)
    return routers
