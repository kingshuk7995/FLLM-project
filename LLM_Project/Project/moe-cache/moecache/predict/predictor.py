"""Lookahead predictor: one MLP shared by all layers, with a layer embedding, plus per-expert skip terms.

A 128-wide bottleneck can't carry a signal for every expert through the MLP, so each layer also learns coefficients
on log(EMA) and on the router probabilities. The predictor therefore starts out as a frequency/recency policy and
learns to improve on it.
"""

from __future__ import annotations

import torch
from torch import nn


class Predictor(nn.Module):
    def __init__(self, feat_dim=64, n_experts=128, n_layers=30, hidden=256, rank=128, layer_dim=32):
        super().__init__()
        self.feat_dim, self.E, self.L = feat_dim, n_experts, n_layers
        self.cfg = dict(
            feat_dim=feat_dim, n_experts=n_experts, n_layers=n_layers, hidden=hidden, rank=rank, layer_dim=layer_dim
        )
        self.layer_emb = nn.Embedding(n_layers, layer_dim)
        self.net = nn.Sequential(
            nn.Linear(feat_dim + 3 * n_experts + 1 + layer_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, rank),
            nn.GELU(),
            nn.Linear(rank, n_experts),
        )
        self.skip = nn.Parameter(
            torch.tensor([[0.5, 0.5, 0.5]]).repeat(n_layers, 1)
        )  # probs, log fast EMA, log slow EMA

    def forward(self, feat, probs, ema, phase, layer):
        """feat [N, D], probs [N, E], ema [N, 2E] (fast, then slow), phase [N] 0/1, layer [N] -> logits [N, E]."""
        x = torch.cat([feat, probs, ema, phase[..., None].float(), self.layer_emb(layer)], dim=-1)
        fast, slow = ema.chunk(2, dim=-1)
        per_expert = torch.stack([probs, torch.log(fast + 1e-3), torch.log(slow + 1e-3)], dim=-1)  # [N,E,3]
        return self.net(x) + (per_expert * self.skip[layer][:, None, :]).sum(-1)

    def scores(self, feat, probs, ema, phase, layer):
        return torch.sigmoid(self.forward(feat, probs, ema, phase, layer))
