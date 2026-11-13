"""Router training losses, and the baseline losses that reuse the same machinery."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def kl_output(student_logp_top, student_logp_tail, teacher_lp, teacher_tail):
    """Mean KL(teacher || student) over positions, on the teacher's top-64 log-probs [N, 64] plus a tail bucket."""
    p_t = torch.cat([teacher_lp.exp(), teacher_tail[..., None].exp()], -1)
    t = torch.cat([teacher_lp, teacher_tail[..., None]], -1)
    s = torch.cat([student_logp_top, student_logp_tail[..., None]], -1)
    return (p_t * (t - s)).sum(-1).mean()


def router_probs(logits):
    return F.softmax(logits, dim=-1, dtype=torch.float32)


def expected_miss(pi, resident, rank_gate, token_gate, layer_weight=None):
    """L_miss, the expected number of misses.

    pi [T, L, E] router probabilities; resident [T, L, E] the resident set at the start of each event under the
    deployed policy; rank_gate [T, L, E] True where an expert is never penalised; token_gate [T]. Layer weights are
    normalised to mean 1.
    """
    per_expert = pi * (~resident).float() * (~rank_gate).float()
    per_event = per_expert.sum(-1)  # [T, L]
    if layer_weight is not None:
        per_event = per_event * layer_weight
    return (per_event * token_gate[..., None]).mean()


def predictability(predicted, pi, rank_gate, token_gate, c=8, gamma=0.8, layer_weight=None):
    """L_pred, the predictability term. predicted [T, L, E] is the (stop-grad) forecast made at t; pi [T, L, E].

        L_pred = -sum_{j=1..c} gamma^(j-1) sum_e P(e | features_t) log pi_{t+j}(e) / sum_j gamma^(j-1)

    with the rank and token gates taken at t+j. The forecast is normalised per event (see docs/decisions.md): a
    multi-label score sums to roughly the number of experts used, which would make this term ~100x larger than L_KL.
    """
    predicted = predicted / predicted.sum(-1, keepdim=True).clamp(min=1e-6)
    T = pi.shape[0]
    total, weight = 0.0, 0.0
    log_pi = torch.log(pi.clamp(min=1e-12))
    for j in range(1, c + 1):
        if T - j <= 0:
            break
        g = gamma ** (j - 1)
        term = -(predicted[:-j].detach() * log_pi[j:] * (~rank_gate[j:]).float()).sum(-1)  # [T-j, L]
        if layer_weight is not None:
            term = term * layer_weight
        total = total + g * (term * token_gate[j:][..., None]).mean()
        weight += g
    return total / max(weight, 1e-9)


def util_guard(pi, base_entropy, delta=0.1):
    """Hinge penalty when a layer's expert-usage entropy over the batch drops more than delta below the original."""
    usage = pi.mean(0)  # [L,E]
    h = -(usage * torch.log(usage.clamp(min=1e-12))).sum(-1)
    return F.relu(base_entropy.to(h.device) - delta - h).mean()


# -------------------------------------------------------------------------------------------------------- baselines
def remoe(pi, orig_logits, orig_idx, reuse_weight=1.0, smooth_weight=1.0, kl_weight=1.0):
    """ReMoE-style loss: reuse and smoothness across adjacent tokens, with a KL anchor to the original router."""
    reuse = -(pi[:-1] * pi[1:]).sum(-1).mean()
    smooth = ((pi[1:] - pi[:-1]) ** 2).sum(-1).mean()
    p0 = F.softmax(orig_logits, -1)  # [T,L,M] on the stored top-M
    p_s = pi.gather(-1, orig_idx).clamp(min=1e-12)
    p_s = p_s / p_s.sum(-1, keepdim=True)
    kl = (p0 * (torch.log(p0.clamp(min=1e-12)) - torch.log(p_s))).sum(-1).mean()
    return reuse_weight * reuse + smooth_weight * smooth + kl_weight * kl


def joint_router(pi, rank_gate, token_gate, B=29, tau=0.03, ema_beta=0.3):
    """Router-only Joint Router Adaptation: sum_e q_e (1 - m_e) with m_e = sigmoid((s_e - theta_B) / tau).

    s is an EMA of the student's router output up to t (one-step horizon, no predictor).
    """
    T, _, E = pi.shape
    s = pi[0].detach()
    loss = 0.0
    for t in range(T - 1):
        s = (1 - ema_beta) * s + ema_beta * pi[t].detach()
        theta = torch.kthvalue(s, E - B, dim=-1).values[..., None]
        m = torch.sigmoid((s - theta) / tau)
        loss = loss + (pi[t + 1] * (1.0 - m) * (~rank_gate[t + 1]).float()).sum(-1).mean() * token_gate[t + 1]
    return loss / max(T - 1, 1)
