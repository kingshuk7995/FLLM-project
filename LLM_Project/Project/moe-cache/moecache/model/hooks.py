"""Routing capture and override helpers on top of model/gemma4_router.py."""

from __future__ import annotations

import numpy as np
import torch

from .gemma4_router import RouterState


class IdentitySelect:
    """Picks exactly what the unmodified router would. This is the identity override used by the Gate 0 test."""

    def __call__(self, layer, scores, probs, per_expert_scale, ctx):
        from .gemma4_router import mix_weights

        _, idx = torch.topk(probs, k=8 if ctx is None else ctx.get("k", 8), dim=-1)
        return idx, mix_weights(probs, idx, per_expert_scale)


def collect(state: RouterState):
    """Concatenate the capture sinks into numpy arrays. Only the fields that were captured are returned."""
    out = {}
    for name, sink in (
        ("topk", state.topk),
        ("top_idx", state.top_idx),
        ("top_logit", state.top_logit),
        ("feat", state.feat),
    ):
        if sink[0]:
            out[name] = np.stack([np.concatenate(s, axis=0) for s in sink], axis=1)
    return out


@torch.inference_mode()
def trace_sequence(
    engine, ids, chunk=3072, mm_dtype=torch.float16, top_m=32, feat_tokens=None, decode_from=0, teacher_top=0
):
    """Teacher-forced pass over `ids` in chunks, through a KV cache.

    topk covers every position; top_idx, top_logit, feat and teacher_* only the decode positions.
    If the fp16 matmuls overflow, the pass is repeated in fp32.
    """
    s = engine.state
    for dt in [mm_dtype, torch.float32] if mm_dtype != torch.float32 else [torch.float32]:
        engine.set_mm(dt)
        s.reset()
        s.capture_topk, s.capture_top_m = True, top_m
        keep_feat = s.feat_proj
        if feat_tokens is None:
            s.feat_proj = None
        teach_ids, teach_lp, teach_tail = [], [], []
        cache = engine.new_cache()
        ok = True
        for a in range(0, len(ids), chunk):
            x = torch.tensor([ids[a : a + chunk]], device=engine.devices[0])
            h = engine.forward(x, cache=cache)
            if not bool(torch.isfinite(h).all()):
                ok = False
                break
            if teacher_top:
                start = max(decode_from - a, 0)
                for b in range(start, h.shape[1], 128):
                    lg = engine.logits(h[0, b : b + 128]).log_softmax(-1)
                    v, i = torch.topk(lg, k=teacher_top, dim=-1)
                    tail = torch.log1p(-v.exp().sum(-1).clamp(max=1 - 1e-6))
                    teach_ids.append(i.to("cpu", dtype=torch.int32).numpy())
                    teach_lp.append(v.to("cpu", dtype=torch.float16).numpy())
                    teach_tail.append(tail.to("cpu", dtype=torch.float16).numpy())
        s.feat_proj = keep_feat
        del cache
        if ok:
            break
    engine.set_mm(torch.float32)
    from .hooks import collect as _c

    out = _c(s)
    s.capture_topk, s.capture_top_m = False, 0
    for k in ("top_idx", "top_logit"):
        if k in out:
            out[k] = out[k][decode_from:]
    if "feat" in out:
        out["feat"] = out["feat"][decode_from:][feat_tokens]
    if teacher_top:
        out["teacher_ids"], out["teacher_lp"] = np.concatenate(teach_ids), np.concatenate(teach_lp)
        out["teacher_tail"] = np.concatenate(teach_tail)
    out["dtype"] = "fp16" if dt == torch.float16 else "fp32"
    if engine.devices[0].type == "cuda":
        torch.cuda.empty_cache()
    return out
