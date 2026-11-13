"""Gemma 4 26B-A4B engines built from the QAT Q4_0 GGUF, sized for T4s (16 GB per GPU, no int4/bf16 kernels).

Why not `from_pretrained`: the safetensors repo holds unquantized weights, while the original report ran the GGUF,
and bitsandbytes NF4 would be a different model again. These engines compute with the same Q4_0 numbers as Ollama.

Two layouts, depending on the job (memory numbers come from tools/budget.py):
  stream    one engine per GPU. Non-expert weights stay on the GPU; a layer's 128 experts are streamed from the GGUF
            memmap when that layer runs. About 2.2 GB. Used for teacher-forced tracing and router training.
  resident  one engine across both GPUs (layers 0-14 and 15-29) with every expert on the GPUs in Q4_0. About
            7.5 GB per GPU plus KV caches. Used for batched token-by-token sampling, where streaming 12 GB of
            experts per token is far too slow.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, DynamicCache

from ..common import HF_REPO
from ..vendor.gguf_reader import GGUFFile
from ..vendor.quant import Int8RowScaled, Q4Linear, QEmbedding, q4_0_split_np, q6_k_dequant_np
from .gemma4_router import RouterState, install_router_hooks

MM = {"dtype": torch.float32}  # matmul dtype; fp16 uses the T4's tensor cores, the residual stream stays fp32


def mm(x, w):
    dt = MM["dtype"]
    return F.linear(x.to(dt), w.to(dt)).float()


def _dequant_raw(raw, dtype=torch.float32):
    """Dequantize raw GGUF Q4_0 blocks, [..., nb, 18] uint8 -> [..., nb * 32] weights (exact)."""
    d = raw[..., :2].contiguous().view(torch.float16).to(dtype)
    qs = raw[..., 2:]
    q = torch.cat([qs & 0xF, qs >> 4], dim=-1).to(dtype) - 8
    return (q * d).flatten(-2)


def _dequant_split(qs, d):
    q = torch.cat([qs & 0xF, qs >> 4], dim=-1).float() - 8
    return (q * d.float().unsqueeze(-1)).flatten(-2)


class MMQ4Linear(Q4Linear):
    def forward(self, x):
        outs = [
            mm(x, _dequant_split(self.qs[i : i + 4096], self.d[i : i + 4096]))
            for i in range(0, self.out_features, 4096)
        ]
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)


class LayerStreamer:
    """Streams expert weights: memmap (page cache) -> pinned double buffer -> GPU, prefetching the next layer."""

    def __init__(self, g: GGUFFile, n_layers, device):
        self.g, self.n, self.dev = g, n_layers, torch.device(device)
        self.gu = [g.raw(f"blk.{i}.ffn_gate_up_exps.weight") for i in range(n_layers)]
        self.dn = [g.raw(f"blk.{i}.ffn_down_exps.weight") for i in range(n_layers)]
        self.gb, self.db = len(self.gu[0]), len(self.dn[0])
        nb = self.gb + self.db
        pin = self.dev.type == "cuda"
        self.host = [torch.empty(nb, dtype=torch.uint8, pin_memory=pin) for _ in range(2)]
        self.host_np = [h.numpy() for h in self.host]
        self.gpu = torch.empty(nb, dtype=torch.uint8, device=self.dev)
        self.ev, self.staged, self.th = [None, None], [None, None], [None, None]

    def _fill(self, b, layer):
        if self.ev[b] is not None:
            self.ev[b].synchronize()
        np.copyto(self.host_np[b][: self.gb], self.gu[layer])
        np.copyto(self.host_np[b][self.gb :], self.dn[layer])
        self.staged[b] = layer

    def prefetch(self, layer):
        b = layer % 2
        if self.staged[b] == layer or self.th[b] is not None:
            return
        t = threading.Thread(target=self._fill, args=(b, layer), daemon=True)
        t.start()
        self.th[b] = t

    def get(self, layer):
        b = layer % 2
        if self.th[b] is not None:
            self.th[b].join()
            self.th[b] = None
        if self.staged[b] != layer:  # the backward recompute visits the layers in reverse
            self._fill(b, layer)
        self.gpu.copy_(self.host[b], non_blocking=True)
        if self.dev.type == "cuda":
            ev = torch.cuda.Event()
            ev.record()
            self.ev[b] = ev
        self.staged[b] = None
        self.prefetch((layer + 1) % self.n)
        return self.gpu


class _ExpertsBase(nn.Module):
    def __init__(self, layer, H, I, E, act_fn, group=16):
        super().__init__()
        self.l, self.H, self.I, self.E = layer, H, I, E
        self.act_fn, self.group = act_fn, group

    def _raw(self):
        raise NotImplementedError

    def forward(self, x, top_k_index, top_k_weights):
        gu, dn = self._raw()
        n, K = top_k_index.shape
        ybuf = torch.zeros((n, K, self.H), dtype=torch.float32, device=x.device)
        x = x.float()
        need = torch.unique(top_k_index).tolist()
        for a in range(0, len(need), self.group):
            ids = need[a : a + self.group]
            sel = torch.tensor(ids, device=x.device)
            wg, wd = (
                _dequant_raw(gu.index_select(0, sel), MM["dtype"]),
                _dequant_raw(dn.index_select(0, sel), MM["dtype"]),
            )
            for j, e in enumerate(ids):
                tok, kpos = torch.where(top_k_index == e)
                g_, u_ = mm(x[tok], wg[j]).chunk(2, dim=-1)
                y = mm(self.act_fn(g_) * u_, wd[j])
                ybuf[tok, kpos] = y
            del wg, wd
        return torch.einsum("nk,nkh->nh", top_k_weights.float(), ybuf)


class StreamExperts(_ExpertsBase):
    def __init__(self, layer, streamer, H, I, E, act_fn, group=16):
        super().__init__(layer, H, I, E, act_fn, group)
        self.s = streamer

    def _raw(self):
        buf = self.s.get(self.l)
        H, I, E = self.H, self.I, self.E
        return buf[: self.s.gb].view(E, 2 * I, H // 32, 18), buf[self.s.gb :].view(E, H, I // 32, 18)


class ResidentExperts(_ExpertsBase):
    def __init__(self, layer, gu, dn, H, I, E, act_fn, group=16):
        super().__init__(layer, H, I, E, act_fn, group)
        self.register_buffer("gu", gu, persistent=False)
        self.register_buffer("dn", dn, persistent=False)

    def _raw(self):
        return self.gu, self.dn


def _to_dev(obj, dev):
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_to_dev(o, dev) for o in obj)
    if isinstance(obj, list):
        return [_to_dev(o, dev) for o in obj]
    if isinstance(obj, dict) and not hasattr(obj, "data"):  # leave shared_kv_states (a UserDict) alone
        return {k: _to_dev(v, dev) for k, v in obj.items()}
    return obj


def _layer_device_hook(dev):
    def hook(_m, args, kwargs):
        return _to_dev(tuple(args), dev), {
            k: (v if k == "past_key_values" else _to_dev(v, dev)) for k, v in kwargs.items()
        }

    return hook


class FrozenCache(DynamicCache):
    """Reads the prefix KV but never changes it, so a checkpointed layer can safely be recomputed."""

    def update(self, key_states, value_states, layer_idx, *a, **kw):
        lay = self.layers[layer_idx]
        if not lay.is_initialized:
            return key_states, value_states
        return (
            torch.cat([lay.keys.detach().to(key_states.device), key_states], dim=-2),
            torch.cat([lay.values.detach().to(value_states.device), value_states], dim=-2),
        )


class CheckpointedLayer(nn.Module):
    """Activation checkpointing that keeps past_key_values working (HF's own checkpointing drops the cache)."""

    def __init__(self, layer):
        super().__init__()
        self.inner = layer

    def forward(self, hidden_states, *args, **kwargs):
        from torch.utils.checkpoint import checkpoint

        return checkpoint(lambda h: self.inner(h, *args, **kwargs), hidden_states, use_reentrant=False)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)


class GemmaEngine:
    def __init__(
        self, gguf_path, devices, layout="stream", hf_repo=HF_REPO, lm_head=True, group=16, verbose=True, feat_dim=64
    ):
        from transformers.models.gemma4 import modeling_gemma4 as M

        def _rms(self_, x):  # fused, bit-identical to the HF norm
            w = self_.weight.float() if self_.with_scale else None
            return F.rms_norm(x.float(), (x.shape[-1],), w, self_.eps).type_as(x)

        M.Gemma4RMSNorm.forward = _rms

        t0 = time.time()
        self.devices = [torch.device(d) for d in devices]
        self.layout = layout
        cfg = (
            AutoConfig.from_pretrained(hf_repo, local_files_only=True).text_config
            if _hub_offline()
            else AutoConfig.from_pretrained(hf_repo).text_config
        )
        cfg._attn_implementation = "sdpa"
        self.cfg = cfg
        L, E = cfg.num_hidden_layers, cfg.num_experts
        self.L, self.E, self.K = L, E, cfg.top_k_experts
        self.H = cfg.hidden_size
        g = GGUFFile(gguf_path)
        with torch.device("meta"):
            model = M.Gemma4ForCausalLM(cfg)
        model.eval()
        P = lambda t: nn.Parameter(t, requires_grad=False)
        split = L // 2 if layout == "resident" and len(self.devices) > 1 else L
        self.layer_dev = [self.devices[0] if i < split else self.devices[-1] for i in range(L)]
        f32 = lambda name, dev: torch.from_numpy(np.array(g.raw(name)).view(np.float32).copy()).to(dev)

        def q4(name, dev):
            t = g.tensors[name]
            qs, d = q4_0_split_np(g.raw(name), t["dims"][1], t["dims"][0])
            return MMQ4Linear(
                torch.from_numpy(qs).to(dev), torch.from_numpy(d).to(dev), t["dims"][1], t["dims"][0], chunk_rows=4096
            )

        dev0 = self.devices[0]
        t = g.tensors["token_embd.weight"]
        H, V = t["dims"]
        raw = g.raw("token_embd.weight")
        rb = H // 256 * 210
        qg = torch.empty((V, H), dtype=torch.int8, device=dev0)
        sg = torch.empty((V, H // 16), dtype=torch.float32, device=dev0)
        for r in range(0, V, 16384):
            q, s = q6_k_dequant_np(raw[r * rb : (r + 16384) * rb], min(16384, V - r), H)
            qg[r : r + 16384].copy_(torch.from_numpy(q))
            sg[r : r + 16384].copy_(torch.from_numpy(s))
        es = float(torch.tensor(H**0.5, dtype=torch.bfloat16))  # HF rounds sqrt(hidden) to the weight dtype
        self.store = Int8RowScaled(qg, sg, embed_scale=es)
        raw_embed = self.store.embed
        self.store.embed = lambda ids, dtype=torch.float32: raw_embed(ids, dtype)
        model.model.embed_tokens = QEmbedding(self.store)
        model.lm_head = nn.Identity()
        self.softcap = cfg.final_logit_softcapping
        self.lm_head = lm_head
        norms = {
            "input_layernorm": "attn_norm",
            "post_attention_layernorm": "post_attention_norm",
            "pre_feedforward_layernorm": "ffn_norm",
            "post_feedforward_layernorm": "post_ffw_norm",
            "post_feedforward_layernorm_1": "post_ffw_norm_1",
            "post_feedforward_layernorm_2": "post_ffw_norm_2",
            "pre_feedforward_layernorm_2": "pre_ffw_norm_2",
        }
        self.streamer = LayerStreamer(g, L, dev0) if layout == "stream" else None
        I = g.tensors["blk.0.ffn_down_exps.weight"]["dims"][0]
        for i, layer in enumerate(model.model.layers):
            b, dev = f"blk.{i}.", self.layer_dev[i]
            at = layer.self_attn
            at.q_proj, at.k_proj, at.o_proj = (
                q4(b + "attn_q.weight", dev),
                q4(b + "attn_k.weight", dev),
                q4(b + "attn_output.weight", dev),
            )
            if at.v_proj is not None:
                at.v_proj = q4(b + "attn_v.weight", dev)
            at.q_norm.weight, at.k_norm.weight = (
                P(f32(b + "attn_q_norm.weight", dev)),
                P(f32(b + "attn_k_norm.weight", dev)),
            )
            layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj = (
                q4(b + "ffn_gate.weight", dev),
                q4(b + "ffn_up.weight", dev),
                q4(b + "ffn_down.weight", dev),
            )
            for hf, gg in norms.items():
                getattr(layer, hf).weight = P(f32(b + gg + ".weight", dev))
            r = layer.router
            proj = nn.Linear(H, E, bias=False, device="meta")
            proj.weight = P(f32(b + "ffn_gate_inp.weight", dev).view(E, H))
            r.proj = proj
            r.scale, r.per_expert_scale = (
                P(f32(b + "ffn_gate_inp.scale", dev)),
                P(f32(b + "ffn_down_exps.scale", dev)),
            )
            layer.layer_scalar = f32(b + "layer_output_scale.weight", dev)
            act = layer.experts.act_fn
            if layout == "stream":
                layer.experts = StreamExperts(i, self.streamer, H, I, E, act, group)
            else:
                gu = (
                    torch.from_numpy(np.array(g.raw(b + "ffn_gate_up_exps.weight"))).to(dev).view(E, 2 * I, H // 32, 18)
                )
                dn = torch.from_numpy(np.array(g.raw(b + "ffn_down_exps.weight"))).to(dev).view(E, H, I // 32, 18)
                layer.experts = ResidentExperts(i, gu, dn, H, I, E, act, group)
            if self.layer_dev[i] != dev0:
                layer.register_forward_pre_hook(_layer_device_hook(dev), with_kwargs=True)
        model.model.norm.weight = P(f32("output_norm.weight", self.layer_dev[-1]))
        model.model.rotary_emb = M.Gemma4TextRotaryEmbedding(cfg, device=dev0)
        left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
        assert not left, left[:5]
        self.model = model
        self.state = RouterState(L, E, self.K)
        self.routers = install_router_hooks(model.model, self.state)
        if feat_dim:
            self.state.set_feat_proj(feat_dim, H, dev0)
        self.feat_dim = feat_dim
        if self.streamer is not None:
            self.streamer.prefetch(0)
        if verbose:
            mem = {str(d): round(torch.cuda.memory_allocated(d) / 2**30, 2) for d in self.devices if d.type == "cuda"}
            print(
                f"[engine] {layout} on {[str(d) for d in self.devices]} in {time.time() - t0:.0f}s, GPU GB {mem}",
                flush=True,
            )

    # ---------------------------------------------------------------------------------- inference helpers
    def new_cache(self):
        return DynamicCache(config=self.cfg)

    def logits(self, h):
        """Soft-capped vocabulary logits for hidden states [..., H], computed on the head's device."""
        lg = self.store.logits(h.to(self.devices[0]).float())
        if self.softcap:
            lg = torch.tanh(lg / self.softcap) * self.softcap
        return lg

    def forward(self, ids, cache=None, attention_mask=None, position_ids=None):
        x = ids.to(self.devices[0])
        return self.model.model(
            input_ids=x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=cache is not None,
        ).last_hidden_state

    def set_mm(self, dtype):
        MM["dtype"] = dtype

    def enable_checkpointing(self):
        tm = self.model.model
        if not isinstance(tm.layers[0], CheckpointedLayer):
            tm.layers = nn.ModuleList([CheckpointedLayer(l) for l in tm.layers])

    def disable_checkpointing(self):
        tm = self.model.model
        if isinstance(tm.layers[0], CheckpointedLayer):
            tm.layers = nn.ModuleList([l.inner for l in tm.layers])


def _hub_offline():
    import os

    return os.environ.get("HF_HUB_OFFLINE") == "1"
