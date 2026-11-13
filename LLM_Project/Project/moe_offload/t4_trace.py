"""Portable routing tracer for Gemma 4 26B-A4B (QAT Q4_0 GGUF): fp32 compute, no int4 kernels, any CUDA GPU
(Kaggle T4 = sm_75 has neither tinygemm nor fast bf16).

* dense weights (attention, dense FFN) stay on the GPU as Q4_0 and are dequantised exactly to fp32 per call
* embeddings: Q6_K repacked losslessly to int8 + fp32 scales; no lm_head (logits are not needed)
* routed experts: each layer's 128 experts are streamed from the GGUF (memmap -> pinned double buffer -> GPU,
  the next layer is prefetched by a background thread) and dequantised exactly to fp32 in groups
* records, for every token of the sequence, the router's top-8 experts in every layer
"""

from __future__ import annotations

import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from gguf_reader import GGUFFile
from quant import Int8RowScaled, Q4Linear, QEmbedding, q4_0_split_np, q6_k_dequant_np


def _dequant_raw(raw, dtype=torch.float32):
    """raw [..., nb, 18] uint8 GGUF Q4_0 blocks -> [..., nb*32] (exact)."""
    d = raw[..., :2].contiguous().view(torch.float16).to(dtype)
    qs = raw[..., 2:]
    q = torch.cat([qs & 0xF, qs >> 4], dim=-1).to(dtype) - 8
    return (q * d).flatten(-2)


class LayerStreamer:
    """memmap (page cache) -> pinned double buffer -> one GPU buffer; prefetches the next layer on a thread."""

    def __init__(self, g: GGUFFile, n_layers, device):
        self.g, self.n, self.dev = g, n_layers, device
        self.gu = [g.raw(f"blk.{i}.ffn_gate_up_exps.weight") for i in range(n_layers)]
        self.dn = [g.raw(f"blk.{i}.ffn_down_exps.weight") for i in range(n_layers)]
        self.gb, self.db = len(self.gu[0]), len(self.dn[0])
        nb = self.gb + self.db
        self.host = [torch.empty(nb, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.host_np = [h.numpy() for h in self.host]
        self.gpu = torch.empty(nb, dtype=torch.uint8, device=device)
        self.ev = [None, None]
        self.staged = [None, None]  # which layer each host buffer holds
        self.th = [None, None]

    def _fill(self, b, layer):
        if self.ev[b] is not None:
            self.ev[b].synchronize()  # the previous H2D out of this buffer must be done
        np.copyto(self.host_np[b][: self.gb], self.gu[layer])
        np.copyto(self.host_np[b][self.gb :], self.dn[layer])
        self.staged[b] = layer

    def prefetch(self, layer):
        b = layer % 2
        if self.staged[b] == layer:
            return
        t = threading.Thread(target=self._fill, args=(b, layer), daemon=True)
        t.start()
        self.th[b] = t

    def get(self, layer):
        """GPU uint8 tensor holding layer's raw expert bytes [gate_up | down]; starts prefetch of the next."""
        b = layer % 2
        if self.th[b] is not None:
            self.th[b].join()
            self.th[b] = None
        if self.staged[b] != layer:
            self._fill(b, layer)
        self.gpu.copy_(self.host[b], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.ev[b] = ev
        self.staged[b] = None  # consumed (the next fill may overwrite once ev is done)
        self.prefetch((layer + 1) % self.n)
        return self.gpu


MM = {"dtype": torch.float32}  # matmul dtype: fp32 (exact) or fp16 (T4 tensor cores); residual stays fp32


def mm(x, w):
    """x @ w.T in MM dtype, result in fp32."""
    dt = MM["dtype"]
    return F.linear(x.to(dt), w.to(dt)).float()


class MMQ4Linear(Q4Linear):
    def forward(self, x):
        outs = [
            mm(x, _dequant_split(self.qs[i : i + 4096], self.d[i : i + 4096]))
            for i in range(0, self.out_features, 4096)
        ]
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)


def _dequant_split(qs, d):
    q = torch.cat([qs & 0xF, qs >> 4], dim=-1).float() - 8
    return (q * d.float().unsqueeze(-1)).flatten(-2)


class TraceExperts(nn.Module):
    def __init__(self, layer, streamer: LayerStreamer, H, I, E, act_fn, sink, group=16):
        super().__init__()
        self.l, self.s, self.H, self.I, self.E = layer, streamer, H, I, E
        self.act_fn, self.sink, self.group = act_fn, sink, group

    def forward(self, x, top_k_index, top_k_weights):
        self.sink[self.l].append(top_k_index.to("cpu").numpy().astype(np.uint8))
        buf = self.s.get(self.l)
        H, I, E = self.H, self.I, self.E
        gu = buf[: self.s.gb].view(E, 2 * I, H // 32, 18)
        dn = buf[self.s.gb :].view(E, H, I // 32, 18)
        n, K = top_k_index.shape
        ybuf = torch.empty((n, K, H), dtype=torch.float32, device=x.device)
        x = x.float()
        need = torch.unique(top_k_index).tolist()
        for a in range(0, len(need), self.group):
            ids = need[a : a + self.group]
            sel = torch.tensor(ids, device=x.device)
            wg = _dequant_raw(gu.index_select(0, sel))  # [g, 2I, H] fp32
            wd = _dequant_raw(dn.index_select(0, sel))  # [g, H, I]
            if MM["dtype"] != torch.float32:
                wg, wd = wg.to(MM["dtype"]), wd.to(MM["dtype"])
            for j, e in enumerate(ids):
                tok, kpos = torch.where(top_k_index == e)
                h = mm(x[tok], wg[j])
                g_, u_ = h.chunk(2, dim=-1)
                ybuf[tok, kpos] = mm(self.act_fn(g_) * u_, wd[j])
            del wg, wd
        return torch.einsum("nk,nkh->nh", top_k_weights.float(), ybuf)


class _NoHead(nn.Module):
    def forward(self, h):
        return h[..., :1]


class Tracer:
    def __init__(
        self,
        gguf_path,
        device="cuda:0",
        hf_repo="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized",
        group=16,
        verbose=True,
    ):
        from transformers import AutoConfig
        from transformers.models.gemma4 import modeling_gemma4 as M

        def _rms(self_, x):  # fused, bit-identical to the HF norm
            w = self_.weight.float() if self_.with_scale else None
            return F.rms_norm(x.float(), (x.shape[-1],), w, self_.eps).type_as(x)

        M.Gemma4RMSNorm.forward = _rms

        t0 = time.time()
        dev = torch.device(device)
        self.dev = dev
        cfg = AutoConfig.from_pretrained(hf_repo).text_config
        cfg._attn_implementation = "sdpa"
        self.cfg = cfg
        L, E = cfg.num_hidden_layers, cfg.num_experts
        self.L, self.E, self.K = L, E, cfg.top_k_experts
        g = GGUFFile(gguf_path)
        with torch.device("meta"):
            model = M.Gemma4ForCausalLM(cfg)
        model.eval()
        P = lambda t: nn.Parameter(t, requires_grad=False)
        f32 = lambda name: torch.from_numpy(np.array(g.raw(name)).view(np.float32).copy()).to(dev)

        def q4(name):
            t = g.tensors[name]
            cols, rows = t["dims"][0], t["dims"][1]
            qs, d = q4_0_split_np(g.raw(name), rows, cols)
            return MMQ4Linear(torch.from_numpy(qs).to(dev), torch.from_numpy(d).to(dev), rows, cols, chunk_rows=4096)

        t = g.tensors["token_embd.weight"]
        H, V = t["dims"]
        raw = g.raw("token_embd.weight")
        rb = H // 256 * 210
        qg = torch.empty((V, H), dtype=torch.int8, device=dev)
        sg = torch.empty((V, H // 16), dtype=torch.float32, device=dev)
        for r in range(0, V, 16384):
            q, s = q6_k_dequant_np(raw[r * rb : (r + 16384) * rb], min(16384, V - r), H)
            qg[r : r + 16384].copy_(torch.from_numpy(q))
            sg[r : r + 16384].copy_(torch.from_numpy(s))
        es = float(torch.tensor(H**0.5, dtype=torch.bfloat16))  # HF rounds sqrt(hidden) to the weight dtype
        store = Int8RowScaled(qg, sg, embed_scale=es)
        raw_embed = store.embed
        store.embed = lambda ids, dtype=torch.float32: raw_embed(ids, dtype)
        model.model.embed_tokens = QEmbedding(store)
        model.lm_head = _NoHead()
        norms = {
            "input_layernorm": "attn_norm",
            "post_attention_layernorm": "post_attention_norm",
            "pre_feedforward_layernorm": "ffn_norm",
            "post_feedforward_layernorm": "post_ffw_norm",
            "post_feedforward_layernorm_1": "post_ffw_norm_1",
            "post_feedforward_layernorm_2": "post_ffw_norm_2",
            "pre_feedforward_layernorm_2": "pre_ffw_norm_2",
        }
        self.streamer = LayerStreamer(g, L, dev)
        self.sink = [[] for _ in range(L)]
        I = g.tensors["blk.0.ffn_down_exps.weight"]["dims"][0]
        for i, layer in enumerate(model.model.layers):
            b = f"blk.{i}."
            at = layer.self_attn
            at.q_proj, at.k_proj, at.o_proj = (
                q4(b + "attn_q.weight"),
                q4(b + "attn_k.weight"),
                q4(b + "attn_output.weight"),
            )
            if at.v_proj is not None:
                at.v_proj = q4(b + "attn_v.weight")
            at.q_norm.weight, at.k_norm.weight = P(f32(b + "attn_q_norm.weight")), P(f32(b + "attn_k_norm.weight"))
            layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj = (
                q4(b + "ffn_gate.weight"),
                q4(b + "ffn_up.weight"),
                q4(b + "ffn_down.weight"),
            )
            for hf, gg in norms.items():
                getattr(layer, hf).weight = P(f32(b + gg + ".weight"))
            r = layer.router
            proj = nn.Linear(H, E, bias=False, device="meta")
            proj.weight = P(f32(b + "ffn_gate_inp.weight").view(E, H))
            r.proj = proj
            r.scale, r.per_expert_scale = P(f32(b + "ffn_gate_inp.scale")), P(f32(b + "ffn_down_exps.scale"))
            layer.layer_scalar = f32(b + "layer_output_scale.weight")
            layer.experts = TraceExperts(i, self.streamer, H, I, E, layer.experts.act_fn, self.sink, group)
        model.model.norm.weight = P(f32("output_norm.weight"))
        model.model.rotary_emb = M.Gemma4TextRotaryEmbedding(cfg, device=dev)
        left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
        assert not left, left[:5]
        self.model = model
        self.streamer.prefetch(0)
        if verbose:
            print(
                f"[tracer] ready on {dev} in {time.time() - t0:.0f}s, "
                f"{torch.cuda.memory_allocated(dev) / 2**30:.2f} GB on GPU",
                flush=True,
            )

    @torch.inference_mode()
    def trace(self, ids, chunk=3072, mm_dtype=torch.float32):
        """uint8 [len(ids), n_layers, top_k]: router top-k (router order) of every position.
        mm_dtype=float16 runs the matmuls on tensor cores (residual stream, norms, router stay fp32); if anything
        overflows the whole sequence is redone in fp32.  Returns (topk, dtype actually used)."""
        from transformers import DynamicCache

        for dt in [mm_dtype, torch.float32] if mm_dtype != torch.float32 else [torch.float32]:
            MM["dtype"] = dt
            for s in self.sink:
                s.clear()
            cache = DynamicCache(config=self.cfg)
            ok = True
            for a in range(0, len(ids), chunk):
                x = torch.tensor([ids[a : a + chunk]], device=self.dev)
                h = self.model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state
                if not bool(torch.isfinite(h).all()):
                    ok = False
                    break
            del cache
            if ok:
                break
        MM["dtype"] = torch.float32
        out = np.stack([np.concatenate(s, axis=0) for s in self.sink], axis=1)
        torch.cuda.empty_cache()
        return out, ("fp16" if dt == torch.float16 else "fp32")