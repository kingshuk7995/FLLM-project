"""Build Gemma-4 26B-A4B-it (text tower only) from the QAT Q4_0 GGUF with routed experts offloaded.

GPU:  attention (q/k/v/o), dense FFN (gate/up/down), router, all norms, layer scalars, embeddings / tied lm_head,
      + k expert slots per layer.
CPU:  all routed expert weights (Q4_0 values + fp16 scales, repacked once for the fused int4 kernel),
      pinned (or pageable memmap for layers that do not fit in RAM).
"""

from __future__ import annotations

import os
import time

import numpy as np
import psutil
import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from transformers.models.gemma4 import modeling_gemma4 as M

from expert_cache import ExpertSlotCache, OffloadedExperts, Recorder, make_policy
from gguf_reader import GGUFFile
from quant import (
    BF16Store,
    Int4Linear,
    Int8RowScaled,
    Q4Linear,
    QEmbedding,
    QLMHead,
    dequant_q4_0,
    make_scales_zeros,
    q4_0_split_np,
    q4_0_to_int4pack,
    q6_k_dequant_np,
)

HF_REPO = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"  # config + tokenizer + chat template only
GGUF_REPO = "google/gemma-4-26B-A4B-it-qat-q4_0-gguf"
GGUF_FILE = "gemma-4-26B_q4_0-it.gguf"
GB = 1024**3


def _patch_rmsnorm():
    """Gemma4RMSNorm with the fused F.rms_norm kernel (bit-identical output, ~half the kernel launches)."""
    import torch.nn.functional as F

    def forward(self, x):
        w = self.weight.float() if self.with_scale else None
        return F.rms_norm(x.float(), (x.shape[-1],), w, self.eps).type_as(x)

    M.Gemma4RMSNorm.forward = forward


def _find_gguf():
    from huggingface_hub import hf_hub_download

    return hf_hub_download(GGUF_REPO, GGUF_FILE)


def _f32(g: GGUFFile, name, device, dtype=torch.bfloat16):
    return torch.from_numpy(np.array(g.raw(name)).view(np.float32).copy()).to(device=device, dtype=dtype)


def _q4_linear(g: GGUFFile, name, device, dense_format):
    t = g.tensors[name]
    cols, rows = t["dims"][0], t["dims"][1]
    qs, d = q4_0_split_np(g.raw(name), rows, cols)
    qs_t, d_t = torch.from_numpy(qs).to(device), torch.from_numpy(d).to(device)
    if dense_format == "bf16":
        lin = nn.Linear(cols, rows, bias=False, device="meta")
        lin.weight = nn.Parameter(dequant_q4_0(qs_t, d_t).view(rows, cols), requires_grad=False)
        return lin
    if dense_format == "q4-dequant":  # slow reference path (dequantise on every call)
        return Q4Linear(qs_t, d_t, rows, cols, chunk_rows=4096)
    packed, d_tr = q4_0_to_int4pack(qs_t, d_t)
    return Int4Linear(packed, make_scales_zeros(d_tr), rows, cols)


# ------------------------------------------------------------------------------------------- expert repack
# One expert = [gu_packed int32 | dn_packed int32 | gu_d fp16 [H/32, 2I] | dn_d fp16 [I/32, H]]
# -> same byte count as the Q4_0 expert in the GGUF (4-bit values + one fp16 scale per 32 weights).


def expert_layout(H, I):
    gu_p = 2 * I * H // 2
    dn_p = H * I // 2
    gu_d = (H // 32) * (2 * I) * 2
    dn_d = (I // 32) * H * 2
    o = np.cumsum([0, gu_p, dn_p, gu_d, dn_d]).tolist()
    return dict(gu_p=(o[0], o[1]), dn_p=(o[1], o[2]), gu_d=(o[2], o[3]), dn_d=(o[3], o[4]), nbytes=o[4])


def build_expert_cache_file(g: GGUFFile, path, n_layers, E, H, I, device, log=print):
    lay = expert_layout(H, I)
    tmp = path + ".tmp"
    t0 = time.time()
    with open(tmp, "wb") as f:
        for i in range(n_layers):
            gu = g.raw(f"blk.{i}.ffn_gate_up_exps.weight")
            dn = g.raw(f"blk.{i}.ffn_down_exps.weight")
            gu_b, dn_b = len(gu) // E, len(dn) // E
            out = torch.empty((E, lay["nbytes"]), dtype=torch.uint8, device=device)
            for e in range(E):
                qs, d = q4_0_split_np(gu[e * gu_b : (e + 1) * gu_b], 2 * I, H)
                p1, d1 = q4_0_to_int4pack(torch.from_numpy(qs).to(device), torch.from_numpy(d).to(device))
                qs, d = q4_0_split_np(dn[e * dn_b : (e + 1) * dn_b], H, I)
                p2, d2 = q4_0_to_int4pack(torch.from_numpy(qs).to(device), torch.from_numpy(d).to(device))
                for key, tens in (("gu_p", p1), ("dn_p", p2), ("gu_d", d1), ("dn_d", d2)):
                    a, b = lay[key]
                    out[e, a:b] = tens.contiguous().view(-1).view(torch.uint8)
            f.write(out.cpu().numpy().tobytes())
            del out
            log(f"[repack] layer {i + 1}/{n_layers}  ({time.time() - t0:.0f}s)")
    os.replace(tmp, path)


class OffloadedGemma4:
    def __init__(
        self,
        k="auto",
        policy="lru",
        vram_budget_gb=8.0,
        reserve_gb=1.6,
        pin_gb="auto",
        dense_format="int4",
        embed_format="bf16",
        device="cuda:0",
        ram_headroom_gb=4.0,
        max_pin_gb=6.4,
        verbose=True,
    ):
        self.device = torch.device(device)
        _patch_rmsnorm()
        self.policy_name = policy
        t0 = time.time()
        log = print if verbose else (lambda *a, **k: None)
        torch.cuda.set_device(self.device)

        full_cfg = AutoConfig.from_pretrained(HF_REPO)
        cfg = full_cfg.text_config
        cfg._attn_implementation = "sdpa"
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(HF_REPO)
        self.n_layers, self.n_experts, self.top_k = cfg.num_hidden_layers, cfg.num_experts, cfg.top_k_experts

        g = GGUFFile(_find_gguf())
        self.gguf = g
        log(f"[load] GGUF tensors: {len(g.tensors)}")

        # ---------------------------------------------------------------- skeleton on meta
        with torch.device("meta"):
            model = M.Gemma4ForCausalLM(cfg)
        model.eval()
        dev = self.device

        # embeddings / tied lm_head (Q6_K -> lossless int8 + fp32 per-16 scales), converted in row chunks
        t = g.tensors["token_embd.weight"]
        H, V = t["dims"]
        raw = g.raw("token_embd.weight")
        rb = H // 256 * 210
        CH = 16384
        if embed_format == "int8":
            q_gpu = torch.empty((V, H), dtype=torch.int8, device=dev)
            s_gpu = torch.empty((V, H // 16), dtype=torch.float32, device=dev)
        else:
            w_gpu = torch.empty((V, H), dtype=torch.bfloat16, device=dev)
        for r in range(0, V, CH):
            q, s = q6_k_dequant_np(raw[r * rb : (r + CH) * rb], min(CH, V - r), H)
            if embed_format == "int8":
                q_gpu[r : r + CH].copy_(torch.from_numpy(q))
                s_gpu[r : r + CH].copy_(torch.from_numpy(s))
            else:
                qt, st = torch.from_numpy(q).to(dev), torch.from_numpy(s).to(dev)
                w_gpu[r : r + CH] = (
                    (qt.view(qt.shape[0], -1, 16).float() * st.unsqueeze(-1)).view(qt.shape[0], H).to(torch.bfloat16)
                )
        if embed_format == "int8":
            store = Int8RowScaled(q_gpu, s_gpu, embed_scale=H**0.5)
        else:
            store = BF16Store(w_gpu, embed_scale=H**0.5)
        model.model.embed_tokens = QEmbedding(store)
        model.lm_head = QLMHead(store)
        log(f"[load] embeddings on GPU ({torch.cuda.memory_allocated() / GB:.2f} GB)")

        # ---------------------------------------------------------------- per layer non-expert weights
        norm_map = {
            "input_layernorm": "attn_norm",
            "post_attention_layernorm": "post_attention_norm",
            "pre_feedforward_layernorm": "ffn_norm",
            "post_feedforward_layernorm": "post_ffw_norm",
            "post_feedforward_layernorm_1": "post_ffw_norm_1",
            "post_feedforward_layernorm_2": "post_ffw_norm_2",
            "pre_feedforward_layernorm_2": "pre_ffw_norm_2",
        }
        act_fn = None
        P = lambda x: nn.Parameter(x, requires_grad=False)
        for i, layer in enumerate(model.model.layers):
            b = f"blk.{i}."
            at = layer.self_attn
            at.q_proj = _q4_linear(g, b + "attn_q.weight", dev, dense_format)
            at.k_proj = _q4_linear(g, b + "attn_k.weight", dev, dense_format)
            if at.v_proj is not None:
                at.v_proj = _q4_linear(g, b + "attn_v.weight", dev, dense_format)
            at.o_proj = _q4_linear(g, b + "attn_output.weight", dev, dense_format)
            at.q_norm.weight = P(_f32(g, b + "attn_q_norm.weight", dev))
            at.k_norm.weight = P(_f32(g, b + "attn_k_norm.weight", dev))
            layer.mlp.gate_proj = _q4_linear(g, b + "ffn_gate.weight", dev, dense_format)
            layer.mlp.up_proj = _q4_linear(g, b + "ffn_up.weight", dev, dense_format)
            layer.mlp.down_proj = _q4_linear(g, b + "ffn_down.weight", dev, dense_format)
            for hf_name, gg_name in norm_map.items():
                getattr(layer, hf_name).weight = P(_f32(g, b + gg_name + ".weight", dev))
            r = layer.router
            proj = nn.Linear(H, self.n_experts, bias=False, device="meta")
            proj.weight = P(_f32(g, b + "ffn_gate_inp.weight", dev).view(self.n_experts, H))
            r.proj = proj
            r.scale = P(_f32(g, b + "ffn_gate_inp.scale", dev))
            r.per_expert_scale = P(_f32(g, b + "ffn_down_exps.scale", dev))
            layer.layer_scalar = _f32(g, b + "layer_output_scale.weight", dev)
            act_fn = layer.experts.act_fn
            layer.experts = nn.Identity()  # placeholder, replaced below
        model.model.norm.weight = P(_f32(g, "output_norm.weight", dev))
        model.model.rotary_emb = M.Gemma4TextRotaryEmbedding(cfg, device=dev)

        left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
        assert not left, f"un-initialised tensors: {left[:10]}"
        torch.cuda.synchronize()
        dense_bytes = torch.cuda.memory_allocated()
        self.dense_bytes = dense_bytes
        log(f"[load] non-expert weights on GPU: {dense_bytes / GB:.2f} GB  ({time.time() - t0:.0f}s)")

        # ---------------------------------------------------------------- experts on CPU
        self.inter = g.tensors["blk.0.ffn_down_exps.weight"]["dims"][0]
        self.layout = expert_layout(H, self.inter)
        self.expert_bytes = self.layout["nbytes"]
        cache_dir = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache")), "moe_offload")
        os.makedirs(cache_dir, exist_ok=True)
        tv = torch.__version__.split("+")[0]
        cpath = os.path.join(cache_dir, f"gemma4-26b-a4b-qat-q4_0.experts.int4pack.torch{tv}.bin")
        if not os.path.exists(cpath):
            log(f"[load] one-time repack of routed experts -> {cpath}")
            build_expert_cache_file(g, cpath, self.n_layers, self.n_experts, H, self.inter, dev, log)
        self.expert_file = cpath
        mm = np.memmap(cpath, dtype=np.uint8, mode="r").reshape(self.n_layers, self.n_experts, self.expert_bytes)
        layer_bytes = self.expert_bytes * self.n_experts
        if pin_gb == "auto":
            # Windows/WDDM refuses page-locked allocations beyond ~8.4 GB on this machine (measured), and a failed
            # cuMemHostAlloc can destabilise the context -> stay safely below.
            pin_budget = max(0.0, min(psutil.virtual_memory().available - ram_headroom_gb * GB, max_pin_gb * GB))
        else:
            pin_budget = float(pin_gb) * GB
        n_pin = int(min(self.n_layers, pin_budget // layer_bytes))
        log(
            f"[load] expert = {self.expert_bytes / 2**20:.2f} MiB, layer = {layer_bytes / GB:.2f} GB; "
            f"pinning {n_pin}/{self.n_layers} layers ({n_pin * layer_bytes / GB:.1f} GB), rest pageable (memmap)"
        )
        self.sources, self.pinned_layers = [], []
        # allocate all page-locked memory up front (small staging ring first), before the memmap fills the
        # OS file cache; cuMemHostAlloc failures under RAM pressure just make that layer pageable.
        # warm PyTorch's own pinned host buffers (nonzero/where, async D2H) before the big pins take the room
        _w = torch.arange(4096, device=dev)
        torch.nonzero(_w > 7).cpu()
        _w.to("cpu", non_blocking=True)
        torch.cuda.synchronize()
        ring = StagingRing(self.expert_bytes) if n_pin < self.n_layers else None
        pinned = []
        for i in range(n_pin):
            try:
                pinned.append(torch.empty((self.n_experts, self.expert_bytes), dtype=torch.uint8, pin_memory=True))
            except (RuntimeError, torch.AcceleratorError) as ex:
                log(f"[load] pinning layer {i} failed ({str(ex).splitlines()[0]}); remaining layers pageable")
                break
        if len(pinned) < self.n_layers and ring is None:
            ring = StagingRing(self.expert_bytes)
        for i in range(self.n_layers):
            if i < len(pinned):
                src = pinned[i]
                for e0 in range(0, self.n_experts, 16):
                    src[e0 : e0 + 16].copy_(torch.from_numpy(np.array(mm[i, e0 : e0 + 16])))
                self.pinned_layers.append(i)
            else:
                src = _PageableExperts(mm[i], ring)
            self.sources.append(src)
        self.n_pinned = len(self.pinned_layers)
        log(
            f"[load] experts staged on CPU: {self.n_pinned} layers pinned, {self.n_layers - self.n_pinned} pageable "
            f"({time.time() - t0:.0f}s)"
        )

        # ---------------------------------------------------------------- choose k
        free, total = torch.cuda.mem_get_info()
        used_by_others = total - free - torch.cuda.memory_reserved()  # CUDA context, display, other apps
        budget = vram_budget_gb * GB - used_by_others - torch.cuda.memory_reserved() - reserve_gb * GB
        per_k = self.expert_bytes * self.n_layers
        k_fit = int(budget // per_k)
        if k == "auto":
            k = k_fit
        k = min(int(k), self.n_experts)
        if k < self.top_k:
            raise RuntimeError(f"k={k} < top_k={self.top_k}: not enough VRAM for the slots (fit={k_fit})")
        self.k, self.k_fit = k, k_fit
        log(
            f"[load] VRAM: budget {vram_budget_gb} GB, non-expert {dense_bytes / GB:.2f} GB, "
            f"other {used_by_others / GB:.2f} GB, reserve {reserve_gb} GB -> k_fit={k_fit}; "
            f"using k={k} slots/layer ({k * per_k / GB:.2f} GB)"
        )

        # ---------------------------------------------------------------- install caches
        self.recorder = Recorder(self.n_layers)
        self.copy_stream = torch.cuda.Stream(device=dev)
        self.caches, self.expert_modules = [], []
        for i, layer in enumerate(model.model.layers):
            src = self.sources[i]
            cache = ExpertSlotCache(i, k, src, make_policy(policy), dev, self.copy_stream, self.recorder)
            mod = OffloadedExperts(cache, H, self.inter, act_fn, self.layout)
            layer.experts = mod
            self.caches.append(cache)
            self.expert_modules.append(mod)
        torch.cuda.synchronize()
        self.model = model
        self._probe_launch(store, log)
        self.load_seconds = time.time() - t0
        log(
            f"[load] ready in {self.load_seconds:.0f}s; GPU allocated {torch.cuda.memory_allocated() / GB:.2f} GB, "
            f"reserved {torch.cuda.memory_reserved() / GB:.2f} GB"
        )

    def _probe_launch(self, store, log, tries=12, wait=5.0):
        """On Windows/WDDM the first kernel launches can fail with 'CUDA error: out of memory' while the OS is
        still reclaiming page-locked memory of a process that just exited.  Wait for it instead of crashing."""
        ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        for i in range(tries):
            try:
                with torch.inference_mode():
                    store.logits(store.embed(ids))
                torch.cuda.synchronize()
                return
            except torch.AcceleratorError as ex:
                if "out of memory" not in str(ex) or i == tries - 1:
                    raise
                log(f"[load] GPU not ready yet ({str(ex).splitlines()[0]}); retrying in {wait:.0f}s")
                time.sleep(wait)

    # ------------------------------------------------------------------ policy control
    def set_policy(self, name, oracle_steps=None):
        """oracle_steps: per-layer list of steps (the future access trace; required for belady)."""
        if name == "belady" and oracle_steps is None:
            raise ValueError("belady needs the future access trace (oracle_steps)")
        self.policy_name = name
        for i, c in enumerate(self.caches):
            fut = oracle_steps[i] if oracle_steps is not None else None
            c.policy = make_policy(name, fut)
            c.reset()

    def set_oracle(self, oracle_steps):
        """Check live routing against a recorded trace (replay); does not change the policy."""
        for i, m in enumerate(self.expert_modules):
            m.oracle = None if oracle_steps is None else [tuple(s) for s in oracle_steps[i]]

    def reset_caches(self):
        for c in self.caches:
            c.reset()
        self.recorder.reset()


class StagingRing:
    """A few pinned bounce buffers shared by all pageable layers: memmap -> pinned buffer (CPU memcpy) ->
    async H2D on the copy stream.  Each buffer carries the event of the last copy that read it."""

    def __init__(self, nbytes, n=12):
        self.bufs = [torch.empty(nbytes, dtype=torch.uint8, pin_memory=True) for _ in range(n)]
        self.np = [b.numpy() for b in self.bufs]
        self.events = [None] * n
        self.i = 0
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(max_workers=4)

    def stage(self, mm_row):
        j = self.i
        self.i = (self.i + 1) % len(self.bufs)
        if self.events[j] is not None:
            self.events[j].synchronize()  # previous H2D out of this buffer must be done
        np.copyto(self.np[j], mm_row)
        return j, self.bufs[j]

    def stage_many(self, rows):
        """Stage several memmap rows at once; the host memcpys run in parallel (numpy releases the GIL)."""
        if len(rows) == 1:
            return [self.stage(rows[0])]
        picks = []
        for _ in rows:
            j = self.i
            self.i = (self.i + 1) % len(self.bufs)
            if self.events[j] is not None:
                self.events[j].synchronize()
            picks.append(j)
        list(self.pool.map(lambda a: np.copyto(self.np[a[0]], a[1]), zip(picks, rows)))
        return [(j, self.bufs[j]) for j in picks]

    def mark(self, j, ev):
        self.events[j] = ev


class _PageableExperts:
    """Pageable expert source backed by a memmap of the repacked expert file (layers that don't fit in pinned
    RAM).  Rows are bounced through a shared pinned StagingRing so the H2D copy can still be async."""

    def __init__(self, mm_layer, ring: StagingRing):
        self.mm = mm_layer
        self.shape = mm_layer.shape
        self.ring = ring

    def is_pinned(self):
        return False