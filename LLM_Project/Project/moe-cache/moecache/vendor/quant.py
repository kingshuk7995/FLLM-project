"""GGML Q4_0 / Q6_K dequantization in plain PyTorch + GPU-resident quantized modules.

Q4_0 block (32 weights, 18 bytes):  fp16 d | 16 bytes qs
    w[j]    = d * ((qs[j] & 0xF) - 8)        j = 0..15
    w[j+16] = d * ((qs[j] >> 4)  - 8)

Inside this project, Q4_0 matrices are stored *split*:  qs [rows, nb, 16] uint8  and  d [rows, nb] fp16,
which makes GPU dequantisation a handful of vectorised ops.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

Q4_BLOCK, Q4_BYTES = 32, 18
Q6_BLOCK, Q6_BYTES = 256, 210


# ----------------------------------------------------------------------------- numpy (CPU) helpers
def q4_0_split_np(raw: np.ndarray, rows: int, cols: int):
    """raw uint8 GGUF bytes of a [rows, cols] Q4_0 matrix -> (qs [rows, nb, 16] u8, d [rows, nb] f16)."""
    nb = cols // Q4_BLOCK
    blk = np.asarray(raw).reshape(rows, nb, Q4_BYTES)
    d = np.ascontiguousarray(blk[..., :2]).view(np.float16).reshape(rows, nb)
    qs = np.ascontiguousarray(blk[..., 2:])
    return qs, d


def q6_k_dequant_np(raw: np.ndarray, rows: int, cols: int, out_dtype=np.float32):
    """Q6_K -> dense [rows, cols].  Returns (int8 q [rows, cols], fp32 scale [rows, cols//16])
    such that w = q * scale  (exact: d*sc is computed in fp32)."""
    nb = cols // Q6_BLOCK
    blk = np.asarray(raw).reshape(rows * nb, Q6_BYTES)
    ql = blk[:, :128].reshape(-1, 2, 64)
    qh = blk[:, 128:192].reshape(-1, 2, 32)
    sc = blk[:, 192:208].view(np.int8).reshape(-1, 16).astype(np.float32)
    d = np.ascontiguousarray(blk[:, 208:210]).view(np.float16).astype(np.float32).reshape(-1, 1)
    a, b = ql[:, :, :32], ql[:, :, 32:]
    q1 = (a & 0xF) | ((qh & 3) << 4)
    q2 = (b & 0xF) | (((qh >> 2) & 3) << 4)
    q3 = (a >> 4) | (((qh >> 4) & 3) << 4)
    q4 = (b >> 4) | (((qh >> 6) & 3) << 4)
    q = np.concatenate([q1, q2, q3, q4], axis=2).astype(np.int16) - 32  # [N, 2, 128]
    q = q.reshape(rows, cols).astype(np.int8)
    scale = (d * sc).reshape(rows, cols // 16)
    return q, scale


# ----------------------------------------------------------------------------- torch (GPU) dequant
def dequant_q4_0(qs: torch.Tensor, d: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """qs [..., nb, 16] uint8, d [..., nb] fp16  ->  [..., nb*32] dtype."""
    lo = qs & 0xF
    hi = qs >> 4
    q = torch.cat([lo, hi], dim=-1).to(dtype) - 8  # [..., nb, 32]
    w = q * d.to(dtype).unsqueeze(-1)
    return w.flatten(-2)


def pick_inner_k_tiles(K: int) -> int:
    for itk in (8, 4, 2):
        if K % (itk * 16) == 0:
            return itk
    raise ValueError(f"K={K} not supported by int4pack")


def q4_0_to_int4pack(qs: torch.Tensor, d: torch.Tensor):
    """GPU: Q4_0 (qs [N, nb, 16] u8, d [N, nb] f16) -> (packed int32 for torch._weight_int4pack_mm,
    d_t [K/32, N] fp16).  tinygemm dequantises  w = (q - 8) * scale + zero  with group size 32, so with
    zero = 0 and scale = d this is exactly Q4_0 (scale rounded to bf16, as any bf16 dequant would)."""
    N, nb, _ = qs.shape
    K = nb * 32
    vals = torch.cat([qs & 0xF, qs >> 4], dim=-1).reshape(N, K)  # natural element order
    pairs = ((vals[:, 0::2] << 4) | vals[:, 1::2]).contiguous()  # [N, K/2] u8
    packed = torch._convert_weight_to_int4pack(pairs, pick_inner_k_tiles(K))
    return packed, d.t().contiguous()


def make_scales_zeros(d_t: torch.Tensor) -> torch.Tensor:
    """d_t [..., K/32, N] fp16 -> [..., K/32, N, 2] bf16 (scale, zero=0)."""
    s = d_t.to(torch.bfloat16)
    return torch.stack([s, torch.zeros_like(s)], dim=-1).contiguous()


def int4_mm(x2d: torch.Tensor, packed: torch.Tensor, sz: torch.Tensor) -> torch.Tensor:
    return torch._weight_int4pack_mm(x2d, packed, 32, sz)


class Int4Linear(nn.Module):
    """Bias-free linear with a GPU-resident Q4_0 weight, executed by the fused tinygemm int4 kernel."""

    def __init__(self, packed, sz, out_features, in_features):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("packed", packed, persistent=False)
        self.register_buffer("sz", sz, persistent=False)

    def forward(self, x):
        shp = x.shape
        y = int4_mm(x.reshape(-1, shp[-1]).to(torch.bfloat16).contiguous(), self.packed, self.sz)
        return y.view(*shp[:-1], self.out_features).to(x.dtype)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, Q4_0/int4pack"


class Q4Linear(nn.Module):
    """Bias-free linear whose weight lives on the GPU in Q4_0 and is dequantised on every call."""

    def __init__(self, qs: torch.Tensor, d: torch.Tensor, out_features: int, in_features: int, chunk_rows: int = 0):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("qs", qs, persistent=False)
        self.register_buffer("d", d, persistent=False)
        self.chunk_rows = chunk_rows

    def forward(self, x):
        if not self.chunk_rows or self.out_features <= self.chunk_rows:
            return F.linear(x, dequant_q4_0(self.qs, self.d, x.dtype))
        outs = [
            F.linear(x, dequant_q4_0(self.qs[i : i + self.chunk_rows], self.d[i : i + self.chunk_rows], x.dtype))
            for i in range(0, self.out_features, self.chunk_rows)
        ]
        return torch.cat(outs, dim=-1)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, Q4_0"


class Int8RowScaled(nn.Module):
    """Holds a [vocab, hidden] matrix as int8 q + fp32 per-16 scales (lossless repack of Q6_K).
    Serves both as the (scaled) token embedding and as the tied lm_head."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor, embed_scale: float = 1.0, chunk_rows: int = 16384):
        super().__init__()
        self.vocab, self.hidden = q.shape
        self.register_buffer("q", q, persistent=False)  # int8 [V, H]
        self.register_buffer("scale", scale, persistent=False)  # fp32 [V, H/16]
        self.embed_scale = embed_scale
        self.chunk_rows = chunk_rows

    def _rows(self, q, s, dtype):
        return (q.view(q.shape[0], -1, 16).to(torch.float32) * s.unsqueeze(-1)).to(dtype).flatten(-2)

    def embed(self, ids, dtype=torch.bfloat16):
        flat = ids.reshape(-1)
        w = self._rows(self.q[flat], self.scale[flat], dtype)
        # HF: embedding(ids) * embed_scale.to(weight dtype)   (bf16 rounding of sqrt(hidden) is intentional)
        es = torch.tensor(self.embed_scale, dtype=dtype, device=w.device)
        return (w * es).view(*ids.shape, self.hidden)

    def logits(self, h):
        outs = []
        for i in range(0, self.vocab, self.chunk_rows):
            w = self._rows(self.q[i : i + self.chunk_rows], self.scale[i : i + self.chunk_rows], h.dtype)
            outs.append(F.linear(h, w))
        return torch.cat(outs, dim=-1)


class BF16Store(nn.Module):
    """Dense bf16 [vocab, hidden] matrix (Q6_K dequantised once) used as embedding and tied lm_head.
    Faster per token than Int8RowScaled (one GEMV instead of chunked dequant), costs ~0.55 GB more VRAM."""

    def __init__(self, w: torch.Tensor, embed_scale: float = 1.0):
        super().__init__()
        self.vocab, self.hidden = w.shape
        self.register_buffer("w", w, persistent=False)
        self.embed_scale = embed_scale

    def embed(self, ids, dtype=torch.bfloat16):
        es = torch.tensor(self.embed_scale, dtype=self.w.dtype, device=self.w.device)
        return F.embedding(ids, self.w) * es

    def logits(self, h):
        return F.linear(h, self.w)


class QEmbedding(nn.Module):
    def __init__(self, store):
        super().__init__()
        self.store = store

    def forward(self, ids):
        return self.store.embed(ids)


class QLMHead(nn.Module):
    def __init__(self, store):
        super().__init__()
        self.store = store

    def forward(self, h):
        return self.store.logits(h)
