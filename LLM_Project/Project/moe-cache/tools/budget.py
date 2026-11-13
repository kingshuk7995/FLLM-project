"""Memory budget (Gate 0): bytes per expert, the 8 GB deployment and the 2x T4 engines.

python tools/budget.py [--gguf path]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moecache.common import find_gguf
from moecache.vendor.gguf_reader import GGUFFile

GiB = 2**30


def kv_bytes_per_seq(n_tokens, hidden_layers, heads):
    """KV cache size per sequence, layer by layer: sliding layers keep a window, full layers every token (fp32)."""
    total = 0
    for sliding, dim in heads:
        total += 2 * dim * 4 * (min(1024, n_tokens) if sliding else n_tokens)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf")
    ap.add_argument("--tokens", type=int, default=4800, help="longest sequence to budget for (prompt + 4608)")
    ap.add_argument("--batch", type=int, default=8, help="sequences decoded concurrently")
    ap.add_argument("--gpu-gb", type=float, default=15.1, help="usable memory of one T4 (16 GB minus driver)")
    a = ap.parse_args()
    g = GGUFFile(a.gguf or find_gguf())
    t = g.tensors
    L = max(int(n.split(".")[1]) for n in t if n.startswith("blk.")) + 1
    E = t["blk.0.ffn_down_exps.scale"]["dims"][0]
    expert_bytes = (t["blk.0.ffn_gate_up_exps.weight"]["nbytes"] + t["blk.0.ffn_down_exps.weight"]["nbytes"]) // E
    all_experts = expert_bytes * E * L
    other = sum(v["nbytes"] for n, v in t.items() if "_exps" not in n)
    embed = t["token_embd.weight"]["nbytes"]
    print(f"layers={L} experts/layer={E} bytes/expert={expert_bytes} ({expert_bytes / 2**20:.2f} MiB)")
    print(
        f"all experts {all_experts / GiB:.2f} GiB; non-expert weights {other / GiB:.2f} GiB "
        f"(of which embeddings {embed / GiB:.2f})"
    )

    # layer KV dims: sliding head_dim 256 x 8 heads, global layers head_dim 512 x 2 heads
    heads = [(i % 6 != 5, 2048 if i % 6 != 5 else 1024) for i in range(L)]
    kv = kv_bytes_per_seq(a.tokens, L, heads)
    print(
        f"KV cache at {a.tokens} tokens: {kv / GiB:.2f} GiB per sequence (fp32, K+V; sliding layers are window-capped)"
    )

    print("\n-- 8 GB deployment (the report's scenario) --")
    budget = 8 * GiB
    k29 = expert_bytes * 29 * L
    used = k29 + other + kv
    print(
        f"29 slots/layer {k29 / GiB:.2f} + other {other / GiB:.2f} + KV {kv / GiB:.2f} = {used / GiB:.2f} GiB of 8.00 "
        f"-> {'FITS' if used <= budget else 'DOES NOT FIT'}"
    )
    free = budget - other - kv
    print(
        f"true capacity with this estimate: {free // (expert_bytes * L)} slots/layer "
        f"(the report used 29, and bf16/int4 slot packing differs slightly)"
    )

    print(f"\n-- Kaggle 2x T4 ({a.gpu_gb:.1f} GB usable each) --")
    base_stream = 2.19 * GiB  # measured on a T4 in the original Kaggle log ('[tracer] ready')
    stream_buf = expert_bytes * E
    dequant_peak = 16 * 4 * (2 * 704 + 704) * 2816  # one group of 16 experts in fp32
    print(
        f"stream engine (one process per GPU): base {base_stream / GiB:.2f} + layer buffer {stream_buf / GiB:.2f} "
        f"+ dequant group {dequant_peak / GiB:.2f} GiB"
    )
    window = 1024
    ckpt = L * window * 2816 * 4
    live_layer = window * 8 * 2816 * 4 + 128 * dequant_peak / 16
    head = window * 262144 * 4 + 262144 * 2816 * 4
    train = base_stream + stream_buf + ckpt + live_layer + head
    print(
        f"router training, window {window} tokens: checkpoints {ckpt / GiB:.2f} + live layer {live_layer / GiB:.2f} "
        f"+ head graph {head / GiB:.2f}; peak about {train / GiB:.1f} GiB of {a.gpu_gb} -> "
        f"{'FITS' if train <= a.gpu_gb * GiB else 'DOES NOT FIT'}"
    )
    per_gpu = all_experts / 2 + other / 2 + embed / 2
    for b in (4, 8, 16, 32):
        kv_b = kv * b / 2
        tot = per_gpu + kv_b
        print(
            f"resident engine (one process, both GPUs), batch {b:2d}: per GPU {per_gpu / GiB:.1f} weights + "
            f"{kv_b / GiB:.1f} KV = {tot / GiB:.1f} GiB -> {'FITS' if tot <= (a.gpu_gb - 1) * GiB else 'DOES NOT FIT'}"
        )


if __name__ == "__main__":
    main()
