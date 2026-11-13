"""Parameter and byte counts of the model, read from the GGUF header only (no weights are loaded).

    python tools/model_stats.py [--gguf path]   -> runs/<id>-model-stats/model_stats.json

Saves the numbers §1 of WRITEUP.md uses (total, routed-expert, shared and active parameters, bytes per Q4_0
expert) so they come from a file in the repository, and checks them against the constants in moecache/common.py.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moecache import common as C
from moecache.common import find_gguf, make_run, write_json
from moecache.vendor.gguf_reader import GGUFFile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf")
    a = ap.parse_args()
    path = a.gguf or find_gguf()
    g = GGUFFile(path)
    t, m = g.tensors, g.meta

    L, E, k = m["gemma4.block_count"], m["gemma4.expert_count"], m["gemma4.expert_used_count"]
    n = {name: int(np.prod(v["dims"])) for name, v in t.items()}
    routed = sum(v for name, v in n.items() if "_exps." in name and name.endswith(".weight"))
    total = sum(n.values())
    shared = total - routed
    per_expert_bytes = (t["blk.0.ffn_gate_up_exps.weight"]["nbytes"] + t["blk.0.ffn_down_exps.weight"]["nbytes"]) // E
    parts = os.path.normpath(path).split(os.sep)
    revision = parts[parts.index("snapshots") + 1] if "snapshots" in parts else None

    out = dict(
        gguf=dict(repo=C.GGUF_REPO, file=os.path.basename(path), revision=revision, size_bytes=os.path.getsize(path)),
        meta={key: m[key] for key in sorted(m) if key.startswith("gemma4.") and not isinstance(m[key], list)},
        params=dict(
            total=total,
            routed_experts=routed,
            per_expert=routed // (L * E),
            shared=shared,
            embedding=n["token_embd.weight"],
            active_per_token=shared + routed * k // E,
        ),
        bytes=dict(
            per_expert_q4=per_expert_bytes,
            per_param_q4=per_expert_bytes / (routed // (L * E)),
            routed_experts=sum(v["nbytes"] for name, v in t.items() if "_exps." in name),
            shared=sum(v["nbytes"] for name, v in t.items() if "_exps." not in name),
        ),
    )
    # the constants every other script imports must agree with the file
    assert (L, E, k) == (C.N_LAYERS, C.N_EXPERTS, C.TOP_K_EXPERTS), (L, E, k)
    assert m["gemma4.embedding_length"] == C.HIDDEN and m["gemma4.expert_feed_forward_length"] == C.EXPERT_INTERMEDIATE
    assert out["params"]["per_expert"] == 3 * C.HIDDEN * C.EXPERT_INTERMEDIATE
    assert per_expert_bytes == C.BYTES_PER_EXPERT_Q4

    run = make_run("model-stats", dict(gguf=path))
    write_json(os.path.join(run, "model_stats.json"), out)
    p = out["params"]
    print(
        f"total {p['total'] / 1e9:.2f}B, routed experts {p['routed_experts'] / 1e9:.2f}B, "
        f"shared {p['shared'] / 1e9:.2f}B, active {p['active_per_token'] / 1e9:.2f}B; "
        f"{per_expert_bytes} bytes per expert -> {run}"
    )


if __name__ == "__main__":
    main()
