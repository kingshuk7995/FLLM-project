"""Routing trace + FIFO simulation for generated answers (run by lcb_suite.py as a subprocess).

  python route_worker.py <run_dir> <question_id> [<question_id> ...]

For each question: tokenize prompt + generated text with the Gemma tokenizer, run one teacher-forced chunked
forward through the offloaded engine (recording every token's top-8 experts in all 30 layers), simulate the
FIFO slot cache (k slots per layer, same code as the live cache) and save trace/<qid>.npz + heatmaps/<qid>.png.
"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def phases_of(ids, open_id, close_id):
    ph, state = [], "A"
    for t in ids:
        if t == open_id:
            state = "T"
        ph.append(state)
        if t == close_id:
            state = "A"
    return "".join(ph)


def heatmap_png(path, m, phases, title, k):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    T, _ = m.shape
    w = min(40, max(8, T / 180))
    fig, (ax0, ax) = plt.subplots(
        2, 1, figsize=(w, 5.2), gridspec_kw=dict(height_ratios=[1, 14], hspace=0.04), sharex=True
    )
    strip = np.array([[1 if c == "T" else 0 for c in phases]])
    ax0.imshow(
        strip,
        aspect="auto",
        cmap=ListedColormap(["#e7ebf2", "#7a8090"]),
        interpolation="nearest",
        extent=(-0.5, T - 0.5, 0, 1),
    )
    ax0.set_yticks([])
    ax0.set_title(f"{title}   (FIFO, k={k}; strip: dark = thinking, light = answer)", fontsize=10, loc="left")
    cmap = ListedColormap(
        ["#f4f7fb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281", "#0d366b"]
    )
    im = ax.imshow(m.T, aspect="auto", cmap=cmap, vmin=-0.5, vmax=8.5, interpolation="nearest", origin="upper")
    ax.set_ylabel("layer")
    ax.set_xlabel("generated token")
    cb = fig.colorbar(im, ax=[ax0, ax], ticks=range(9), fraction=0.02, pad=0.01)
    cb.set_label("misses (of 8 experts)")
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main():
    out, qids = sys.argv[1], sys.argv[2:]
    import torch

    from engine import routing_trace
    from loader import OffloadedGemma4
    from simulate import simulate

    om = OffloadedGemma4(verbose=False)
    tok = om.tokenizer
    open_id = tok.convert_tokens_to_ids("<|channel>")
    close_id = tok.convert_tokens_to_ids("<channel|>")
    for q in qids:
        t0 = time.time()
        g = json.load(open(os.path.join(out, "gen", f"{q}.json"), encoding="utf-8"))
        p_ids = tok(g["prompt"], add_special_tokens=False)["input_ids"]
        o_ids = tok(g["thinking"] + g["answer"], add_special_tokens=False)["input_ids"]
        tr = routing_trace(om, p_ids + o_ids)  # [P+T, L, 8]
        P, T, L = len(p_ids), len(o_ids), om.n_layers
        pre_sets = [np.unique(tr[:P, l]) for l in range(L)]
        steps = [
            [(int(e),) for e in pre_sets[l]] + [tuple(sorted(map(int, tr[P + t, l]))) for t in range(T)]
            for l in range(L)
        ]
        s = simulate(steps, [len(x) for x in pre_sets], om.k, "fifo")
        ph = phases_of(o_ids, open_id, close_id)
        np.savez_compressed(
            os.path.join(out, "trace", f"{q}.npz"),
            prompt_len=P,
            gen_ids=np.array(o_ids, np.int32),
            topk=tr,
            fifo_decode=s["decode_misses"],
            fifo_prefill=s["prefill_misses"],
            phases=np.frombuffer(ph.encode(), np.uint8),
            k=om.k,
        )
        heatmap_png(
            os.path.join(out, "heatmaps", f"{q}.png"),
            s["decode_misses"],
            ph,
            f"{q}  {g['title']}  [{g['difficulty']}]",
            om.k,
        )
        print(
            f"[route] {q}: {P}+{T} tok, FIFO {s['decode_misses'].sum() / max(T, 1):.1f} misses/token, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()