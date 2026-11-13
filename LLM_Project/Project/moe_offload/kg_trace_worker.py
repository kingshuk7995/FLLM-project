"""Trace + FIFO worker for one GPU (used by kaggle_lcb.py).

python kg_trace_worker.py <run_dir> <gguf> <device> <deadline_unix> <k> <mm_dtype> <qid> [<qid> ...]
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
    ax0.imshow(
        np.array([[1 if c == "T" else 0 for c in phases]]),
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
    im = ax.imshow(m.T, aspect="auto", cmap=cmap, vmin=-0.5, vmax=8.5, interpolation="nearest")
    ax.set_ylabel("layer")
    ax.set_xlabel("generated token")
    cb = fig.colorbar(im, ax=[ax0, ax], ticks=range(9), fraction=0.02, pad=0.01)
    cb.set_label("misses (of 8 experts)")
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def main():
    out, gguf, device, deadline, k, mmd = sys.argv[1:7]
    qids = sys.argv[7:]
    deadline, k = float(deadline), int(k)
    import torch
    from transformers import AutoTokenizer

    from simulate import simulate
    from t4_trace import Tracer

    tok = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it-qat-q4_0-unquantized")
    open_id, close_id = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
    tr = Tracer(gguf, device)
    mm_dtype = torch.float16 if mmd == "fp16" else torch.float32
    for q in qids:
        if time.time() > deadline:
            print(f"[trace {device}] deadline reached, stopping", flush=True)
            break
        dst = os.path.join(out, "trace", f"{q}.npz")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        try:
            g = json.load(open(os.path.join(out, "gen", f"{q}.json"), encoding="utf-8"))
            p_ids = tok(g["prompt"], add_special_tokens=False)["input_ids"]
            o_ids = tok(g["thinking"] + g["answer"], add_special_tokens=False)["input_ids"]
            tr_, used = tr.trace(p_ids + o_ids, mm_dtype=mm_dtype)
            P, T, L = len(p_ids), len(o_ids), tr.L
            pre = [np.unique(tr_[:P, l]) for l in range(L)]
            steps = [
                [(int(e),) for e in pre[l]] + [tuple(sorted(map(int, tr_[P + t, l]))) for t in range(T)]
                for l in range(L)
            ]
            s = simulate(steps, [len(x) for x in pre], k, "fifo")
            ph = phases_of(o_ids, open_id, close_id)
            tmp = dst + ".tmp.npz"
            np.savez_compressed(
                tmp,
                prompt_len=P,
                gen_ids=np.array(o_ids, np.int32),
                topk=tr_,
                fifo_decode=s["decode_misses"],
                fifo_prefill=s["prefill_misses"],
                phases=np.frombuffer(ph.encode(), np.uint8),
                k=k,
                trace_dtype=used,
            )
            os.replace(tmp, dst)
            heatmap_png(
                os.path.join(out, "heatmaps", f"{q}.png"),
                s["decode_misses"],
                ph,
                f"{q}  {g['title']}  [{g['difficulty']}]",
                k,
            )
            print(
                f"[trace {device}] {q}: {P}+{T} tok ({used}), FIFO {s['decode_misses'].sum() / max(T, 1):.1f} "
                f"misses/token, {time.time() - t0:.0f}s",
                flush=True,
            )
        except Exception as ex:  # one bad question must not stop the run
            print(f"[trace {device}] {q}: FAILED {type(ex).__name__}: {ex}", flush=True)
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()