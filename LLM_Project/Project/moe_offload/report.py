"""Build a self-contained HTML report from a results directory written by run_experiment.py.
python report.py results/<run>            -> results/<run>/report.html
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulate import expert_miss_counts

POLS = ["fifo", "lru", "belady"]
N_BINS = 120  # token bins for the layer x token heatmap
TL_POINTS = 600  # max points in the timeline

def item_payload(d, tag, meta):
    info = json.load(open(os.path.join(d, tag + ".json"), encoding="utf-8"))
    z = np.load(os.path.join(d, tag + ".npz"))
    k, L, K = meta["k"], meta["n_layers"], meta["top_k"]
    T = int(z["decode_topk"].shape[0])
    phases = bytes(z["phases"]).decode()[:T]
    pols = [p for p in POLS if f"live_{p}_decode" in z.files or f"sim_{p}_k{k}_decode" in z.files]

    def dec(p):
        key = f"live_{p}_decode" if f"live_{p}_decode" in z.files else f"sim_{p}_k{k}_decode"
        return z[key].astype(np.int32)  # [T, L]

    per = {}
    for p in pols:
        m = dec(p)
        tot = m.sum(1)  # misses per token (all layers)
        w = max(1, T // TL_POINTS)
        # rolling mean (window 32) sampled every w tokens
        win = 32
        cs = np.concatenate([[0], np.cumsum(tot)])
        roll = [(cs[i + 1] - cs[max(0, i + 1 - win)]) / (i + 1 - max(0, i + 1 - win)) for i in range(T)]
        bins = np.array_split(np.arange(T), min(N_BINS, max(T, 1)))
        heat = [[int(m[b, l].sum()) for b in bins] for l in range(L)]
        by_phase = {}
        for ph in "TA":
            mask = np.array([c == ph for c in phases], dtype=bool)
            n = int(mask.sum())
            by_phase[ph] = dict(
                tokens=n, misses=int(m[mask].sum()) if n else 0, rate=float(m[mask].sum() / (n * L * K)) if n else None
            )
        per[p] = dict(
            total=int(m.sum()),
            per_token=float(tot.mean()) if T else 0.0,
            rate=float(m.sum() / max(1, T * L * K)),
            prefill=int(z[f"live_{p}_prefill"].sum())
            if f"live_{p}_prefill" in z.files
            else int(z[f"sim_{p}_k{k}_prefill"].sum()),
            layer_rate=[float(x) for x in m.sum(0) / max(1, T * K)],
            timeline=[round(float(roll[i]), 2) for i in range(0, T, w)],
            heat=heat,
            phase=by_phase,
            live=f"live_{p}_decode" in z.files,
        )
    # k sweep (simulated)
    sweep = {}
    for p in POLS:
        pts = []
        for kk in meta["k_grid"]:
            key = f"sim_{p}_k{kk}_decode_layer"
            if key in z.files:
                pts.append([kk, float(z[key].sum() / max(1, T * L * K)), int(z[key].sum())])
        sweep[p] = pts
    bins = np.array_split(np.arange(T), min(N_BINS, max(T, 1)))
    bin_edges = [[int(b[0]), int(b[-1])] for b in bins if len(b)]
    bin_phase = [phases[b[len(b) // 2]] if len(b) else "A" for b in bins]
    # expert attribution (re-simulated at live k from the stored routing trace)
    experts = {}
    steps = None
    if "prefill_experts" in z.files:
        pre = z["prefill_experts"]
        steps = [
            [(int(e),) for e in np.nonzero(pre[l])[0]]
            + [tuple(sorted(map(int, z["decode_topk"][t, l]))) for t in range(T)]
            for l in range(L)
        ]
        n_pre = [int(pre[l].sum()) for l in range(L)]
        for p in pols:
            experts[p] = expert_miss_counts(steps, n_pre, k, p, meta["n_experts"]).tolist()
    usage = np.zeros((L, meta["n_experts"]), dtype=np.int32)
    for l in range(L):
        np.add.at(usage[l], z["decode_topk"][:, l, :].reshape(-1), 1)
    w = max(1, T // TL_POINTS)
    gpath = os.path.join(d, tag + ".grade.json")
    grade = None
    if os.path.exists(gpath):
        g = json.load(open(gpath, encoding="utf-8"))
        ff = g.get("first_failure") or None
        grade = dict(
            verdict=g["verdict"],
            all=g["all"],
            private=g["private"],
            public=g["public"],
            code=(g.get("code") or "")[:12000],
            first_failure=None
            if not ff
            else dict(src=ff["src"], verdict=ff["verdict"], detail=str(ff.get("detail", ""))[:400]),
            counts={v: sum(t["verdict"] == v for t in g["tests"]) for v in ("AC", "WA", "TLE", "RE", "skipped")},
        )
    return dict(
        grade=grade,
        tag=tag,
        qid=info["question_id"],
        title=info["title"],
        difficulty=info["difficulty"],
        platform=info["platform"],
        prompt_tokens=info["prompt_tokens"],
        generated=info["generated_tokens"],
        decode_steps=T,
        stopped=info["stopped"],
        thinking_tokens=info["thinking_tokens"],
        live=info["live"],
        checks=info.get("live_matches_sim", {}),
        pols=pols,
        per=per,
        sweep=sweep,
        bin_edges=bin_edges,
        bin_phase="".join(bin_phase),
        tl_step=w,
        phases_tl="".join(phases[i] for i in range(0, T, w)),
        experts=experts,
        usage=usage.tolist(),
        thinking=info.get("thinking_text", "")[:20000],
        answer=info.get("answer_text", "")[:12000],
    )


def main(d):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    tags = sorted(
        {t for t in meta.get("items", [])}
        | {
            f[:-5]
            for f in os.listdir(d)
            if f.startswith("item_") and f.endswith(".json") and not f.endswith(".grade.json")
        }
    )
    items = []
    for t in tags:
        print("[report]", t)
        items.append(item_payload(d, t, meta))
    data = dict(meta={k: v for k, v in meta.items() if k != "items"}, items=items)
    tpl = open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_template.html"), encoding="utf-8"
    ).read()
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    open(os.path.join(d, "report_body.html"), "w", encoding="utf-8").write(html)  # for publishing
    out = os.path.join(d, "report.html")  # standalone, open locally
    open(out, "w", encoding="utf-8").write(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
        "<style>body{margin:0}[hidden]{display:none!important}</style></head><body>" + html + "</body></html>"
    )
    print("[report] ->", out)
    return out


if __name__ == "__main__":
    main(sys.argv[1])