"""Build results/<run>/report.html for an lcb_suite.py run (all questions, FIFO)."""

import base64
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BINS = 160
REL_BINS = 50


def main(out):
    cfg = json.load(open(os.path.join(out, "suite.json"), encoding="utf-8"))
    items, k = [], None
    rel_sum = None
    rel_cnt = np.zeros(REL_BINS)
    agg = dict(miss=0, tok=0, think_miss=0, think_tok=0, ans_miss=0, ans_tok=0, layer=None)
    for f in sorted(os.listdir(os.path.join(out, "trace"))):
        q = f[:-4]
        gp, gr = os.path.join(out, "gen", q + ".json"), os.path.join(out, "grade", q + ".json")
        if not (os.path.exists(gp) and os.path.exists(gr)):
            continue
        g = json.load(open(gp, encoding="utf-8"))
        r = json.load(open(gr, encoding="utf-8"))
        z = np.load(os.path.join(out, "trace", f))
        m = z["fifo_decode"].astype(np.int32)  # [T, L]
        ph = bytes(z["phases"]).decode()
        k = int(z["k"])
        T, L = m.shape
        if T == 0:
            continue
        nb = min(MAX_BINS, T)
        bins = np.array_split(np.arange(T), nb)
        heat = np.array([[m[b, l].mean() for b in bins] for l in range(L)])  # avg misses/token
        heat_b64 = base64.b64encode(np.clip(np.round(heat * 30), 0, 255).astype(np.uint8).tobytes()).decode()
        bph = "".join("T" if sum(ph[i] == "T" for i in b) * 2 > len(b) else "A" for b in bins)
        tmask = np.array([c == "T" for c in ph])
        # aggregate over relative position
        rb = np.minimum((np.arange(T) * REL_BINS) // T, REL_BINS - 1)
        if rel_sum is None:
            rel_sum = np.zeros((L, REL_BINS))
            agg["layer"] = np.zeros(L)
        for j in range(REL_BINS):
            sel = rb == j
            if sel.any():
                rel_sum[:, j] += m[sel].mean(0)
                rel_cnt[j] += 1
        agg["miss"] += int(m.sum())
        agg["tok"] += T
        agg["think_miss"] += int(m[tmask].sum())
        agg["think_tok"] += int(tmask.sum())
        agg["ans_miss"] += int(m[~tmask].sum())
        agg["ans_tok"] += int((~tmask).sum())
        agg["layer"] += m.sum(0)
        ff = r.get("first_failure") or {}
        items.append(
            dict(
                q=q,
                t=g["title"],
                d=g["difficulty"],
                p=g["platform"],
                v=r["verdict"],
                pp=r["private"]["passed"],
                pt=r["private"]["total"],
                T=T,
                tt=int(tmask.sum()),
                bh=bool(g["budget_hit"]),
                at=bool(g.get("answer_truncated")),
                pl=int(z["prompt_len"]),
                mt=float(m.sum() / T),
                pre=int(z["fifo_prefill"].sum()),
                mT=float(m[tmask].sum() / tmask.sum()) if tmask.any() else None,
                mA=float(m[~tmask].sum() / (~tmask).sum()) if (~tmask).any() else None,
                lr=[round(float(x), 3) for x in m.sum(0) / T],
                nb=nb,
                h=heat_b64,
                bp=bph,
                ff=(
                    f"{ff.get('verdict', '')}: {str(ff.get('detail', ''))[:200]}"
                    if ff and r["verdict"] not in ("AC", "no code")
                    else ""
                ),
                code=(r.get("code") or "")[:5000],
                tps=round(g["eval_tokens"] / max(g["eval_seconds"], 1e-9), 1),
            )
        )
    if not items:
        print("[report] nothing to report yet")
        return
    L = len(items[0]["lr"])
    data = dict(
        cfg=cfg,
        k=k,
        L=L,
        n_total=cfg["n_questions"],
        items=items,
        rel=[[round(float(x), 3) for x in row] for row in (rel_sum / np.maximum(rel_cnt, 1))],
        agg=dict(
            rate=agg["miss"] / (agg["tok"] * L * 8),
            think=agg["think_miss"] / max(agg["think_tok"] * L * 8, 1),
            ans=agg["ans_miss"] / max(agg["ans_tok"] * L * 8, 1),
            tokens=agg["tok"],
            layer=[round(float(x), 3) for x in agg["layer"] / agg["tok"]],
        ),
    )
    tpl = open(os.path.join(HERE, "suite_template.html"), encoding="utf-8").read()
    html = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    open(os.path.join(out, "report_body.html"), "w", encoding="utf-8").write(html)
    open(os.path.join(out, "report.html"), "w", encoding="utf-8").write(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
        "<style>body{margin:0}[hidden]{display:none!important}</style></head><body>" + html + "</body></html>"
    )
    print(f"[report] {len(items)} questions -> {os.path.join(out, 'report.html')}")


if __name__ == "__main__":
    main(sys.argv[1])