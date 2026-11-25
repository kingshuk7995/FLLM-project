"""Real example values for predictor_cache.tex: predictor scores and ProbBelady resident sets on one recorded trace.

Writes presentation/predictor_cache_data.tex (macros and table rows), which predictor_cache.tex \\input-s.

    D:/envs/pytorch-env/python.exe presentation/predictor_cache_examples.py

Inputs (defaults are the local work folder next to Project/):
  --trace   a Phase 1 eval trace (.npz): the ORIGINAL routers' routes, i.e. the situation at step 0 of router training
  --zip     moecache_dev_eval.zip, which holds the Phase 2 predictor.pt and the main run's final predictor_round.pt
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, "moe-cache"))
from moecache.predict.dataset import future_target, usage_matrix  # noqa: E402
from moecache.predict.predictor import Predictor  # noqa: E402
from moecache.predict.train_predictor import predict_trace  # noqa: E402
from moecache.sim.cache import prefill_steps, simulate  # noqa: E402
from moecache.sim.traces import Trace  # noqa: E402

LOCAL = os.path.normpath(os.path.join(PROJECT, "..", "moecache-local"))


def load_from_zip(zf, name):
    ck = torch.load(io.BytesIO(zf.read(name)), map_location="cpu", weights_only=False)
    net = Predictor(**ck["cfg"])
    net.load_state_dict(ck["state"])
    return net.eval()


def fmt_list(xs, bold=()):
    return ", ".join(rf"\textbf{{{x}}}" if x in bold else str(x) for x in xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=os.path.join(LOCAL, "traces", "eval", "1873_D__s0.npz"))
    ap.add_argument("--zip", default=os.path.join(LOCAL, "moecache_dev_eval", "moecache_dev_eval.zip"))
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--t0", type=int, default=1000, help="first token of the event table")
    ap.add_argument("--tscore", type=int, default=1003, help="token of the score table")
    ap.add_argument("--out", default=os.path.join(HERE, "predictor_cache_data.tex"))
    a = ap.parse_args()

    with zipfile.ZipFile(a.zip) as zf:
        p2 = load_from_zip(zf, "moecache_eval/predictor.pt")
        po = load_from_zip(zf, "moecache_eval/routers/ours_400/predictor_round.pt")
    name = os.path.basename(a.trace)[: -len(".npz")]
    tr = Trace(name, 0, "", "", a.trace)
    l, T, P = a.layer, tr.T, tr.P
    routes = tr.routes.astype(np.int64)

    with torch.inference_mode():
        sc = predict_trace(p2, tr)  # [T, L, E]
        so = predict_trace(po, tr)
    pre = prefill_steps(tr.prompt_routes)
    res = simulate(tr.routes, "prob_belady", capacity=29, prefill=pre, scores=sc, record_resident=True)
    lru = simulate(tr.routes, "lru", capacity=29, prefill=pre)
    bel = simulate(tr.routes, "belady", capacity=29, prefill=pre)
    R = res.resident[l].astype(bool)  # [T, E]: C_{t,l} for this layer
    y = future_target(usage_matrix(routes[:, l]))  # realised discounted use over t+1..t+8

    m = []
    put = lambda k, v: m.append(rf"\newcommand{{\{k}}}{{{v}}}")  # noqa: E731
    put("TrName", name.replace("_", r"\_"))
    put("TrT", f"{T:,}")
    put("TrP", f"{P:,}")
    put("ExLayer", l)
    put("ScMean", f"{sc.mean():.3f}")
    put("ScRowSum", f"{sc.sum(-1).mean():.2f}")
    put("ScMax", f"{sc.max():.3f}")
    put("ScHalf", f"{(sc > 0.5).sum(-1).mean():.2f}")
    put("ScMedian", f"{np.median(sc):.4f}")
    for k, r in (("Lru", lru), ("Prob", res), ("Bel", bel)):
        put(f"Miss{k}", f"{r.demand:,}")
        put(f"Rate{k}", f"{100 * r.miss_rate():.2f}")
    put("PreDistinct", len(pre[l]))
    put("PreResident", fmt_list(np.flatnonzero(R[0]).tolist()))
    put("PreMissesLayer", int(res.prefill_misses[l]))

    # score table at one token
    t = a.tscore
    top = np.argsort(-sc[t, l])[:12]
    rows = []
    for e in top:
        mark = "yes" if R[t, e] else r"\textcolor{grad}{no}"
        used = r"$\bullet$" if e in routes[t, l] else ""
        rows.append(rf"{e} & {used} & {sc[t, l, e]:.3f} & {so[t, l, e]:.3f} & {y[t, e]:.3f} & {mark} \\")
    put("ScT", t)
    put("ScRoutes", fmt_list(sorted(routes[t, l].tolist())))
    low = sorted((float(sc[t, l, e]), int(e)) for e in np.flatnonzero(R[t]) if e not in routes[t, l])[:5]
    put("ScLowRes", ", ".join(f"{e} ({s:.3f})" for s, e in low))
    nxt = [" ".join(map(str, sorted(routes[t + j, l].tolist()))) for j in range(1, 9)]
    put("ScNext", r" \\ ".join(rf"$t{{+}}{j}$: {s}" for j, s in enumerate(nxt, 1)))
    m.append(r"\newcommand{\ScoreRows}{" + "\n".join(rows) + "}")

    # event table
    rows = []
    for t in range(a.t0, a.t0 + 12):
        rt = sorted(routes[t, l].tolist())
        miss = [e for e in rt if not R[t, e]]
        evicted = sorted(set(np.flatnonzero(R[t])) - set(np.flatnonzero(R[t + 1])))
        cand = [e for e in np.flatnonzero(R[t]) if e not in rt]
        lo = min(float(sc[t, l, e]) for e in cand)
        ev = ", ".join(f"{e} ({sc[t, l, e]:.3f})" for e in evicted) if evicted else "--"
        rows.append(rf"{t} & {fmt_list(rt, bold=miss)} & {len(miss)} & {ev} & {lo:.3f} & {int(R[t].sum())} \\")
    m.append(r"\newcommand{\EventRows}{" + "\n".join(rows) + "}")

    # heatmap: tokens t0-4 .. t0+11, the experts most used in that span plus every evicted one
    ts = list(range(a.t0 - 4, a.t0 + 12))
    used = np.bincount(routes[ts, l].ravel(), minlength=128)
    ev_all = set()
    for t in ts:
        ev_all |= set(np.flatnonzero(R[t])) - set(np.flatnonzero(R[t + 1]))
    keep = [int(e) for e in np.argsort(-used, kind="stable")[:12]]
    keep += [int(e) for e in sorted(ev_all, key=lambda e: -used[e]) if int(e) not in keep]
    experts = sorted(keep[:20])
    print(f"heatmap: {len(experts)} experts x {len(ts)} tokens ({len(ev_all)} evicted in span)")
    vmax = 0.4
    cells = []
    for i, e in enumerate(experts):
        yy = -i * 0.42
        cells.append(rf"\node[anchor=east,font=\scriptsize] at (-0.1,{yy:.2f}) {{{e}}};")
        for j, t in enumerate(ts):
            pct = int(round(100 * min(sc[t, l, e] / vmax, 1.0)))
            x = j * 0.62
            cells.append(rf"\fill[ours!{pct}!white] ({x:.2f},{yy - 0.2:.2f}) rectangle ++(0.6,0.4);")
            if R[t, e]:
                cells.append(rf"\draw[navy,line width=0.5pt] ({x + 0.02:.2f},{yy - 0.18:.2f}) rectangle ++(0.56,0.36);")
            if e in routes[t, l]:
                c = "grad" if not R[t, e] else "black"
                cells.append(rf"\fill[{c}] ({x + 0.3:.2f},{yy:.2f}) circle (0.075);")
    for j, t in enumerate(ts):
        cells.append(rf"\node[font=\scriptsize,rotate=90,anchor=west] at ({j * 0.62 + 0.3:.2f},0.3) {{{t}}};")
    put("HeatVmax", vmax)
    m.append(r"\newcommand{\ScoreHeatmap}{" + "\n".join(cells) + "}")

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("% generated by predictor_cache_examples.py; do not edit\n" + "\n".join(m) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
