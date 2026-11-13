"""Heatmap data for report.html. For each side (original / ours) and eviction policy: mean demand misses per token
by layer and relative output position (50 bins), per-layer miss rate, and expert usage per layer.

    python tools/report_data.py --out runs/report_data.json

The `ours` traces and grades come from tools/eval_ours_ollama.py's work dir ($MOECACHE_WORK, default
../../moecache-local next to the Project folder).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
KAGGLE = os.path.join(ROOT, "kaggle", "data")
LOCAL_WORK = os.environ.get("MOECACHE_WORK", os.path.normpath(os.path.join(ROOT, "..", "..", "moecache-local")))
SIDES = {
    "original": dict(
        traces=os.path.join(KAGGLE, "traces", "eval"),
        grade=os.path.join(KAGGLE, "grade", "eval"),
        predictor=os.path.join(KAGGLE, "predictor.pt"),
    ),
    "ours": dict(
        traces=os.path.join(LOCAL_WORK, "traces", "eval"),
        grade=os.path.join(LOCAL_WORK, "grade", "eval"),
        predictor=os.path.join(KAGGLE, "router", "ours", "predictor_round.pt"),
    ),
}
POLICIES = ["fifo", "lru", "lfru", "prob_belady", "belady"]
BINS, L, E = 50, 30, 128


def binned(m, bins=BINS):
    """Average m [T, L] over `bins` equal slices of the sequence -> [L, bins]."""
    T = m.shape[0]
    edges = np.linspace(0, T, bins + 1).round().astype(int)
    out = np.zeros((m.shape[1], bins))
    for b in range(bins):
        lo, hi = edges[b], max(edges[b + 1], edges[b] + 1)
        out[:, b] = m[lo : min(hi, T)].mean(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "report_data.json"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from moecache.predict.train_predictor import load_predictor, predict_trace
    from moecache.sim.cache import prefill_steps, simulate
    from moecache.sim.traces import load_index

    res = {}
    for side, cfg in SIDES.items():
        net, _ = load_predictor(cfg["predictor"], a.device)
        rel = {p: np.zeros((L, BINS)) for p in POLICIES}
        tok_miss = {p: 0 for p in POLICIES}
        layer_miss = {p: np.zeros(L) for p in POLICIES}
        usage = np.zeros((L, E))
        n, tokens, t0 = 0, 0, time.time()
        samples = []
        for tr in load_index(cfg["traces"]):
            routes, pre = tr.routes, prefill_steps(tr.prompt_routes)
            gp = os.path.join(cfg["grade"], f"{tr.problem_id}__s{tr.sample}.json")
            verdict = json.load(open(gp, encoding="utf-8"))["verdict"] if os.path.exists(gp) else ""
            row = dict(p=tr.problem_id, s=int(tr.sample), d=tr.difficulty, v=verdict, T=int(tr.T), tt=int(tr.think_len))
            for pol in POLICIES:
                kw = dict(scores=predict_trace(net, tr, device=a.device)) if pol == "prob_belady" else {}
                r = simulate(routes, pol, capacity=29, prefill=pre, **kw)
                m = r.misses.astype(np.float64)
                rel[pol] += binned(m)
                layer_miss[pol] += m.sum(0)
                tok_miss[pol] += float(m.sum())
                row[pol] = int(m.sum())
            for l in range(L):
                usage[l] += np.bincount(routes[:, l].reshape(-1).astype(np.int64), minlength=E)[:E]
            samples.append(row)
            n += 1
            tokens += tr.T
            tr.release()
            if n % 20 == 0:
                print(f"{side}: {n} samples, {time.time() - t0:.0f}s", flush=True)
        res[side] = dict(
            n=n,
            tokens=tokens,
            rel={p: (rel[p] / n).round(4).tolist() for p in POLICIES},
            layer_rate={p: (layer_miss[p] / (tokens * 8)).round(5).tolist() for p in POLICIES},
            rate={p: tok_miss[p] / (tokens * L * 8) for p in POLICIES},
            usage=(usage / usage.sum(1, keepdims=True)).round(6).tolist(),
            samples=samples,
        )
        print(f"{side}: done, {n} samples", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f)
    print("written", a.out)


if __name__ == "__main__":
    main()
