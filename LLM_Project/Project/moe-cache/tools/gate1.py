"""Gate 1: the eviction table.

    python tools/gate1.py --report ../moe_offload/kaggle/lcb_results          # original 150 traces (cross-fit)
    python tools/gate1.py --traces data/traces/eval --fit-on data/traces/dev  # our own traces (fitted on dev)

Per-layer slot allocations are fitted on --fit-on (dev). With --report there are no dev traces, so the 150 traces
are split into two folds and each fold is evaluated with the allocation fitted on the other one.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moecache.common import TOTAL_SLOTS, make_run, write_json
from moecache.sim.allocate import allocate, interpolate_curves, layer_miss_curves, phase_rule
from moecache.sim.cache import prefill_steps, simulate
from moecache.sim.traces import load_index, report_traces

ROWS = [
    ("FIFO", "fifo", {}),
    ("LRU", "lru", {}),
    ("LFU", "lfu", {}),
    ("LFRU", "lfru", {}),
    ("MRS", "mrs", {}),
    ("Belady-la-4", "belady_la", dict(h=4)),
    ("Belady-la-16", "belady_la", dict(h=16)),
    ("Belady", "belady", {}),
]


def row_of(tr, policy, kw, mode, capacity, demote=None, preload_phase=False):
    routes = tr.routes
    pre = prefill_steps(tr.prompt_routes)
    kw = dict(kw)
    if policy == "mrs":
        kw["mrs_scores"] = tr.mrs_scores()
    if demote is not None:
        kw.update(demote=demote, switch_t=tr.think_len if tr.think_len < tr.T else -1)
    r = simulate(routes, policy, capacity=capacity, mode=mode, prefill=pre, **kw)
    T, _ = r.misses.shape
    th = tr.z["phases"] == ord("T")
    return dict(
        problem=tr.problem_id,
        sample=tr.sample,
        difficulty=tr.difficulty,
        solved=tr.solved,
        tokens=T,
        misses=r.demand,
        transfers=r.transfers,
        per_layer=r.misses.sum(0),
        think_tokens=int(th.sum()),
        think_misses=int(r.misses[th].sum()),
        answer_misses=int(r.misses[~th].sum()),
    )


def work(job):
    tr, row, policy, kw, mode, cap, demote = job
    out = row_of(tr, policy, kw, mode, cap, demote)
    tr.release()
    out["row"], out["mode"] = row, mode
    return out


def curve_job(args):
    traces, policy, kw = args
    ks, c = layer_miss_curves(traces, policy, **kw)
    for t in traces:
        t.release()
    return policy, ks, c


def fit_alloc(fit_traces, pool):
    """Fit per-layer capacities for every policy on fit_traces: {policy: capacities}."""
    pols = [(p, k) for _, p, k in ROWS]
    chunks = [(fit_traces[i::8], p, k) for p, k in pols for i in range(8)]
    agg = {}
    for p, ks, c in pool.map(curve_job, chunks):
        agg[p] = agg.get(p, 0) + c
    alloc = {}
    for p, c in agg.items():
        grid, curves = interpolate_curves(ks, c)
        alloc[p] = allocate(grid, curves, TOTAL_SLOTS)
    return alloc


def summarize(rows, base_key):
    T = sum(r["tokens"] for r in rows)
    L = len(rows[0]["per_layer"])
    tot = sum(r["misses"] for r in rows)
    trans = sum(r["transfers"] for r in rows)
    solved = [r for r in rows if r["solved"]]
    per_layer = np.sum([r["per_layer"] for r in rows], axis=0) / max(T, 1) / 8
    return dict(
        row=base_key[0],
        mode=base_key[1],
        n=len(rows),
        miss_rate=tot / (T * L * 8),
        transfers_per_problem=trans / len(rows),
        transfers_per_solved=sum(r["transfers"] for r in solved) / max(len(solved), 1),
        think_miss_rate=sum(r["think_misses"] for r in rows) / (sum(r["think_tokens"] for r in rows) * L * 8),
        answer_miss_rate=sum(r["answer_misses"] for r in rows)
        / max((T - sum(r["think_tokens"] for r in rows)) * L * 8, 1),
        per_layer_miss_rate=np.round(per_layer, 4).tolist(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", help="lcb_results directory of the original pipeline")
    ap.add_argument("--traces", help="our trace directory (eval)")
    ap.add_argument("--fit-on", help="our trace directory (dev) for slot allocation")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    traces = report_traces(a.report) if a.report else load_index(a.traces)
    if a.limit:
        traces = traces[: a.limit]
    assert traces, "no traces found"
    run = make_run("gate1", vars(a))

    jobs = []
    with ProcessPoolExecutor(a.workers) as pool:
        if a.fit_on:
            folds = [(traces, load_index(a.fit_on))]
        else:  # no dev traces: cross-fit on the two halves
            folds = [(traces[0::2], traces[1::2]), (traces[1::2], traces[0::2])]
        for test, fit in folds:
            alloc = fit_alloc(fit, pool)
            demote = phase_rule(fit)
            for tr in test:
                for name, policy, kw in ROWS:
                    jobs.append((tr, name, policy, kw, "per_layer", 29, None))
                    jobs.append((tr, name, policy, kw, "shared", TOTAL_SLOTS, None))
                    jobs.append((tr, name, policy, kw, "allocated", alloc[policy], None))
                jobs.append((tr, "FIFO+phase", "fifo", {}, "per_layer", 29, demote))
                jobs.append((tr, "LRU+phase", "lru", {}, "per_layer", 29, demote))
            write_json(os.path.join(run, f"alloc_{len(jobs)}.json"), {k: v.tolist() for k, v in alloc.items()})
        jobs = [
            (t, n, p, k, ("per_layer" if m == "allocated" else m), c, d)
            if m != "allocated"
            else (t, n + "|alloc", p, k, "per_layer", c, d)
            for t, n, p, k, m, c, d in jobs
        ]
        results = list(pool.map(work, jobs, chunksize=8))

    groups = {}
    for r in results:
        n = r["row"]
        key = (n.split("|")[0], "allocated" if n.endswith("|alloc") else r["mode"])
        groups.setdefault(key, []).append(r)
    table = [summarize(v, k) for k, v in groups.items()]
    order = {n: i for i, n in enumerate([x[0] for x in ROWS] + ["FIFO+phase", "LRU+phase"])}
    table.sort(key=lambda r: (order[r["row"]], r["mode"]))
    with open(os.path.join(run, "gate1.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in table[0] if k != "per_layer_miss_rate"] + ["per_layer_miss_rate"])
        w.writeheader()
        for r in table:
            w.writerow(r)
    write_json(os.path.join(run, "gate1.json"), table)

    fifo = next(r for r in table if r["row"] == "FIFO" and r["mode"] == "per_layer")
    bel = next(r for r in table if r["row"] == "Belady" and r["mode"] == "per_layer")
    print(
        f"{'policy':14s} {'mode':10s} {'miss%':>7s} {'think%':>7s} {'ans%':>7s} {'xfer/prob':>10s} "
        f"{'xfer/solved':>11s} {'/FIFO':>6s}"
    )
    for r in table:
        print(
            f"{r['row']:14s} {r['mode']:10s} {100 * r['miss_rate']:7.2f} {100 * r['think_miss_rate']:7.2f} "
            f"{100 * r['answer_miss_rate']:7.2f} {r['transfers_per_problem']:10.0f} {r['transfers_per_solved']:11.0f} "
            f"{r['transfers_per_problem'] / fifo['transfers_per_problem']:6.3f}"
        )
    ratio = fifo["transfers_per_problem"] / bel["transfers_per_problem"]
    print(f"\nFIFO -> Belady improvement: {ratio:.3f}x  (per-layer slots)")
    print(
        "Gate decision:",
        "eviction headroom is small: routing is the main story"
        if ratio < 1.3
        else "two-part paper: eviction ceiling, then routing beyond it",
    )
    print("Written to", run)


if __name__ == "__main__":
    main()
