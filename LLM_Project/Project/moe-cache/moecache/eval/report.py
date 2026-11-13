"""Final evaluation report: metrics table, confidence intervals, figures and report.html.

    python -m moecache.eval.report <out_dir> [--baseline original] [--ours name ...]

<out_dir> has one directory per configuration (generate.py output plus .grade.json files) and a problems.json
that maps problem ids to difficulty.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import dataclass

import numpy as np

from ..common import K_SLOTS, N_LAYERS, read_json, write_json
from ..sim.cache import simulate
from .stats import equivalent, paired_bootstrap_diff, paired_bootstrap_ratio


def load_config(cdir, difficulty):
    """Load one configuration as {(problem, sample): sample dict}, with verdicts from the .grade.json files."""
    out = {}
    for f in glob.glob(os.path.join(cdir, "*.json")):
        if f.endswith(".grade.json"):
            continue
        r = read_json(f)
        gr = f[:-5] + ".grade.json"
        r["verdict"] = read_json(gr)["verdict"] if os.path.exists(gr) else ""
        z = np.load(f[:-5] + ".npz")
        r["misses_m"], r["routes"], r["prefill_m"] = z["misses"], z["routes"], z["prefill"]
        r["difficulty"] = difficulty.get(r["problem_id"], "?")
        out[(r["problem_id"], r["sample"])] = r
    return out


def transfers_under(routes, policy="belady", capacity=K_SLOTS):
    return simulate(routes, policy, capacity=capacity).demand


def per_sample_metrics(rs):
    """Per-sample metrics. Prefill misses are left out of every number, as in the original report."""
    out = {}
    for key, r in rs.items():
        T = r["misses_m"].shape[0]
        L = r["misses_m"].shape[1] if T else N_LAYERS
        out[key] = dict(
            problem=r["problem_id"],
            sample=r["sample"],
            difficulty=r["difficulty"],
            ac=r["verdict"] == "AC",
            tokens=T,
            transfers=int(r["misses_m"].sum()),
            think_len=r["think_len"],
            answer_len=r["answer_len"],
            budget=r["budget_hit"],
            truncated=(r["verdict"] == "no code"),
            per_layer=r["misses_m"].sum(0) if T else np.zeros(L),
        )
    return out


def by_problem(ms, keys, field):
    """Average of `field` over the samples of each problem, aligned by problem."""
    per = {}
    for k in keys:
        per.setdefault(k[0], []).append(float(ms[k][field]))
    probs = sorted(per)
    return probs, np.array([np.mean(per[p]) for p in probs], np.float64)


@dataclass
class Row:
    name: str
    pass1: float
    ci: dict
    transfers: float
    transfers_solved: float
    miss_rate: float
    think: float
    truncation: float
    equivalent_to_base: object
    ratio_vs_belady: dict


def summarise(name, ms, base, belady_key_ms, margin=0.03):
    keys = sorted(set(ms) & set(base))
    arr = [ms[k] for k in keys]
    _, a = by_problem(ms, keys, "ac")
    _, b = by_problem(base, keys, "ac")
    ci = paired_bootstrap_diff(a, b)
    T = sum(x["tokens"] for x in arr)
    solved = [x["transfers"] for x in arr if x["ac"]]
    _, trans_a = by_problem(ms, keys, "transfers")
    _, trans_b = by_problem(belady_key_ms, keys, "belady") if belady_key_ms else (None, None)
    return Row(
        name,
        float(np.mean([x["ac"] for x in arr])),
        ci,
        float(np.mean([x["transfers"] for x in arr])),
        float(np.mean(solved)) if solved else float("nan"),
        sum(x["transfers"] for x in arr) / max(T * N_LAYERS * 8, 1),
        float(np.mean([x["think_len"] for x in arr])),
        float(np.mean([x["truncated"] for x in arr])),
        equivalent(ci, margin),
        paired_bootstrap_ratio(trans_a, trans_b) if trans_b is not None else {},
    )


def fig_png(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt

    plt.close(fig)


INK, MUTED, GRID, ACCENT, NEUTRAL = "#1f2733", "#6b7380", "#e6e8ec", "#2a78d6", "#b6bcc6"


def base_axes(figsize=(7.2, 3.6)):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def plot_pareto(rows, path, ours):
    fig, ax = base_axes()
    for r in rows:
        hl = r.name in ours
        ax.scatter(
            r.transfers / 1e3,
            100 * r.pass1,
            s=46 if hl else 34,
            color=ACCENT if hl else NEUTRAL,
            edgecolor="white",
            lw=1.2,
            zorder=3,
        )
        ax.annotate(
            r.name,
            (r.transfers / 1e3, 100 * r.pass1),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
            color=INK if hl else MUTED,
        )
    ax.set_xlabel("expert transfers per problem (thousands)", color=INK, fontsize=9)
    ax.set_ylabel("pass@1 (%)", color=INK, fontsize=9)
    fig_png(fig, path)


def plot_layers(series, path):
    """series: list of (name, misses per token per layer). At most 3 lines, labelled at their right end."""
    fig, ax = base_axes((7.2, 3.2))
    cols = [ACCENT, "#eb6834", "#1baf7a"]  # categorical slots 1-3, fixed order
    for (name, v), c in zip(series[:3], cols):
        ax.plot(range(len(v)), v, color=c, lw=2, label=name)
        ax.annotate(
            name, (len(v) - 1, v[-1]), textcoords="offset points", xytext=(6, 0), va="center", fontsize=8, color=INK
        )
    ax.set_xlabel("layer", color=INK, fontsize=9)
    ax.set_ylabel("misses per token (of 8)", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3, labelcolor=INK)
    fig_png(fig, path)


def plot_decomposition(rows, path):
    """Stacked bars: Belady misses (inherent to the routing) plus the gap of the online policy."""
    fig, ax = base_axes()
    names = [r["name"] for r in rows]
    bel = [r["belady"] / 1e3 for r in rows]
    gap = [r["gap"] / 1e3 for r in rows]
    x = np.arange(len(names))
    ax.bar(x, bel, width=0.58, color=NEUTRAL, label="inherent (Belady)")
    ax.bar(x, gap, width=0.58, bottom=bel, color=ACCENT, label="gap (online - Belady)")
    ax.set_xticks(x, names, rotation=20, ha="right", color=INK, fontsize=8)
    ax.set_ylabel("transfers per problem (thousands)", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    fig_png(fig, path)


def config_names(out_dir):
    """Configurations with at least one finished sample (a session that ran out of time leaves empty dirs)."""
    return sorted(d for d in os.listdir(out_dir) if d != "figures" and glob.glob(os.path.join(out_dir, d, "*.npz")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--baseline", default="original")
    ap.add_argument("--ours", nargs="*", default=[])
    ap.add_argument("--margin", type=float, default=0.03)
    a = ap.parse_args()
    meta = read_json(os.path.join(a.out_dir, "problems.json"))
    names = config_names(a.out_dir)
    configs = {n: per_sample_metrics(load_config(os.path.join(a.out_dir, n), meta)) for n in names}
    base = configs[a.baseline]
    raw = load_config(os.path.join(a.out_dir, a.baseline), meta)
    bel_base = {k: dict(belady=transfers_under(v["routes"])) for k, v in raw.items()}
    rows = [summarise(n, m, base, bel_base, a.margin) for n, m in configs.items()]
    figs = os.path.join(a.out_dir, "figures")
    os.makedirs(figs, exist_ok=True)
    table = []
    for r in rows:
        m = configs[r.name]
        bel_tot, on_tot = 0, 0
        raw_c = load_config(os.path.join(a.out_dir, r.name), meta)
        for k, v in raw_c.items():
            if k in m:
                bel_tot += transfers_under(v["routes"])
                on_tot += m[k]["transfers"]
        n = max(len(raw_c), 1)
        table.append(
            dict(
                name=r.name,
                pass_at_1=r.pass1,
                ci_lo=r.ci["lo"],
                ci_hi=r.ci["hi"],
                equivalent=bool(r.equivalent_to_base),
                transfers_per_problem=r.transfers,
                transfers_per_solved=r.transfers_solved,
                miss_rate=r.miss_rate,
                think_len=r.think,
                truncation=r.truncation,
                belady=bel_tot / n,
                gap=(on_tot - bel_tot) / n,
                vs_belady=r.ratio_vs_belady.get("ratio", float("nan")),
            )
        )
    write_json(os.path.join(a.out_dir, "main_table.json"), table)
    plot_pareto(rows, os.path.join(figs, "pareto.png"), set(a.ours))
    plot_decomposition(table, os.path.join(figs, "decomposition.png"))
    layer_series = []
    for n in names[:3]:
        m = configs[n]
        T = sum(v["tokens"] for v in m.values())
        layer_series.append((n, np.sum([v["per_layer"] for v in m.values()], axis=0) / max(T, 1)))
    plot_layers(layer_series, os.path.join(figs, "per_layer.png"))
    write_html(a.out_dir, table)
    print(json.dumps(table, indent=1, default=str))


def write_html(out_dir, table):
    import base64

    def img(name):
        with open(os.path.join(out_dir, "figures", name), "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()

    rows = "".join(
        f"<tr><td>{r['name']}</td><td>{100 * r['pass_at_1']:.1f}</td>"
        f"<td>[{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]</td>"
        f"<td>{'yes' if r['equivalent'] else 'no'}</td><td>{r['transfers_per_problem']:.0f}</td>"
        f"<td>{r['transfers_per_solved']:.0f}</td><td>{100 * r['miss_rate']:.2f}</td><td>{r['think_len']:.0f}</td>"
        f"<td>{100 * r['truncation']:.1f}</td><td>{r['belady']:.0f}</td><td>{r['gap']:.0f}</td></tr>"
        for r in table
    )
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>MoE Cache Evaluation</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
body{{font:14px/1.5 system-ui,sans-serif;color:#1f2733;max-width:980px;margin:32px auto;padding:0 16px;background:#fff}}
h1{{font-size:22px;margin:0 0 6px}}
p{{color:#6b7380}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0 28px}}
th,td{{border-bottom:1px solid #e6e8ec;padding:6px 8px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
th{{color:#6b7380;font-weight:600}}
img{{max-width:100%;display:block;margin:6px 0 22px}}h2{{font-size:15px;margin:18px 0 2px}}
</style></head><body><h1>Cache-aware routing: final evaluation</h1>
<p>Pass@1 differences are paired-bootstrap 95% CIs against the original model on the same engine.
Transfers are decode-phase demand misses plus any prefetches.</p>
<table><tr><th>method</th><th>pass@1 %</th><th>&Delta;pass@1 CI (pp)</th><th>equivalent</th>
<th>transfers / problem</th><th>/ solved</th><th>miss %</th><th>think len</th><th>truncation %</th>
<th>Belady</th><th>gap</th></tr>{rows}</table>
<h2>Transfers vs pass@1</h2>
<img src="{img("pareto.png")}" alt="Pareto chart of transfers per problem against pass@1 for each method">
<h2>Misses per layer</h2>
<img src="{img("per_layer.png")}" alt="Line chart of misses per token by layer">
<h2>Inherent misses and policy gap</h2>
<img src="{img("decomposition.png")}" alt="Stacked bars of Belady misses plus the online policy gap per method">
</body></html>"""
    with open(os.path.join(out_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    main()
