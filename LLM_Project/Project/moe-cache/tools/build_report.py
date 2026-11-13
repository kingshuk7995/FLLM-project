"""Build report.html: every phase, from trace collection to the local Ollama evaluation, in one self-contained page.

python tools/report_data.py          # heatmap data from the traces (GPU, about 10 min)
python tools/build_report.py         # -> report.html
"""

import collections
import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAGGLE = os.path.join(ROOT, "kaggle", "data")
RUNS = os.path.join(ROOT, "runs")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def latest(pattern):
    hits = sorted(glob.glob(os.path.join(RUNS, pattern)))
    if not hits:
        raise SystemExit(f"missing {pattern} under {RUNS}")
    return hits[-1]


def split_stats(split):
    gens = glob.glob(os.path.join(KAGGLE, "gen", split, "*.json"))
    verdicts = collections.Counter(jl(f)["verdict"] for f in glob.glob(os.path.join(KAGGLE, "grade", split, "*.json")))
    idx = os.path.join(KAGGLE, "traces", split, "index.jsonl")
    traces = sum(1 for _ in open(idx, encoding="utf-8")) if os.path.exists(idx) else 0
    size = sum(
        os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.join(KAGGLE, "traces", split)) for f in fs
    )
    problems = {os.path.basename(f).rsplit("__s", 1)[0] for f in gens}
    return dict(
        samples=len(gens), problems=len(problems), traces=traces, gb=round(size / 1e9, 2), verdicts=dict(verdicts)
    )


def gate1():
    rows = []
    with open(os.path.join(latest("*-gate1"), "gate1.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                dict(
                    row=r["row"],
                    mode=r["mode"],
                    miss=float(r["miss_rate"]),
                    tpp=float(r["transfers_per_problem"]),
                    think=float(r["think_miss_rate"]),
                    ans=float(r["answer_miss_rate"]),
                    layers=json.loads(r["per_layer_miss_rate"]),
                )
            )
    return rows


def main():
    final_dir = latest("*-ours-ollama")
    cal = jl(os.path.join(KAGGLE, "calibrated_smoe.json"))
    D = dict(
        splits={s: split_stats(s) for s in ("train", "dev", "eval")},
        gate1=gate1(),
        gate2=jl(glob.glob(os.path.join(KAGGLE, "runs", "*-gate2", "gate2.json"))[-1]),
        phase3=dict(
            thetas=cal["thetas"],
            choice=cal["choice"],
            dmiss=cal["dmiss"],
            kl=cal["kl"],
            eps=cal["eps"],
            total_kl=cal["total_kl"],
            price=cal["price"],
            saved=cal["saved_per_token"],
        ),
        layer_weights=jl(os.path.join(KAGGLE, "layer_weights.json")),
        phase4=jl(os.path.join(KAGGLE, "router", "ours", "metrics.json")),
        phase5=jl(os.path.join(KAGGLE, "eval", "main_table.json")),
        final=jl(os.path.join(final_dir, "results.json")),
        final_dir=os.path.relpath(final_dir, ROOT).replace("\\", "/"),
        heat=jl(os.path.join(RUNS, "report_data.json")),
    )
    tpl = open(os.path.join(ROOT, "tools", "report_template.html"), encoding="utf-8").read()
    out = os.path.join(ROOT, "report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(tpl.replace("__DATA__", json.dumps(D, separators=(",", ":"))))
    print(f"written {out} ({os.path.getsize(out) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
