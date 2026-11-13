"""Build the Kaggle notebook that scores the trained routers on all dev traces.
    python build_dev_eval_notebook.py     -> kaggle/dev_eval.ipynb
No training: it loads the router checkpoints saved by the main run and the ablation runs and runs
train_router.dev_metrics on each of the 130 dev traces (65 problems), instead of the first 10 the training runs used.
Its input is the dataset made by tools/pack_dev_eval_dataset.py.
"""
import json
import os

from build_kaggle_notebook import HERE, code, md
from build_mu0_notebook import INSTALL, code_cells

INTRO = r"""
# Dev evaluation of the trained routers on all 130 dev traces

Every router-training run scored itself on only the **first 10 dev traces** (5 problems × 2 samples). The ablation
result, 30% fewer transfers with L_pred at the same output KL, could therefore depend on those 5 problems. This
notebook trains nothing: it loads the saved routers and computes the same dev metrics (output KL, ProbBelady / LRU /
Belady transfers, usage entropy) on **all 130 dev traces, 65 problems**, one trace at a time, so the comparison can be
checked problem by problem.

| Run | Weights | Checkpoint |
|---|---|---|
| `original` | the original routers | – |
| `mu01_s1_133`, `mu0_lam03_s1_133` | the matched-KL pair: μ = 0.1 vs μ = 0, λ = 0.3 (seed 1) | step 133 |
| `mu0_lam03_133` | μ = 0, λ = 0.3 (seed 0) | step 133 |
| `mu0_133`, `mu0_266` | μ = 0, λ = 0.1 | steps 133, 266 |
| `mu03_133` | μ = 0.3 | step 133 |
| `ours_400` | the main run, μ = 0.1 (final routers) | step 400 |

**Setup**: *Add Input →* the `moecache-dev-eval` dataset (`tools/pack_dev_eval_dataset.py`), **GPU T4 x2**, **Internet
on** (the GGUF is downloaded from Hugging Face), *Save & Run All (Commit)*.

**Time**: about 33 s per trace, so ~72 min per router; the two T4s each take one queue of four routers, about 5 h in
all. Each trace's result is written as soon as it is done (`data/eval_dev/<run>.jsonl`); if the session ends early,
attach this notebook's output as well and run again to continue.

**Checks built in**: for each run, the mean over the first 10 traces must reproduce the dev evaluation the training
run printed at that step.
"""

CONFIG = r"""
import time

T0 = time.time()
BUDGET_H = 11.0  # stop starting new traces after this many hours
# one queue per T4: the matched-KL pair first, then the rest
QUEUES = [
    ["mu01_s1_133", "original", "mu0_133", "mu03_133"],
    ["mu0_lam03_s1_133", "mu0_lam03_133", "ours_400", "mu0_266"],
]
"""

FIND_INPUT = r"""
import glob
import os
import shutil
import zipfile


def find_eval_input():
    for d in glob.glob("/kaggle/input/**/moecache_eval", recursive=True):
        if os.path.exists(os.path.join(d, "traces", "dev", "index.jsonl")):
            return d
    zips = glob.glob("/kaggle/input/**/moecache_dev_eval.zip", recursive=True)
    if zips:  # the dataset kept the zip as is: unpack it outside /kaggle/working, so it is not saved as output
        zipfile.ZipFile(zips[0]).extractall("/tmp/eval_input")
        return "/tmp/eval_input/moecache_eval"
    raise FileNotFoundError("attach the moecache-dev-eval dataset (tools/pack_dev_eval_dataset.py)")


EVAL_INPUT = find_eval_input()
OUT = "/kaggle/working/data/eval_dev"
os.makedirs(OUT, exist_ok=True)
for f in glob.glob("/kaggle/input/**/eval_dev/*.jsonl", recursive=True):  # results of an earlier, cut-short version
    dst = os.path.join(OUT, os.path.basename(f))
    if not os.path.exists(dst):
        shutil.copyfile(f, dst)
print("input:", EVAL_INPUT)
print("routers:", sorted(os.listdir(os.path.join(EVAL_INPUT, "routers"))))
print("earlier results:", sorted(os.listdir(OUT)))
"""

RUN = r"""
import subprocess
import sys

code_dir = "/kaggle/working/code"
env = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
# download the GGUF once, before the two processes look for it
subprocess.check_call([sys.executable, "-c", "from moecache.common import find_gguf; print(find_gguf())"],
                      cwd=code_dir, env=env)
deadline = BUDGET_H - (time.time() - T0) / 3600
procs = []
for gpu, runs in enumerate(QUEUES):
    cmd = [sys.executable, "tools/eval_dev_routers.py", "--data", EVAL_INPUT, "--out", OUT, "--runs", *runs,
           "--deadline-h", f"{deadline:.2f}"]
    print(f"GPU {gpu}: {' '.join(runs)}", flush=True)
    procs.append(subprocess.Popen(cmd, cwd=code_dir, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu))))
print("exit codes:", [p.wait() for p in procs])
"""

SUMMARY = r"""
import json

import numpy as np

KEYS = ["output_kl", "transfers_prob", "belady_misses", "lru_misses", "gap", "usage_entropy"]


def load_run(run):
    path = os.path.join(OUT, f"{run}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return sorted(rows, key=lambda r: (r["problem_id"], r["sample"]))


runs = {run: load_run(run) for queue in QUEUES for run in queue}
summary = {}
print(f"{'run':18s}{'traces':>7s}" + "".join(f"{k:>16s}" for k in KEYS) + f"{'gap/belady':>12s}")
for run, rows in runs.items():
    if not rows:
        print(f"{run:18s}      0")
        continue
    m = {k: float(np.mean([r[k] for r in rows])) for k in KEYS}
    m["gap_share"] = m["gap"] / m["belady_misses"]
    m["n_traces"], m["n_problems"] = len(rows), len({r["problem_id"] for r in rows})
    summary[run] = m
    print(f"{run:18s}{len(rows):7d}" + "".join(f"{m[k]:16.5g}" for k in KEYS) + f"{m['gap_share']:12.3f}")

# check: the first 10 traces must reproduce the dev evaluation the training run printed at that step
print("\nfirst 10 traces vs the training run's own dev evaluation (should be ~1.000):")
for run, rows in runs.items():
    if len(rows) < 10:
        continue
    # the original routers are every run's step 0
    name, step = ("mu01_s1_133", 0) if run == "original" else (run, int(run.rsplit("_", 1)[1]))
    with open(os.path.join(EVAL_INPUT, "routers", name, "metrics.json"), encoding="utf-8") as f:
        ref = [m for m in json.load(f) if m["step"] == step][-1]
    first = {k: np.mean([r[k] for r in rows[:10]]) for k in ("output_kl", "transfers_prob")}
    print(f"  {run:18s}" + "  ".join(f"{k} {first[k] / ref[k]:.4f}" for k in first))


def per_problem(rows):
    out = {}
    for r in rows:
        out.setdefault(r["problem_id"], []).append(r)
    return {p: {k: np.mean([r[k] for r in rs]) for k in KEYS + ["tokens"]} | {"difficulty": rs[0]["difficulty"]}
            for p, rs in out.items()}


# the matched-KL pair, compared problem by problem, with a bootstrap over problems
A, B = per_problem(runs["mu01_s1_133"]), per_problem(runs["mu0_lam03_s1_133"])
probs = sorted(A.keys() & B.keys())
if probs:
    rng = np.random.default_rng(0)
    a = {k: np.array([A[p][k] for p in probs]) for k in KEYS}
    b = {k: np.array([B[p][k] for p in probs]) for k in KEYS}

    def ratio(k, idx):
        return a[k][idx].sum() / b[k][idx].sum()

    boot = rng.integers(0, len(probs), size=(10000, len(probs)))
    print(f"\nmatched pair (mu=0.1 / mu=0,lam=0.3, seed 1, step 133) on {len(probs)} problems:")
    pair = {}
    for k in ("output_kl", "transfers_prob", "belady_misses", "gap"):
        full = ratio(k, np.arange(len(probs)))
        lo, hi = np.percentile([ratio(k, i) for i in boot], [2.5, 97.5])
        pair[k] = dict(ratio=float(full), ci95=[float(lo), float(hi)])
        print(f"  {k:15s} {full:.3f}  (95% CI {lo:.3f} to {hi:.3f})")
    wins = int((a["transfers_prob"] < b["transfers_prob"]).sum())
    print(f"  problems with fewer transfers under mu=0.1: {wins} of {len(probs)}")
    for d in ("easy", "medium", "hard"):
        idx = np.array([i for i, p in enumerate(probs) if A[p]["difficulty"] == d])
        if len(idx):
            print(f"  {d:6s} ({len(idx):2d} problems): transfers {ratio('transfers_prob', idx):.3f}  "
                  f"output_kl {ratio('output_kl', idx):.3f}")
    pair["wins"], pair["n_problems"] = wins, len(probs)
    summary["matched_pair"] = pair

with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1)
print("\nwrote", os.path.join(OUT, "summary.json"))
"""


def main():
    cells = [md(INTRO), code(CONFIG), code(INSTALL)] + code_cells()
    cells += [
        md("## Score the routers on all dev traces"),
        code(FIND_INPUT),
        code(RUN),
        md("## Results"),
        code(SUMMARY),
    ]
    nb = dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python"),
            kaggle=dict(accelerator="nvidiaTeslaT4", isInternetEnabled=True, isGpuEnabled=True),
        ),
    )
    dst = os.path.join(HERE, "kaggle", "dev_eval.ipynb")
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1)
    print("wrote", dst, f"({os.path.getsize(dst) / 1024:.0f} KB, {len(cells)} cells)")
    if os.path.getsize(dst) >= 1_000_000:
        raise SystemExit("notebook is over Kaggle's 1 MB source limit")

if __name__ == "__main__":
    main()