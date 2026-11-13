"""Pack the input of the dev evaluation (kaggle/dev_eval.ipynb) into one zip, to upload as a Kaggle Dataset.

    python tools/pack_dev_eval_dataset.py [--outputs ../../moecache-local/kaggle_outputs] [--out ...zip]

Contents, under a top folder `moecache_eval/`:
  traces/dev/            all dev traces (130: 65 problems x 2 samples)
  predictor.pt           the Phase 2 predictor, used with the original routers
  routers/<run>/         router.pt, predictor_round.pt and metrics.json of each run in RUNS

The routers come from the Kaggle outputs downloaded with tools/fetch_kaggle_outputs.py (any account, any version):
the folder data/router/<name>/ whose metrics.json ends at the wanted step. The main run (ours) comes from kaggle/data.
Standard library only.
"""

import argparse
import glob
import json
import os
import zipfile

from pack_mu0_dataset import DATA, ROOT, index_rows

WORK = os.environ.get("MOECACHE_WORK", os.path.normpath(os.path.join(ROOT, "..", "..", "moecache-local")))
# dataset folder name -> (training run name, step of its checkpoint)
RUNS = {
    "mu01_s1_133": ("mu01_s1", 133),
    "mu0_lam03_s1_133": ("mu0_lam03_s1", 133),
    "mu0_lam03_133": ("mu0_lam03", 133),
    "mu0_133": ("mu0", 133),
    "mu03_133": ("mu03", 133),
    "mu0_266": ("mu0", 266),
    "ours_400": ("ours", 400),
}
RUN_FILES = ("router.pt", "predictor_round.pt", "metrics.json")


def last_step(metrics_path):
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)[-1]["step"]


def find_run(name, step, outputs):
    candidates = [os.path.join(DATA, "router", name)]
    candidates += sorted(glob.glob(os.path.join(outputs, "*", "*", "v*", "data", "router", name)))
    for d in candidates:
        if (
            all(os.path.exists(os.path.join(d, f)) for f in RUN_FILES)
            and last_step(os.path.join(d, "metrics.json")) == step
        ):
            return d
    raise SystemExit(
        f"no checkpoint of {name} at step {step} in {DATA} or {outputs}: run tools/fetch_kaggle_outputs.py"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=os.path.join(WORK, "kaggle_outputs"))
    ap.add_argument("--out", default=os.path.join(WORK, "moecache_dev_eval", "moecache_dev_eval.zip"))
    a = ap.parse_args()

    plan = []  # (source path or generated text, path inside the zip)
    src = os.path.join(DATA, "traces", "dev")
    rows = index_rows(src)
    plan += [(os.path.join(src, r["file"]), f"traces/dev/{r['file']}") for r in rows]
    plan.append(("\n".join(json.dumps(r) for r in rows) + "\n", "traces/dev/index.jsonl"))
    print(f"dev: {len(rows)} traces, {len({r['problem_id'] for r in rows})} problems")
    plan.append((os.path.join(DATA, "predictor.pt"), "predictor.pt"))
    for run, (name, step) in RUNS.items():
        d = find_run(name, step, a.outputs)
        print(f"{run}: {os.path.relpath(d, os.path.dirname(a.outputs))}")
        plan += [(os.path.join(d, f), f"routers/{run}/{f}") for f in RUN_FILES]

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with zipfile.ZipFile(a.out + ".tmp", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for source, rel in plan:
            name = "moecache_eval/" + rel
            if source.endswith("\n"):  # generated index.jsonl
                z.writestr(name, source)
            else:
                z.write(source, name)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 2**30:.2f} GB, {len(plan)} files)")


if __name__ == "__main__":
    main()
