"""Pack what the mu = 0 ablation needs into one zip, to upload as a Kaggle Dataset.

    python tools/pack_mu0_dataset.py [--out ../../moecache-local/moecache_mu0_data.zip]

Contents (under a top folder `moecache_data/`, which the pipeline finds among Kaggle inputs):
  traces/train/       all train traces (the routers are trained on these)
  traces/dev/         only the dev traces the trainer evaluates on (Config.dev_traces, the first 10 by id)
  predictor.pt        the Phase 2 predictor both runs start from
  layer_weights.json  the Phase 3 per-layer weights for L_miss
  router/ours/metrics.json   dev metrics of the mu = 0.1 run, for the comparison

Standard library only. The npz traces are already compressed, so the zip just stores them.
"""

import argparse
import json
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "kaggle", "data")
DEV_TRACES = 10  # Config.dev_traces in moecache/train/train_router.py


def index_rows(trace_dir):
    """Rows of index.jsonl as load_index sees them: last row per (problem, sample) wins, file must exist, sorted."""
    seen = {}
    with open(os.path.join(trace_dir, "index.jsonl"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                seen[(r["problem_id"], r["sample"])] = r
    rows = [r for r in seen.values() if os.path.exists(os.path.join(trace_dir, r["file"]))]
    return sorted(rows, key=lambda r: (r["problem_id"], r["sample"]))


def main():
    ap = argparse.ArgumentParser()
    default_out = os.path.normpath(os.path.join(ROOT, "..", "..", "moecache-local", "moecache_mu0_data.zip"))
    ap.add_argument("--out", default=default_out)
    a = ap.parse_args()

    plan = []  # (source path, path inside the zip)
    for split, keep in (("train", None), ("dev", DEV_TRACES)):
        src = os.path.join(DATA, "traces", split)
        rows = index_rows(src)[:keep] if keep else index_rows(src)
        plan += [(os.path.join(src, r["file"]), f"traces/{split}/{r['file']}") for r in rows]
        plan.append(("\n".join(json.dumps(r) for r in rows) + "\n", f"traces/{split}/index.jsonl"))
        print(f"{split}: {len(rows)} traces")
    for rel in ("predictor.pt", "layer_weights.json", "router/ours/metrics.json"):
        plan.append((os.path.join(DATA, *rel.split("/")), rel))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with zipfile.ZipFile(a.out + ".tmp", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for src, rel in plan:
            name = "moecache_data/" + rel
            if src.endswith("\n"):  # generated index.jsonl
                z.writestr(name, src)
            else:
                z.write(src, name)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 2**30:.2f} GB, {len(plan)} files)")


if __name__ == "__main__":
    main()
