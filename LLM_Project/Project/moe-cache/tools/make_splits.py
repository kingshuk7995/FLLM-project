"""Train / dev / eval splits, written to data/splits.json with the source of every problem.

eval  = the original report's 150 problems: the first 150 of the seed-0 permutation used by kaggle_lcb.py.
pool  = the other 905 LiveCodeBench v6 problems (de-duplicated against eval by id, title and url).
dev   = `--dev` problems sampled from the pool, stratified by difficulty.
train = the rest of the pool.

CodeContests / TACO problems are not added: the 2x T4 budget could not generate traces for them (see
docs/decisions.md).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moecache.common import LCB_DATASET, ROOT, write_json

URL_RE = re.compile(r"https?://\S+")


def norm_title(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def urls(content):
    return set(URL_RE.findall(content or ""))


def make(dev=100, seed=1, eval_n=150, report_gen=None):
    from datasets import load_dataset

    ds = load_dataset(LCB_DATASET, split="train")
    order = np.random.default_rng(0).permutation(len(ds)).tolist()
    eval_idx = order[:eval_n]
    eval_ids = {ds["question_id"][i] for i in eval_idx}
    if report_gen:
        rep = {f[:-5] for f in os.listdir(report_gen) if f.endswith(".json")}
        assert rep == eval_ids, f"eval list does not match the report: {sorted(rep ^ eval_ids)[:5]}"
    ev_titles = {norm_title(ds[i]["question_title"]) for i in eval_idx}
    ev_urls = set().union(*(urls(ds[i]["question_content"]) for i in eval_idx))
    pool = []
    removed = 0
    for i in order[eval_n:]:
        r = ds[i]
        if norm_title(r["question_title"]) in ev_titles or (urls(r["question_content"]) & ev_urls):
            removed += 1
            continue
        pool.append(i)
    rng = np.random.default_rng(seed)
    by_d = {d: [i for i in pool if ds[i]["difficulty"] == d] for d in ("easy", "medium", "hard")}
    frac = dev / len(pool)
    dev_idx = []
    for idx in by_d.values():
        dev_idx += rng.permutation(idx)[: round(frac * len(idx))].tolist()
    dev_set = set(dev_idx)
    train_idx = [i for i in pool if i not in dev_set]

    def rec(i, split):
        r = ds[i]
        return dict(
            question_id=r["question_id"],
            split=split,
            difficulty=r["difficulty"],
            platform=r["platform"],
            contest_date=r["contest_date"],
            source=LCB_DATASET,
            index=i,
        )

    splits = (
        [rec(i, "eval") for i in eval_idx] + [rec(i, "dev") for i in dev_idx] + [rec(i, "train") for i in train_idx]
    )
    return dict(
        seed=seed,
        n_eval=len(eval_idx),
        n_dev=len(dev_idx),
        n_train=len(train_idx),
        removed_as_duplicates=removed,
        problems=splits,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=100)
    ap.add_argument("--report-gen", default=os.path.join(ROOT, "..", "moe_offload", "kaggle", "lcb_results", "gen"))
    a = ap.parse_args()
    s = make(a.dev, report_gen=a.report_gen if os.path.isdir(a.report_gen) else None)
    p = os.path.join(ROOT, "data", "splits.json")
    write_json(p, s)
    print(json.dumps({k: v for k, v in s.items() if k != "problems"}), "->", p)


if __name__ == "__main__":
    main()
