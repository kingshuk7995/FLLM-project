"""Does the predictor code work on real routing? Cross-fits on the original report's 150 traces.

    python tools/dryrun_predictor.py --report ../moe_offload/kaggle/lcb_results

The report's traces have no router inputs or logits, so the features are zero and the probabilities rank-based.
It trains on one half of the eval set and tests on the other half. That is a plumbing check, not a result; the real
run trains on the train split.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moecache.predict.train_predictor import gate2, recall, train
from moecache.sim.traces import report_traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--test", type=int, default=32)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    traces = report_traces(a.report)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(traces))
    te = [traces[i] for i in idx[: a.test]]
    tr = [traces[i] for i in idx[a.test :]]
    net = train(tr, te[:8], epochs=a.epochs, per_trace=128, device=device)
    res = dict(recall={k: round(float(v), 4) for k, v in recall(net, te[:16], device=device).items()})
    res["gate2"] = {
        k: dict(rate=round(v["miss_rate"], 4), transfers=v["transfers"], gap_closed=round(v["gap_closed"], 3))
        for k, v in gate2(net, te, device).items()
    }
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
