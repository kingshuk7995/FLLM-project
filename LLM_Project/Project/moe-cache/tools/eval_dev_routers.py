"""Score saved routers on every dev trace, one trace at a time.

    python tools/eval_dev_routers.py --data DIR --out data/eval_dev --runs original mu01_s1_133 ... [--deadline-h H]

The router-training runs scored only the first 10 dev traces (Config.dev_traces, 5 problems). This computes the same
metrics (train_router.dev_metrics: output KL, ProbBelady/LRU/Belady transfers, usage entropy) on all of them, per
trace, so differences between runs can be checked across problems.

DIR holds traces/dev/ (index.jsonl and the npz files), predictor.pt (the Phase 2 predictor) and
routers/<run>/{router.pt, predictor_round.pt}. The run "original" is the original routers with the Phase 2 predictor;
every other run uses its own router checkpoint and the predictor refit at that point of its training.

Each run appends one JSON line per trace to <out>/<run>.jsonl as it goes. Traces already in that file are skipped,
so a job cut short can be resumed with the earlier output copied back into <out>.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {(r["problem_id"], r["sample"]) for r in map(json.loads, filter(str.strip, f))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help='"original" or folder names under DIR/routers')
    ap.add_argument("--deadline-h", type=float, default=11.0, help="stop starting new traces after this many hours")
    a = ap.parse_args()
    t_end = time.time() + a.deadline_h * 3600

    import torch

    from moecache.common import find_gguf
    from moecache.model.load import GemmaEngine
    from moecache.predict.train_predictor import load_predictor
    from moecache.sim.traces import load_index
    from moecache.train.train_router import Config, dev_metrics, load_routers

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    eng = GemmaEngine(find_gguf(), [device], layout="stream")
    original = [{k: v.detach().clone().cpu() for k, v in r.state_dict().items()} for r in eng.routers]
    traces = load_index(os.path.join(a.data, "traces", "dev"))
    cfg = Config()  # only its capacity (29 slots per layer) is used, as in training
    os.makedirs(a.out, exist_ok=True)

    for run in a.runs:
        if run == "original":
            for r, sd in zip(eng.routers, original):
                r.load_state_dict(sd)
            predictor, _ = load_predictor(os.path.join(a.data, "predictor.pt"), device)
        else:
            run_dir = os.path.join(a.data, "routers", run)
            ck = load_routers(eng, os.path.join(run_dir, "router.pt"), device)
            print(f"[{run}] routers from step {ck['step']}", flush=True)
            predictor, _ = load_predictor(os.path.join(run_dir, "predictor_round.pt"), device)
        path = os.path.join(a.out, f"{run}.jsonl")
        done = done_keys(path)
        todo = [t for t in traces if (t.problem_id, t.sample) not in done]
        print(f"[{run}] {len(done)} traces already scored, {len(todo)} to go", flush=True)
        for i, tr in enumerate(todo):
            if time.time() > t_end:
                print(f"[{run}] deadline reached after {i} traces; rerun with this output attached to continue")
                return
            t0 = time.time()
            tokens = int(tr.T)
            m = dev_metrics(eng, [tr], cfg, predictor, device)
            row = dict(problem_id=tr.problem_id, sample=tr.sample, difficulty=tr.difficulty, tokens=tokens)
            row.update({k: v for k, v in m.items() if k != "n"})
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"[{run}] {i + 1}/{len(todo)} {tr.problem_id}/{tr.sample}: transfers={m['transfers_prob']:.4g} "
                f"kl={m['output_kl']:.3g} {time.time() - t0:.0f}s",
                flush=True,
            )
        del predictor
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
