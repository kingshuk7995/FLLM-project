"""Phase driver for Kaggle (2x T4, 32 GB VRAM in total).

    python -m moecache.pipeline phase1|phase2|phase3|phase4|phase5|gates [--budget-h 8] [--limit N] ...

Each phase runs as its own version of the Kaggle notebook, and results pile up in the notebook outputs. Every phase
resumes from the latest output, which is copied into the working data dir
first, so finished work is skipped and each version's output contains everything up to that point.
"""

from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import shutil
import subprocess
import sys
import time

from .common import ROOT, find_gguf, make_run, read_json, seed_everything, write_json

DATA = os.environ.get("MOECACHE_DATA", os.path.join(ROOT, "data"))
SAMPLES = dict(eval=4, dev=2, train=1)
STRIDE = dict(eval=1, dev=1, train=4)
TEACHER = dict(eval=False, dev=True, train=True)
# a directory holding any of these is an earlier output of this pipeline
MARKERS = ("gen/eval", "gen/dev", "gen/train", "traces", "predictor.pt", "router", "eval")
GRADE_RESERVE_H = 0.75  # phase 5: hours kept back for the last batch, grading and the report
OUTPUT_WARN_GB = 18  # Kaggle keeps at most 20 GB of notebook output


def find_inputs(root="/kaggle/input", max_depth=5):
    """Earlier outputs of this pipeline among the attached inputs (Kaggle mounts them at varying depths)."""
    found = []
    for dp, dirs, _ in os.walk(root):
        rel = os.path.relpath(dp, root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if os.path.basename(dp) in ("data", "moecache_data") and any(
            os.path.exists(os.path.join(dp, m)) for m in MARKERS
        ):
            found.append(dp)
            dirs[:] = []
        elif depth >= max_depth:
            dirs[:] = []
    return sorted(found)


INPUTS = find_inputs()


def _merge_index(src, dst):
    """Append the rows of src/index.jsonl whose trace file is not listed in dst yet."""
    known = set()
    if os.path.exists(dst):
        with open(dst, encoding="utf-8") as f:
            known = {json.loads(line)["file"] for line in f if line.strip()}
    added = 0
    with open(src, encoding="utf-8") as f, open(dst, "a", encoding="utf-8") as out:
        for line in f:
            if line.strip() and json.loads(line)["file"] not in known:
                known.add(json.loads(line)["file"])
                out.write(line.rstrip("\n") + "\n")
                added += 1
    return added


def carry_forward(inputs, data):
    """Copy earlier outputs into the working data dir.

    Finished work is then skipped, and each version's output is complete on its own. Existing files are never
    overwritten. shutil.copyfile instead of copy2, because Kaggle inputs are read-only and the copies must stay
    writable.
    """
    copied = 0
    for src in inputs:
        for dp, _, files in os.walk(src):
            target = os.path.join(data, os.path.relpath(dp, src))
            for name in files:
                if ".tmp" in name:
                    continue
                os.makedirs(target, exist_ok=True)
                s, d = os.path.join(dp, name), os.path.join(target, name)
                if name == "index.jsonl":
                    copied += 1 if _merge_index(s, d) else 0
                elif not os.path.exists(d):
                    shutil.copyfile(s, d)
                    copied += 1
    if inputs:
        gb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(data) for f in fs) / 2**30
        print(f"[resume] carried {copied} files forward from {inputs}; data dir is now {gb:.2f} GB", flush=True)
        if gb > OUTPUT_WARN_GB:
            print(f"[resume] WARNING: over {OUTPUT_WARN_GB} GB, close to Kaggle's 20 GB output limit", flush=True)
    return copied


def trace_dirs(split):
    return os.path.join(DATA, "traces", split)


def dataset_file(name):
    """Look for a file in the writable data dir first, then in the bundled data/ and the Kaggle inputs."""
    for d in [DATA, os.path.join(ROOT, "data")] + INPUTS:  # the notebook writes data/splits.json next to the code
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    # e.g. a file uploaded as a separate Kaggle dataset
    hits = sorted(glob.glob(os.path.join("/kaggle/input", "**", name), recursive=True))
    return hits[0] if hits else os.path.join(DATA, name)


def splits(limit=0):
    """Return {split: [dataset rows]}. data/splits.json is rebuilt (deterministically) if it is missing."""
    sp_path = dataset_file("splits.json")
    if not os.path.exists(sp_path):
        from tools.make_splits import make

        write_json(sp_path, make())
    sp = read_json(sp_path)
    from .eval.harness import Problems

    p = Problems()
    out = {}
    for s in ("eval", "dev", "train"):
        rows = [p.row(x["question_id"]) for x in sp["problems"] if x["split"] == s]
        out[s] = rows[:limit] if limit else rows
    return out


def n_gpus():
    import torch

    return max(1, torch.cuda.device_count())


def phase1(a):
    """Sample with Ollama (fast, same GGUF), grade, then record teacher-forced traces on every GPU."""
    from .eval.generate import load_tokenizer
    from .eval.ollama_gen import restore_report
    from .eval.ollama_gen import run as ollama_run

    deadline = time.time() + a.budget_h * 3600
    if a.report:
        print("restored", restore_report(a.report, DATA), "report generations as eval sample s0", flush=True)
    rows = splits(a.limit)
    gen_rows = {k: v for k, v in rows.items() if not a.only or k in a.only.split(",")}
    blob = (
        ollama_run(DATA, gen_rows, SAMPLES, deadline - 2 * 3600, load_tokenizer(), parallel=a.parallel) or find_gguf()
    )
    n = n_gpus()
    procs = []
    for split in gen_rows:
        procs_s = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "moecache.eval.trace_worker",
                    DATA,
                    split,
                    blob,
                    f"cuda:{d}",
                    str(deadline),
                    "--stride",
                    str(STRIDE[split]),
                    "--rank",
                    str(d),
                    "--world",
                    str(n),
                ]
                + (["--teacher"] if TEACHER[split] else []),
                cwd=ROOT,
            )
            for d in range(n)
        ]
        procs.append(procs_s)
        for p in procs_s:
            p.wait()
    print("phase1 finished", flush=True)


def phase2(a):
    """Train the lookahead predictor, then build the Gate 2 table on the eval traces."""
    import torch

    from .predict.train_predictor import gate2, recall, train
    from .sim.traces import load_index

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tr, dv = load_index(trace_dirs("train")), load_index(trace_dirs("dev"))
    print(f"predictor: {len(tr)} train traces, {len(dv)} dev traces", flush=True)
    start = time.time()
    # training gets 60% of the budget, Gate 2 the rest
    net = train(tr, dv, epochs=a.epochs, device=device, deadline=start + 0.6 * a.budget_h * 3600)
    os.makedirs(DATA, exist_ok=True)
    torch.save(dict(state=net.state_dict(), cfg=net.cfg, c=8), os.path.join(DATA, "predictor.pt"))
    res = dict(recall={k: float(v) for k, v in recall(net, dv, device=device).items()})
    ev = load_index(trace_dirs("eval"))
    if ev:
        res["gate2"] = gate2(net, ev, device, deadline=start + a.budget_h * 3600)
    write_json(os.path.join(make_run("gate2", vars(a), os.path.join(DATA, "runs")), "gate2.json"), res)
    print(json.dumps(res, indent=1, default=float), flush=True)


def phase3(a):
    """Sensitivity curves and the per-layer KL budget for calibrated substitution."""
    import torch

    from .model.load import GemmaEngine
    from .routing.allocate_kl import lagrangian_allocate, layer_weights_from_allocation
    from .routing.calibrated_sub import sensitivity_curves
    from .sim.traces import load_index

    thetas = [dict(alpha=x) for x in (0.1, 0.2, 0.3, 0.35)]
    dev = load_index(trace_dirs("dev"))[: a.traces]
    eng = GemmaEngine(find_gguf(), ["cuda:0" if torch.cuda.is_available() else "cpu"], layout="stream")
    layers, ths, dm, kl = sensitivity_curves(eng, dev, "smoe", thetas, policy=a.policy, max_tokens=a.max_tokens)
    choice, tot_kl, saved, price = lagrangian_allocate(dm, kl, a.eps)
    out = dict(
        layers=layers,
        thetas=ths,
        dmiss=dm.tolist(),
        kl=kl.tolist(),
        choice=choice.tolist(),
        eps=a.eps,
        total_kl=tot_kl,
        saved_per_token=saved,
        price=price,
    )
    write_json(os.path.join(DATA, "calibrated_smoe.json"), out)
    write_json(os.path.join(DATA, "layer_weights.json"), layer_weights_from_allocation(dm, kl, choice).tolist())
    print(json.dumps({k: v for k, v in out.items() if k not in ("dmiss", "kl")}, indent=1, default=float), flush=True)


def phase4(a):
    """Train the routers on both GPUs (one rank per GPU, gradients averaged over TCP)."""
    import yaml

    predictor = dataset_file("predictor.pt")
    if not os.path.exists(predictor):
        raise FileNotFoundError(
            "predictor.pt not found: attach it as a Kaggle dataset (Phase 4 would otherwise train without a predictor)"
        )
    kept = os.path.join(DATA, "predictor.pt")
    if os.path.abspath(predictor) != os.path.abspath(kept):  # keep a copy so later runs only need the latest output
        shutil.copyfile(predictor, kept)
    print(f"[phase4] predictor from {predictor}", flush=True)
    find_gguf()  # download once here, not from both ranks at the same time
    cfg = yaml.safe_load(open(a.config, encoding="utf-8")) if a.config else {}
    cfg.setdefault("train", trace_dirs("train"))
    cfg.setdefault("dev", trace_dirs("dev"))
    cfg.setdefault("predictor", kept)
    cfg.setdefault("out", os.path.join(DATA, "router", cfg.get("name", "ours")))
    # copying the inputs and downloading the model count against the time budget
    cfg.setdefault("deadline_h", a.budget_h - (time.time() - a.start) / 3600)
    if os.path.exists(dataset_file("layer_weights.json")):
        cfg.setdefault("layer_weights", dataset_file("layer_weights.json"))
    from dataclasses import fields

    from .train.train_router import Config

    keep = {f.name for f in fields(Config)}
    cfg = {k: v for k, v in cfg.items() if k in keep}
    cp = os.path.join(DATA, "router_config.yaml")
    os.makedirs(DATA, exist_ok=True)
    yaml.safe_dump(cfg, open(cp, "w", encoding="utf-8"))
    n = n_gpus()
    procs = [
        subprocess.Popen(
            [sys.executable, "-m", "moecache.train.train_router", "--config", cp],
            cwd=ROOT,
            env=dict(
                os.environ, CUDA_VISIBLE_DEVICES=str(d), WORLD=str(n), RANK=str(d), PORT="29555", PYTHONUNBUFFERED="1"
            ),
        )
        for d in range(n)
    ]
    while True:  # if one rank dies the other would wait for it forever, so stop both
        codes = [p.poll() for p in procs]
        if any(c not in (None, 0) for c in codes):
            for p in procs:
                if p.poll() is None:
                    p.kill()
            raise RuntimeError(f"router training failed, exit codes {codes}")
        if all(c == 0 for c in codes):
            break
        time.sleep(10)


def phase5(a):
    """Generate with every configuration of configs/eval_matrix.yaml (resident engine), grade, write the report."""
    import torch
    import yaml

    from .common import read_json
    from .eval.generate import GenConfig, load_tokenizer, run_config
    from .eval.harness import Graders, Problems
    from .model.load import GemmaEngine
    from .predict.train_predictor import load_predictor
    from .train.train_router import load_routers

    deadline = a.start + (a.budget_h - GRADE_RESERVE_H) * 3600  # grading and the report run after generation
    matrix = yaml.safe_load(open(a.config, encoding="utf-8"))
    rows = splits(a.limit)["eval"]
    samples = matrix.get("samples", 2)
    tok = load_tokenizer()
    out = os.path.join(DATA, "eval")
    os.makedirs(out, exist_ok=True)
    write_json(os.path.join(out, "problems.json"), {r["question_id"]: r["difficulty"] for r in rows})
    devices = [f"cuda:{d}" for d in range(n_gpus())] if torch.cuda.is_available() else ["cpu"]
    eng = GemmaEngine(find_gguf(), devices, layout="resident", feat_dim=64)
    # restored after each trained-router config
    original_routers = [{k: v.clone() for k, v in r.state_dict().items()} for r in eng.routers]
    pred = None
    for c in matrix["configs"]:
        cfg = GenConfig(name=c["name"], **{k: v for k, v in c.items() if k != "name"}, batch=matrix.get("batch", 8))
        if cfg.predictor or cfg.policy == "prob_belady":
            pred, _ = load_predictor(
                dataset_file(cfg.predictor or "predictor.pt"), "cuda:0" if torch.cuda.is_available() else "cpu"
            )
        if cfg.router_ckpt:
            load_routers(eng, dataset_file(cfg.router_ckpt), devices[0])
        if isinstance(cfg.theta, str):  # e.g. "calibrated_smoe": the per-layer budget from Phase 3
            ch = read_json(dataset_file(f"{cfg.theta}.json"))
            cfg.theta = [ch["thetas"][i] if i >= 0 else None for i in ch["choice"]]
        run_config(
            eng,
            tok,
            None,
            cfg,
            os.path.join(out, c["name"]),
            samples=samples,
            seed_problems=rows,
            predictor=pred,
            deadline=deadline,
            log=lambda *m: print(*m, flush=True),
        )
        if cfg.router_ckpt:  # reloading the 12 GB of experts would need 32 GB at once
            for r, sd in zip(eng.routers, original_routers):
                r.load_state_dict(sd)
    p = Problems()
    g = Graders(p, workers=4)
    pending = []
    for f in glob.glob(os.path.join(out, "*", "*.json")):
        if f.endswith(".grade.json") or os.path.basename(f) == "problems.json":
            continue
        gp = f[:-5] + ".grade.json"
        if not os.path.exists(gp):
            r = read_json(f)
            pending.append(g.submit(r["problem_id"], r["answer"], functools.partial(write_json, gp)))
    for j in pending:
        j.result()
    g.close()
    subprocess.check_call(
        [sys.executable, "-m", "moecache.eval.report", out, "--baseline", "original"]
        + (["--ours"] + a.ours if a.ours else []),
        cwd=ROOT,
    )


def gates(a):
    """Gate 1: the eviction table on the eval traces, with slot allocations fitted on dev."""
    subprocess.check_call(
        [
            sys.executable,
            os.path.join(ROOT, "tools", "gate1.py"),
            "--traces",
            trace_dirs("eval"),
            "--fit-on",
            trace_dirs("dev"),
        ],
        cwd=ROOT,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["phase1", "phase2", "phase3", "phase4", "phase5", "gates"])
    ap.add_argument("--budget-h", type=float, default=10.0)
    ap.add_argument("--report", default=None, help="the original lcb_results dir: reused as eval sample s0")
    ap.add_argument("--only", default="", help="comma-separated splits for phase1 (e.g. 'eval,dev')")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--traces", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--policy", default="lru")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ours", nargs="*", default=[])
    a = ap.parse_args()
    a.start = time.time()
    seed_everything(0)
    os.makedirs(DATA, exist_ok=True)
    carry_forward(INPUTS, DATA)
    globals()[a.phase](a)


if __name__ == "__main__":
    main()
