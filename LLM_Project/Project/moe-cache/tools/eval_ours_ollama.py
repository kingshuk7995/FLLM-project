"""Evaluate the trained routers with Ollama on this PC, against the original model's Phase 1 samples.

The trained routers change only three float32 tensors per layer (ffn_gate_inp.weight, ffn_gate_inp.scale and
ffn_down_exps.scale), so they are written into a copy of the GGUF and Ollama generates with them at its normal speed.
Transfers come from teacher-forced traces of the generated text with the same routers, replayed through the simulator.

  python tools/eval_ours_ollama.py patch       # copy the GGUF, write the routers in, register with Ollama
  python tools/eval_ours_ollama.py generate    # 65 eval problems x 4 samples; prompts, budgets, seeds as Phase 1
  python tools/eval_ours_ollama.py grade       # grade ours and re-grade the original samples on this machine
  python tools/eval_ours_ollama.py trace       # teacher-forced routes of our samples
  python tools/eval_ours_ollama.py compile     # paired comparison -> runs/<time>-ours-ollama/

Every step can be resumed. Large files (model copy, generations, traces) go to --work, which defaults to
../../moecache-local next to the Project folder (override with --work or $MOECACHE_WORK).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
KAGGLE = os.path.join(ROOT, "kaggle", "data")
LOCAL_WORK = os.environ.get("MOECACHE_WORK", os.path.normpath(os.path.join(ROOT, "..", "..", "moecache-local")))
os.environ.setdefault("MOECACHE_DATA", KAGGLE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

ROUTER_CKPT = os.path.join(KAGGLE, "router", "ours", "router.pt")
PRED_ORIG = os.path.join(KAGGLE, "predictor.pt")
PRED_OURS = os.path.join(KAGGLE, "router", "ours", "predictor_round.pt")
MODEL = "gemma4-26b-ours"
PORT = 11435  # not 11434: a desktop Ollama may already be running there
LIMIT, SAMPLES = 65, 4  # the Phase 1 eval set: first 65 eval problems, 4 samples each
TENSORS = (
    ("proj.weight", "blk.{}.ffn_gate_inp.weight"),
    ("scale", "blk.{}.ffn_gate_inp.scale"),
    ("per_expert_scale", "blk.{}.ffn_down_exps.scale"),
)


def log(*m):
    print(time.strftime("%H:%M:%S"), *m, flush=True)


# ------------------------------------------------------------------------------------------- patch
def router_arrays():
    import torch

    ck = torch.load(ROUTER_CKPT, map_location="cpu", weights_only=False)
    log(f"router checkpoint: step {ck['step']}, {len(ck['routers'])} layers")
    return [{k: sd[k].float().numpy().astype("<f4") for k, _ in TENSORS} for sd in ck["routers"]]


def write_routers(path, routers):
    from moecache.vendor.gguf_reader import GGUFFile

    g = GGUFFile(path)
    spots = []
    for l, sd in enumerate(routers):
        for key, name in TENSORS:
            t = g.tensors[name.format(l)]
            assert t["type"] == "F32" and t["nbytes"] == sd[key].nbytes, (name.format(l), t, sd[key].shape)
            spots.append((g.data_offset + t["offset"], sd[key]))
    del g
    with open(path, "r+b") as f:
        for off, arr in spots:
            f.seek(off)
            f.write(arr.tobytes())


def check_routers(path, routers):
    """Byte-compare every router tensor in a GGUF with the checkpoint."""
    from moecache.vendor.gguf_reader import GGUFFile

    g = GGUFFile(path)
    for l, sd in enumerate(routers):
        for key, name in TENSORS:
            if not np.array_equal(np.frombuffer(g.raw(name.format(l)).tobytes(), "<f4"), sd[key].ravel()):
                return False
    return True


class LocalOllama:
    """A private `ollama serve` (own port, models and temp dir under --work) that ollama_gen.generate_one can use."""

    def __init__(self, work, parallel, num_ctx=8192):
        self.work, self.parallel, self.num_ctx, self.p = work, parallel, num_ctx, None
        self.url = f"http://127.0.0.1:{PORT}"

    def env(self):
        tmp = os.path.join(self.work, "tmp")
        os.makedirs(tmp, exist_ok=True)
        return dict(
            os.environ,
            OLLAMA_HOST=f"127.0.0.1:{PORT}",
            OLLAMA_MODELS=os.path.join(self.work, "ollama"),
            TMP=tmp,
            TEMP=tmp,
            OLLAMA_NUM_PARALLEL=str(self.parallel),
            OLLAMA_KEEP_ALIVE="-1",
            OLLAMA_FLASH_ATTENTION="0",
            OLLAMA_MAX_LOADED_MODELS="1",
        )

    def up(self):
        try:
            urllib.request.urlopen(self.url + "/api/version", timeout=3).read()
            return True
        except Exception:
            return False

    def start(self):
        if self.up():  # a server left over from an earlier step may use another parallel setting
            self.kill_server()
        self.p = subprocess.Popen(
            ["ollama", "serve"],
            env=self.env(),
            stdout=open(os.path.join(self.work, "ollama.log"), "a"),
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        for _ in range(120):
            if self.up():
                return
            time.sleep(1)
        raise RuntimeError("ollama serve did not start; see " + os.path.join(self.work, "ollama.log"))

    def kill_server(self):
        """Stop whatever listens on our port (always our own private server), including its model runner."""
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, check=False).stdout
        pids = {ln.split()[-1] for ln in out.splitlines() if f"127.0.0.1:{PORT} " in ln and "LISTENING" in ln}
        for pid in pids:
            subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True, check=False)
        for _ in range(30):
            if not self.up():
                return
            time.sleep(1)

    def stop(self):
        if self.p is not None:
            subprocess.run(
                ["taskkill", "/PID", str(self.p.pid), "/T", "/F"], capture_output=True, check=False
            )  # /T: the runner too
            self.p.wait(timeout=60)
            self.p = None

    def blob(self):
        blobs = [
            b
            for b in glob.glob(os.path.join(self.work, "ollama", "blobs", "sha256-*"))
            if os.path.getsize(b) > 10 * 2**30
        ]
        return max(blobs, key=os.path.getsize) if blobs else None

    def api(self, prompt, **opts):
        stop = opts.pop("stop", None)
        body = dict(model=MODEL, prompt=prompt, raw=True, stream=False, options=opts)
        if stop:
            body["options"]["stop"] = stop
        req = urllib.request.Request(
            self.url + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        return json.loads(urllib.request.urlopen(req, timeout=7200).read())


def patch(a):
    from moecache.common import find_gguf

    routers = router_arrays()
    ol = LocalOllama(a.work, a.parallel)
    if ol.blob() and check_routers(ol.blob(), routers):
        log("already registered with the trained routers:", ol.blob())
        return
    src, dst = find_gguf(), os.path.join(a.work, "gemma-ours.gguf")
    os.makedirs(a.work, exist_ok=True)
    if not os.path.exists(dst):
        log(f"copying {src} -> {dst}")
        shutil.copyfile(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    write_routers(dst, routers)
    assert check_routers(dst, routers), "patched GGUF does not hold the trained routers"
    assert not check_routers(src, routers), "the source GGUF already holds these routers (wrong source file?)"
    log("routers written and verified in", dst)
    ol.start()
    mf = os.path.join(a.work, "Modelfile")
    with open(mf, "w", encoding="utf-8") as f:
        f.write(f'FROM {dst}\nTEMPLATE """{{{{ .Prompt }}}}"""\nPARAMETER num_ctx {ol.num_ctx}\n')
    subprocess.run(["ollama", "create", MODEL, "-f", mf], env=ol.env(), check=True)
    assert ol.blob() and check_routers(ol.blob(), routers), "Ollama's copy does not hold the trained routers"
    ol.stop()
    os.remove(dst)  # Ollama's blob is the same file, and `trace` reads that
    log("registered", MODEL, "->", ol.blob())


# ------------------------------------------------------------------------------------------- generate
def eval_rows():
    from moecache.pipeline import splits

    return splits(LIMIT)["eval"]


def generate(a):
    from moecache.eval.generate import load_tokenizer
    from moecache.eval.ollama_gen import generate_one

    ol = LocalOllama(a.work, a.parallel)
    assert ol.blob() and check_routers(ol.blob(), router_arrays()), "run `patch` first"
    out = os.path.join(a.work, "gen", "eval")
    os.makedirs(out, exist_ok=True)
    # sample 0 of every problem first, then sample 1, ..., so stopping early still covers all problems evenly
    rows = eval_rows()
    jobs = [
        (r, s)
        for s in range(a.samples)
        for r in rows
        if not os.path.exists(os.path.join(out, f"{r['question_id']}__s{s}.json"))
    ]
    jobs = jobs[: a.max_jobs] if a.max_jobs else jobs
    deadline = time.time() + a.hours * 3600 if a.hours else None
    log(f"generation: {len(jobs)} samples to do, {a.parallel} in parallel")
    tok = load_tokenizer()
    ol.start()
    t0, done, toks = time.time(), 0, 0

    def one(r, s):  # an Ollama error costs a retry, not the whole run
        for attempt in range(3):
            try:
                return generate_one(ol, tok, r, s, {})
            except Exception as ex:
                log(f"{r['question_id']}__s{s}: {type(ex).__name__}: {ex}; retry {attempt + 1}/3")
                time.sleep(20)
        return None

    try:
        with ThreadPoolExecutor(a.parallel) as ex:
            it, futs = iter(jobs), {}
            while True:
                while len(futs) < a.parallel and not (deadline and time.time() > deadline):
                    j = next(it, None)
                    if j is None:
                        break
                    futs[ex.submit(one, j[0], j[1])] = j
                if not futs:
                    break
                fin, _ = wait(list(futs), return_when=FIRST_COMPLETED)
                for f in fin:
                    r, s = futs.pop(f)
                    g = f.result()
                    if g is None:
                        continue
                    p = os.path.join(out, f"{r['question_id']}__s{s}.json")
                    with open(p + ".tmp", "w", encoding="utf-8") as fh:
                        json.dump(g, fh)
                    os.replace(p + ".tmp", p)
                    done, toks = done + 1, toks + g["eval_tokens"]
                    el = time.time() - t0
                    log(
                        f"generated {done}/{len(jobs)}: {r['question_id']}__s{s} {g['eval_tokens']} tok; "
                        f"{toks / el:.1f} tok/s; about {(len(jobs) - done) * el / done / 3600:.1f} h left"
                    )
        if deadline and time.time() > deadline:
            log(f"time limit: stopped launching after {done} samples")
    finally:
        ol.stop()


# ------------------------------------------------------------------------------------------- grade
def grade(a):
    from moecache.eval.harness import Graders, Problems

    p = Problems()
    g = Graders(p, workers=a.grade_workers)
    pending = []
    for src, dst in (
        (os.path.join(a.work, "gen", "eval"), os.path.join(a.work, "grade", "eval")),
        (os.path.join(KAGGLE, "gen", "eval"), os.path.join(a.work, "grade_original", "eval")),
    ):
        os.makedirs(dst, exist_ok=True)
        for f in sorted(glob.glob(os.path.join(src, "*.json"))):
            out = os.path.join(dst, os.path.basename(f))
            if not os.path.exists(out):
                r = json.load(open(f, encoding="utf-8"))

                def save(res, out=out):
                    with open(out, "w", encoding="utf-8") as fh:
                        json.dump(res, fh)

                pending.append(g.submit(r["question_id"], r["answer"], save))
    log(f"grading {len(pending)} samples")
    for i, j in enumerate(pending):
        j.result()
        if (i + 1) % 50 == 0:
            log(f"graded {i + 1}/{len(pending)}")
    g.close()


# ------------------------------------------------------------------------------------------- trace
def trace(a):
    ol = LocalOllama(a.work, a.parallel)
    blob = ol.blob()
    assert blob and check_routers(blob, router_arrays()), "run `patch` first"
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "moecache.eval.trace_worker",
            a.work,
            "eval",
            blob,
            a.device,
            str(time.time() + 48 * 3600),
        ],
        cwd=ROOT,
        env=env,
    )


# ------------------------------------------------------------------------------------------- compile
def sample_metrics(tr, gen, verdict, net, device):
    from moecache.predict.train_predictor import predict_trace
    from moecache.sim.cache import prefill_steps, simulate

    pre = prefill_steps(tr.prompt_routes)
    routes = tr.routes
    out = dict(
        problem=tr.problem_id,
        sample=tr.sample,
        difficulty=tr.difficulty,
        ac=verdict == "AC",
        verdict=verdict,
        tokens=tr.T,
        think=tr.think_len,
        budget_hit=bool(gen["budget_hit"]),
        answer_truncated=bool(gen["answer_truncated"]),
        distinct=float(np.mean([len(np.unique(routes[:, l])) for l in range(routes.shape[1])])),
    )
    for pol in ("fifo", "lru", "lfru", "belady"):
        out[pol] = int(simulate(routes, pol, capacity=29, prefill=pre).demand)
    out["prob_belady"] = int(
        simulate(routes, "prob_belady", capacity=29, prefill=pre, scores=predict_trace(net, tr, device=device)).demand
    )
    tr.release()
    return out


def side(trace_dir, gen_dir, grade_dir, predictor, device):
    from moecache.predict.train_predictor import load_predictor
    from moecache.sim.traces import load_index

    net, _ = load_predictor(predictor, device)
    rows = []
    for tr in load_index(trace_dir):
        name = f"{tr.problem_id}__s{tr.sample}.json"
        gen = json.load(open(os.path.join(gen_dir, name), encoding="utf-8"))
        gp = os.path.join(grade_dir, name)
        verdict = json.load(open(gp, encoding="utf-8"))["verdict"] if os.path.exists(gp) else ""
        rows.append(sample_metrics(tr, gen, verdict, net, device))
    return {(r["problem"], r["sample"]): r for r in rows}


def per_problem(rows, keys, field):
    per = {}
    for k in keys:
        per.setdefault(k[0], []).append(float(rows[k][field]))
    probs = sorted(per)
    return probs, np.array([np.mean(per[p]) for p in probs])


def compile_results(a):
    import torch

    from moecache.common import make_run, write_json
    from moecache.eval.stats import equivalent, paired_bootstrap_diff, paired_bootstrap_ratio

    device = "cuda" if torch.cuda.is_available() else "cpu"
    orig = side(
        os.path.join(KAGGLE, "traces", "eval"),
        os.path.join(KAGGLE, "gen", "eval"),
        os.path.join(a.work, "grade_original", "eval"),
        PRED_ORIG,
        device,
    )
    ours = side(
        os.path.join(a.work, "traces", "eval"),
        os.path.join(a.work, "gen", "eval"),
        os.path.join(a.work, "grade", "eval"),
        PRED_OURS,
        device,
    )
    # Compare on the problems both sides have. Each side averages all of its samples of a problem
    # (the original has 4 per problem, ours may have fewer).
    probs = sorted({k[0] for k in ours} & {k[0] for k in orig})
    assert probs, "no problem has both original and `ours` traces"
    ko = [k for k in orig if k[0] in probs]
    kn = [k for k in ours if k[0] in probs]
    _, ac_o = per_problem(orig, ko, "ac")
    _, ac_n = per_problem(ours, kn, "ac")
    ci = paired_bootstrap_diff(ac_n, ac_o)
    res = dict(
        n_problems=len(probs),
        samples=dict(original=len(ko), ours=len(kn)),
        pass_at_1=dict(
            original=float(ac_o.mean()), ours=float(ac_n.mean()), diff_ci=ci, equivalent_3pp=bool(equivalent(ci, 0.03))
        ),
    )
    diff = {}
    for d in ("easy", "medium", "hard"):
        pd_ = [p for p in probs if orig[next(k for k in ko if k[0] == p)]["difficulty"] == d]
        if pd_:
            diff[d] = dict(
                problems=len(pd_),
                original=float(per_problem(orig, [k for k in ko if k[0] in pd_], "ac")[1].mean()),
                ours=float(per_problem(ours, [k for k in kn if k[0] in pd_], "ac")[1].mean()),
            )
    res["pass_at_1_by_difficulty"] = diff
    pols = ("fifo", "lru", "lfru", "prob_belady", "belady")
    table = []
    for name, rows, ks in (("original", orig, ko), ("ours", ours, kn)):
        T = sum(rows[k]["tokens"] for k in ks)
        for pol in pols:
            solved = [rows[k][pol] for k in ks if rows[k]["ac"]]
            table.append(
                dict(
                    routers=name,
                    policy=pol,
                    transfers_per_sample=float(per_problem(rows, ks, pol)[1].mean()),
                    miss_rate=sum(rows[k][pol] for k in ks) / (T * 30 * 8),
                    transfers_per_solved=float(np.mean(solved)) if solved else float("nan"),
                )
            )
    res["transfers"] = table
    for pol in pols:
        res.setdefault("ratio_ours_over_original", {})[pol] = paired_bootstrap_ratio(
            per_problem(ours, kn, pol)[1], per_problem(orig, ko, pol)[1]
        )
    o_lru, n_pb = per_problem(orig, ko, "lru")[1], per_problem(ours, kn, "prob_belady")[1]
    res["headline"] = dict(
        original_lru=float(o_lru.mean()),
        ours_prob_belady=float(n_pb.mean()),
        reduction=float(o_lru.mean() / n_pb.mean()),
        ratio_ci=paired_bootstrap_ratio(n_pb, o_lru),
    )
    for f in ("tokens", "think", "budget_hit", "answer_truncated", "distinct"):
        res.setdefault("lengths_and_usage", {})[f] = dict(
            original=float(per_problem(orig, ko, f)[1].mean()), ours=float(per_problem(ours, kn, f)[1].mean())
        )
    res["verdicts"] = {
        n: {v: sum(1 for k in ks if rows[k]["verdict"] == v) for v in sorted({rows[k]["verdict"] for k in ks})}
        for n, rows, ks in (("original", orig, ko), ("ours", ours, kn))
    }
    flips = dict(both=0, only_original=0, only_ours=0, neither=0)  # same problem and sample index = same seed
    for k in sorted(set(ko) & set(kn)):
        flips[
            ("both" if ours[k]["ac"] else "only_original")
            if orig[k]["ac"]
            else ("only_ours" if ours[k]["ac"] else "neither")
        ] += 1
    res["paired_outcomes_same_seed"] = flips
    run = make_run("ours-ollama", dict(work=a.work, router=ROUTER_CKPT), os.path.join(ROOT, "runs"))
    write_json(os.path.join(run, "results.json"), res)
    write_json(
        os.path.join(run, "per_sample.json"),
        dict(original=[orig[k] for k in sorted(ko)], ours=[ours[k] for k in sorted(kn)]),
    )
    print(json.dumps(res, indent=1, default=float))
    log("written to", run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["patch", "generate", "grade", "trace", "compile"])
    ap.add_argument("--work", default=LOCAL_WORK)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--max-jobs", type=int, default=0, help="generate: stop after this many samples (for a speed test)")
    ap.add_argument(
        "--samples", type=int, default=SAMPLES, help="generate: samples per problem with the trained routers"
    )
    ap.add_argument("--hours", type=float, default=0, help="generate: stop launching new samples after this long")
    ap.add_argument("--grade-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dict(patch=patch, generate=generate, grade=grade, trace=trace, compile=compile_results)[a.step](a)


if __name__ == "__main__":
    main()
