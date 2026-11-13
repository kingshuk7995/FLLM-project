"""End-to-end local dry run on the real model: every phase on a few report traces with tiny budgets.
This only tests the plumbing; its numbers mean nothing.

    python tools/dryrun_pipeline.py --report ../moe_offload/kaggle/lcb_results

Written for a machine with one 8 GB GPU and 23 GB of RAM: the stream engine runs on the GPU, the resident engine on
the CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ["MOECACHE_DRYRUN"] = "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--qids", default="1873_D,1899_A,1899_D,2754,3033")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--think", type=int, default=12)
    ap.add_argument("--answer", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-cpu-gen", action="store_true")
    a = ap.parse_args()
    from moecache.common import ROOT, find_gguf, write_json

    out = a.out or os.path.join(ROOT, "runs", "dryrun")
    if os.path.exists(out):
        shutil.rmtree(out)
    data = os.path.join(out, "data")
    os.makedirs(data)

    import torch
    from transformers import AutoTokenizer

    from moecache.common import HF_REPO
    from moecache.eval.trace_worker import phases_of
    from moecache.model.hooks import trace_sequence
    from moecache.model.load import GemmaEngine
    from moecache.sim.traces import append_index, load_index
    from moecache.vendor.grade import load_tests  # noqa: F401  (import check)

    tok = AutoTokenizer.from_pretrained(HF_REPO, local_files_only=True)
    open_id, close_id = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
    gguf = find_gguf()
    qids = a.qids.split(",")
    splits = dict(train=qids[:3], dev=qids[3:4], eval=qids[4:])
    log = {}

    # ------------------------------------------------------------------ Phase 1: traces with all optional fields
    eng = GemmaEngine(gguf, ["cuda:0"], layout="stream")
    t0 = time.time()
    for sp, qs in splits.items():
        tdir = os.path.join(data, "traces", sp)
        os.makedirs(tdir, exist_ok=True)
        for q in qs:
            g = json.load(open(os.path.join(a.report, "gen", f"{q}.json"), encoding="utf-8"))
            ve = json.load(open(os.path.join(a.report, "grade", f"{q}.json"), encoding="utf-8"))["verdict"]
            p_ids = tok(g["prompt"], add_special_tokens=False)["input_ids"]
            o_ids = tok(g["thinking"] + g["answer"], add_special_tokens=False)["input_ids"][:600]
            P, T = len(p_ids), len(o_ids)
            ft = np.arange(0, T, 4 if sp == "train" else 1)
            r = trace_sequence(
                eng, p_ids + o_ids, mm_dtype=torch.float16, top_m=32, decode_from=P, feat_tokens=ft, teacher_top=64
            )
            np.savez_compressed(
                os.path.join(tdir, f"{q}__s0.npz"),
                prompt_len=P,
                input_ids=np.array(p_ids + o_ids, np.int32),
                gen_ids=np.array(o_ids, np.int32),
                topk=r["topk"],
                top_idx=r["top_idx"],
                top_logit=r["top_logit"],
                phases=np.frombuffer(phases_of(o_ids, open_id, close_id).encode(), np.uint8),
                feat=r["feat"],
                feat_tokens=ft.astype(np.int32),
                k=29,
                trace_dtype=r["dtype"],
                teacher_ids=r["teacher_ids"],
                teacher_lp=r["teacher_lp"],
                teacher_tail=r["teacher_tail"],
            )
            append_index(
                tdir,
                dict(
                    problem_id=q,
                    sample=0,
                    difficulty=g["difficulty"],
                    verdict=ve,
                    file=f"{q}__s0.npz",
                    split=sp,
                    tokens=T,
                ),
            )
    log["trace_seconds"] = round(time.time() - t0, 1)
    tr, dv, ev = (load_index(os.path.join(data, "traces", s)) for s in ("train", "dev", "eval"))

    # ------------------------------------------------------------------ Phase 2: predictor, ProbBelady
    from moecache.predict.train_predictor import gate2, train

    net = train(tr, dv, epochs=2, per_trace=32, batch=256, device="cuda:0")
    torch.save(dict(state=net.state_dict(), cfg=net.cfg, c=8), os.path.join(data, "predictor.pt"))
    log["gate2"] = {
        k: dict(rate=round(v["miss_rate"], 4), transfers=v["transfers"]) for k, v in gate2(net, ev, "cuda:0").items()
    }

    # ------------------------------------------------------------------ Phase 3: sensitivity (one rule, one layer)
    from moecache.routing.allocate_kl import lagrangian_allocate, layer_weights_from_allocation
    from moecache.routing.calibrated_sub import sensitivity_curves

    _, _, dm, kl = sensitivity_curves(eng, dv, "smoe", [dict(alpha=0.3)], max_tokens=120, layers=[3, 12])
    ch = lagrangian_allocate(dm, kl, eps=1.0)
    log["phase3"] = dict(
        dmiss=dm.tolist(),
        kl=kl.tolist(),
        choice=ch[0].tolist(),
        weights=layer_weights_from_allocation(dm, kl, ch[0]).tolist(),
    )

    # ------------------------------------------------------------------ Phase 4: router training, real gradients
    from moecache.train.train_router import Config, run

    torch.cuda.reset_peak_memory_stats()
    cfg = Config(
        steps=a.steps,
        accumulate=1,
        window=a.window,
        rounds=1,
        warmup=1,
        dev_traces=1,
        refit_traces=2,
        refit_epochs=1,
        train=os.path.join(data, "traces", "train"),
        dev=os.path.join(data, "traces", "dev"),
        predictor=os.path.join(data, "predictor.pt"),
        out=os.path.join(out, "router"),
        deadline_h=0.5,
    )
    before = [p.detach().clone() for r in eng.routers for p in (r.proj.weight, r.scale, r.per_expert_scale)]
    run(cfg, engine=eng, device="cuda:0")
    after = [p.detach() for r in eng.routers for p in (r.proj.weight, r.scale, r.per_expert_scale)]
    changed = sum(int(not torch.equal(x, y)) for x, y in zip(before, after))
    log["phase4"] = dict(
        params_changed=changed,
        of=len(after),
        peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        metrics=json.load(open(os.path.join(out, "router", "metrics.json"))),
    )
    del eng
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ Phase 5: generation with routing override (CPU)
    if not a.skip_cpu_gen:
        from moecache.common import sample_seed
        from moecache.eval.generate import GenConfig, build_prompt, generate_batch, load_tokenizer
        from moecache.eval.harness import Problems, grade
        from moecache.predict.train_predictor import load_predictor

        eng2 = GemmaEngine(gguf, ["cpu"], layout="resident")
        pred, _ = load_predictor(os.path.join(data, "predictor.pt"), "cpu")
        p = Problems()
        tk = load_tokenizer()
        out_eval = os.path.join(data, "eval")
        write_json(os.path.join(out_eval, "problems.json"), {q: "x" for q in qids[:2]})
        for cname, kw in (
            ("original", dict()),
            ("smoe", dict(rule="smoe", theta=dict(alpha=0.3), policy="prob_belady")),
        ):
            cfg_g = GenConfig(name=cname, think_budget=a.think, answer_tokens=a.answer, batch=2, mm_dtype="fp32", **kw)
            os.makedirs(os.path.join(out_eval, cname), exist_ok=True)
            items = []
            for q in qids[:2]:
                r = p.row(q)
                items.append(
                    dict(
                        qid=q,
                        sample=0,
                        seed=sample_seed(q, 0),
                        prompt_ids=tk(build_prompt(tk, r), add_special_tokens=False)["input_ids"],
                    )
                )
            t0 = time.time()
            res = generate_batch(eng2, tk, items, cfg_g, predictor=pred)
            secs = time.time() - t0
            from moecache.eval.generate import _save

            for r in res:
                _save(os.path.join(out_eval, cname), r)
                gr = grade(p, r["problem_id"], r["answer"], timeout=2.0)
                write_json(os.path.join(out_eval, cname, f"{r['problem_id']}__s{r['sample']}.grade.json"), gr)
            log[f"phase5_{cname}"] = dict(
                seconds=round(secs, 1),
                lengths=[len(r["gen_ids"]) for r in res],
                misses=[int(r["misses"].sum()) for r in res],
                think=[r["think_len"] for r in res],
                text=res[0]["answer"][:60] + " | " + res[0]["thinking"][:60],
            )
        from moecache.eval import report

        sys.argv = ["report", out_eval, "--baseline", "original", "--ours", "smoe"]
        report.main()
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
