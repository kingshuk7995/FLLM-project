"""Run the multi-device `resident` engine for a few tokens: the Kaggle layout, on two devices that exist locally.

python tools/dryrun_generate.py --devices cpu,cuda:0 --think 8 --answer 4
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", default="cpu,cuda:0")
    ap.add_argument("--qids", default="1873_D,1899_A")
    ap.add_argument("--think", type=int, default=8)
    ap.add_argument("--answer", type=int, default=4)
    a = ap.parse_args()
    import torch

    from moecache.common import find_gguf, sample_seed
    from moecache.eval.generate import GenConfig, build_prompt, generate_batch, load_tokenizer
    from moecache.eval.harness import Problems
    from moecache.model.load import GemmaEngine

    eng = GemmaEngine(find_gguf(), a.devices.split(","), layout="resident")
    print("layer devices:", {str(d) for d in eng.layer_dev}, flush=True)
    p, tk = Problems(), load_tokenizer()
    items = [
        dict(
            qid=q,
            sample=0,
            seed=sample_seed(q, 0),
            prompt_ids=tk(build_prompt(tk, p.row(q)), add_special_tokens=False)["input_ids"],
        )
        for q in a.qids.split(",")
    ]
    from moecache.predict.predictor import Predictor

    pred = Predictor().eval().to(eng.devices[-1])  # untrained: only exercises the online predictor path
    cfg = GenConfig(
        name="smoe",
        rule="smoe",
        theta=dict(alpha=0.3),
        policy="prob_belady",
        think_budget=a.think,
        answer_tokens=a.answer,
        batch=2,
        mm_dtype="fp32",
    )
    t0 = time.time()
    res = generate_batch(eng, tk, items, cfg, predictor=pred)
    print(
        {
            r["problem_id"]: dict(tokens=len(r["gen_ids"]), misses=int(r["misses"].sum()), routes=r["routes"].shape)
            for r in res
        },
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    if torch.cuda.is_available():
        print("peak GPU GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)


if __name__ == "__main__":
    main()
