"""Real-model check on one GPU: does our engine reproduce the routing stored by the original Kaggle run?

python tools/dryrun_engine.py --qid 3033 --report ../moe_offload/kaggle/lcb_results [--device cuda:0]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--qid", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-tokens", type=int, default=0, help="trace only the first N tokens")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoTokenizer

    from moecache.common import HF_REPO, find_gguf
    from moecache.model.hooks import trace_sequence
    from moecache.model.load import GemmaEngine

    tok = AutoTokenizer.from_pretrained(HF_REPO, local_files_only=True)
    res = a.report
    qid = a.qid or min(os.listdir(os.path.join(res, "trace")))[:-4]
    g = json.load(open(os.path.join(res, "gen", f"{qid}.json"), encoding="utf-8"))
    z = np.load(os.path.join(res, "trace", f"{qid}.npz"))
    p_ids = tok(g["prompt"], add_special_tokens=False)["input_ids"]
    o_ids = tok(g["thinking"] + g["answer"], add_special_tokens=False)["input_ids"]
    ids = p_ids + o_ids
    if a.max_tokens:
        ids = ids[: a.max_tokens]
    assert len(p_ids) == int(z["prompt_len"]), "prompt length differs from the stored trace"
    assert o_ids == z["gen_ids"].tolist(), "tokenisation differs from the stored trace"

    eng = GemmaEngine(find_gguf(), [a.device], layout="stream")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = trace_sequence(
        eng,
        ids,
        mm_dtype=torch.float16,
        top_m=32,
        decode_from=len(p_ids),
        feat_tokens=np.arange(max(len(ids) - len(p_ids), 0)),
        teacher_top=64 if a.max_tokens else 0,
    )
    secs = time.time() - t0
    ref = z["topk"][: len(ids)]
    got = out["topk"]
    assert got.shape == ref.shape, (got.shape, ref.shape)
    same_set = np.sort(got, -1) == np.sort(ref, -1)
    identical_tokens = same_set.all(-1).mean()
    overlap = np.mean(
        [len(set(a_) & set(b_)) / 8 for a_, b_ in zip(got.reshape(-1, 8)[::37], ref.reshape(-1, 8)[::37])]
    )
    print(
        json.dumps(
            dict(
                qid=qid,
                tokens=len(ids),
                seconds=round(secs, 1),
                dtype=out["dtype"],
                event_identical_top8=round(float(identical_tokens), 4),
                expert_overlap=round(float(overlap), 4),
                peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                fields={k: v.shape for k, v in out.items() if hasattr(v, "shape")},
            ),
            default=str,
        )
    )


if __name__ == "__main__":
    main()
