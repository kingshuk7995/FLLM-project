"""Phase 1 teacher-forced tracing on the stream engine, one process per GPU.

python -m moecache.eval.trace_worker <data_dir> <split> <gguf> <device> <deadline_unix>
                                     [--stride N] [--teacher] [--limit N] [--rank R --world W]
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import time

import numpy as np
import torch

from ..common import HF_REPO, K_SLOTS, THINK_CLOSE, THINK_OPEN, read_json
from ..model.hooks import trace_sequence
from ..model.load import GemmaEngine
from ..sim.traces import append_index


def phases_of(ids, open_id, close_id):
    ph, state = [], "A"
    for t in ids:
        if t == open_id:
            state = "T"
        ph.append(state)
        if t == close_id:
            state = "A"
    return "".join(ph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("split")
    ap.add_argument("gguf")
    ap.add_argument("device")
    ap.add_argument("deadline", type=float)
    ap.add_argument("--stride", type=int, default=1, help="store features every N decode tokens")
    ap.add_argument("--teacher", action="store_true", help="store top-64 teacher distributions (train/dev)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--keep-logits", type=int, default=32)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HF_REPO, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")
    open_id, close_id = tok.convert_tokens_to_ids(THINK_OPEN), tok.convert_tokens_to_ids(THINK_CLOSE)
    gen = os.path.join(a.data_dir, "gen", a.split)
    trace_dir = os.path.join(a.data_dir, "traces", a.split)
    os.makedirs(trace_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(gen, "*.json")))
    random.Random(0).shuffle(files)  # same order on every worker
    files = files[: a.limit] if a.limit else files
    files = [f for i, f in enumerate(files) if i % a.world == a.rank]
    eng = GemmaEngine(a.gguf, [a.device], layout="stream")
    for f in files:
        if time.time() > a.deadline:
            print(f"[trace {a.device}] deadline reached", flush=True)
            break
        name = os.path.basename(f)[:-5]
        dst = os.path.join(trace_dir, f"{name}.npz")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        try:
            g = read_json(f)
            p_ids = tok(g["prompt"], add_special_tokens=False)["input_ids"]
            o_ids = tok(g["thinking"] + g["answer"], add_special_tokens=False)["input_ids"]
            P, T = len(p_ids), len(o_ids)
            feat_tokens = np.arange(0, T, a.stride)
            out = trace_sequence(
                eng,
                p_ids + o_ids,
                mm_dtype=torch.float16,
                top_m=a.keep_logits,
                decode_from=P,
                feat_tokens=feat_tokens,
                teacher_top=64 if a.teacher else 0,
            )
            arrays = dict(
                prompt_len=P,
                input_ids=np.array(p_ids + o_ids, np.int32),
                gen_ids=np.array(o_ids, np.int32),
                topk=out["topk"],
                top_idx=out["top_idx"],
                top_logit=out["top_logit"],
                phases=np.frombuffer(phases_of(o_ids, open_id, close_id).encode(), np.uint8),
                feat=out["feat"],
                feat_tokens=feat_tokens.astype(np.int32),
                k=K_SLOTS,
                trace_dtype=out["dtype"],
            )
            for k in ("teacher_ids", "teacher_lp", "teacher_tail"):
                if k in out:
                    arrays[k] = out[k]
            tmp = dst + ".tmp.npz"
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, dst)
            grade_path = os.path.join(a.data_dir, "grade", a.split, f"{name}.json")
            verdict = read_json(grade_path)["verdict"] if os.path.exists(grade_path) else ""
            append_index(
                trace_dir,
                dict(
                    problem_id=g["question_id"],
                    sample=g.get("sample", 0),
                    difficulty=g["difficulty"],
                    verdict=verdict,
                    file=f"{name}.npz",
                    split=a.split,
                    tokens=T,
                ),
            )
            print(
                f"[trace {a.device}] {name}: {P}+{T} tok ({out['dtype']}), {time.time() - t0:.0f}s, "
                f"{os.path.getsize(dst) / 2**20:.1f} MB",
                flush=True,
            )
        except Exception as ex:  # one bad problem must not stop the run
            print(f"[trace {a.device}] {name}: FAILED {type(ex).__name__}: {ex}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
