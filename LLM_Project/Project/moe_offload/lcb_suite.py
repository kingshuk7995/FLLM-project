"""Whole-LiveCodeBench run: score + FIFO expert-slot misses for every question.

Pipeline, in batches of --batch questions (resumable: finished files are skipped):
  1. generate   Ollama (llama.cpp) on the same QAT Q4_0 GGUF, --parallel questions at a time, thinking on.
                Two requests per question: think until <channel|> or --thinking-budget tokens; if the budget
                runs out a wrap-up line + <channel|> is appended; then the final answer (<= --answer-tokens).
  2. trace      a subprocess loads the offloaded PyTorch engine and runs one teacher-forced, chunked forward
                over prompt + output, recording every token's top-8 experts in all 30 layers.
  3. simulate   FIFO over k GPU slots per layer (k = what fits the 8 GB budget in the offloaded engine),
                same SlotBook code as the live cache -> misses per (token, layer); full-res heatmap PNG.
  4. grade      the last ```python block of the answer on the private test cases.
  5. report     results/<run>/report.html is rebuilt after every batch.

  python lcb_suite.py --run lcb_all_fifo                 # all 1055 questions
  python lcb_suite.py --run quick --limit 6              # first 6 of the shuffled order
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_experiment import lcb_messages

PY = sys.executable
OLLAMA_EXE = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")
MODEL = "gemma4-26b-qat-q4_0"
WRAP_UP = (
    "\n\nI have reached my thinking budget, so I will stop here and write the final solution with the best "
    "approach found so far."
)


# ollama
class Ollama:
    def __init__(self, host, parallel):
        self.host, self.parallel = host, parallel
        self.proc = None

    def _get(self, path, timeout=3):
        return urllib.request.urlopen(f"http://{self.host}{path}", timeout=timeout).read()

    def up(self):
        try:
            self._get("/api/version")
            return True
        except Exception:
            return False

    def ensure(self, log_path):
        """Start a private `ollama serve` with the settings this GPU needs, unless one is already listening."""
        if self.up():
            return
        env = dict(
            os.environ,
            OLLAMA_HOST=self.host,
            OLLAMA_FLASH_ATTENTION="0",  # FA kernel fails on this GPU
            LLAMA_ARG_FIT_TARGET="1536",  # leave 1.5 GB VRAM free (WDDM needs headroom)
            GGML_CUDA_NO_PINNED="1",  # Windows caps page-locked memory at ~8 GB
            OLLAMA_NUM_PARALLEL=str(self.parallel),
            OLLAMA_KEEP_ALIVE="120m",
        )
        self.proc = subprocess.Popen(
            [OLLAMA_EXE, "serve"], env=env, stdout=open(log_path, "a"), stderr=subprocess.STDOUT
        )
        for _ in range(60):
            if self.up():
                return
            time.sleep(1)
        raise RuntimeError("ollama serve did not come up")

    def generate(self, prompt, **opts):
        stop = opts.pop("stop", None)
        body = dict(model=MODEL, prompt=prompt, raw=True, stream=False, options=opts)
        if stop:
            body["options"]["stop"] = stop
        req = urllib.request.Request(
            f"http://{self.host}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        return json.loads(urllib.request.urlopen(req, timeout=7200).read())

    def unload(self):
        try:
            req = urllib.request.Request(
                f"http://{self.host}/api/generate",
                json.dumps(dict(model=MODEL, keep_alive=0)).encode(),
                {"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=120).read()
            time.sleep(3)
        except Exception as ex:
            print("[suite] unload failed:", ex)


def generate_one(ol: Ollama, tok, row, args, seed):
    prompt = tok.apply_chat_template(
        lcb_messages(row), add_generation_prompt=True, enable_thinking=True, tokenize=False
    )
    # use_mmap: Ollama disables mmap on Windows+CUDA by default, which commits ~20 GB of private memory for the
    # CPU-side experts and nearly exhausted this machine's commit limit; mmap serves them from the file cache.
    common = dict(
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=seed, num_ctx=args.num_ctx, use_mmap=True
    )
    t0 = time.time()
    a = ol.generate(prompt, num_predict=args.thinking_budget, stop=["<channel|>"], **common)
    think = a["response"]
    budget_hit = False
    if think.startswith("<|channel>"):
        if a.get("done_reason") == "length":
            budget_hit = True
            think = think + WRAP_UP
        think = think + "<channel|>"
        b = ol.generate(prompt + think, num_predict=args.answer_tokens, **common)
        answer, done_b = b["response"], b.get("done_reason")
        eval_tokens = a["eval_count"] + b["eval_count"]
        eval_s = (a["eval_duration"] + b["eval_duration"]) / 1e9
    else:  # model skipped the thinking channel
        answer, done_b = think, a.get("done_reason")
        think = ""
        eval_tokens, eval_s = a["eval_count"], a["eval_duration"] / 1e9
    return dict(
        question_id=row["question_id"],
        title=row["question_title"],
        difficulty=row["difficulty"],
        platform=row["platform"],
        prompt=prompt,
        thinking=think,
        answer=answer,
        budget_hit=budget_hit,
        answer_truncated=(done_b == "length"),
        seed=seed,
        eval_tokens=eval_tokens,
        eval_seconds=eval_s,
        wall_seconds=time.time() - t0,
    )


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="lcb_all_fifo")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions of the shuffled order")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--host", default="127.0.0.1:11435")
    ap.add_argument("--thinking-budget", type=int, default=3072)
    ap.add_argument("--answer-tokens", type=int, default=1536)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grade-timeout", type=float, default=6.0)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    from grade import grade_answer

    out = os.path.join(args.out, args.run)
    for sub in ("gen", "trace", "grade", "heatmaps"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    ds = load_dataset("drproduck/livecodebench-v6", split="train")
    order = np.random.default_rng(args.seed).permutation(len(ds)).tolist()  # representative partial results
    if args.limit:
        order = order[: args.limit]
    tok = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it-qat-q4_0-unquantized")
    cfg = vars(args) | dict(
        model="google/gemma-4-26B-A4B-it-qat-q4_0-gguf", engine="ollama (llama.cpp)", n_questions=len(order)
    )
    json.dump(cfg, open(os.path.join(out, "suite.json"), "w"), indent=1)
    ol = Ollama(args.host, args.parallel)
    t_start = time.time()

    def qid_of(i):
        return ds[i]["question_id"]

    for b0 in range(0, len(order), args.batch):
        batch = order[b0 : b0 + args.batch]
        # 1) generation ------------------------------------------------------------------------------------
        todo = [i for i in batch if not os.path.exists(os.path.join(out, "gen", f"{qid_of(i)}.json"))]
        if todo:
            ol.ensure(os.path.join(out, "ollama_serve.log"))
            t0 = time.time()

            def job(i):
                row = ds[i]
                for attempt in range(3):
                    try:
                        g = generate_one(ol, tok, row, args, seed=args.seed * 100003 + i)
                        break
                    except Exception as ex:  # server restarted / connection dropped
                        print(f"[suite] {row['question_id']}: generation failed ({ex}); retrying", flush=True)
                        time.sleep(10)
                        ol.ensure(os.path.join(out, "ollama_serve.log"))
                else:
                    return None
                json.dump(g, open(os.path.join(out, "gen", f"{row['question_id']}.json"), "w", encoding="utf-8"))
                return g

            with ThreadPoolExecutor(args.parallel) as ex:
                gs = [g for g in ex.map(job, todo) if g is not None]
            ntok = sum(g["eval_tokens"] for g in gs)
            print(
                f"[suite] batch {b0 // args.batch + 1}: generated {len(gs)} answers, {ntok} tokens in "
                f"{time.time() - t0:.0f}s ({ntok / (time.time() - t0):.1f} tok/s); "
                f"budget hit {sum(g['budget_hit'] for g in gs)}",
                flush=True,
            )
        # 2+3) routing trace + FIFO (subprocess: frees GPU + pinned memory afterwards) -----------------------
        need = [
            qid_of(i)
            for i in batch
            if not os.path.exists(os.path.join(out, "trace", f"{qid_of(i)}.npz"))
            and os.path.exists(os.path.join(out, "gen", f"{qid_of(i)}.json"))
        ]
        if need:
            ol.unload()
            t0 = time.time()
            r = subprocess.run([PY, os.path.join(HERE, "route_worker.py"), out] + need, check=False)
            if r.returncode != 0:
                print("[suite] route_worker failed; will retry these questions on the next start", flush=True)
            print(f"[suite]   traced {len(need)} in {time.time() - t0:.0f}s", flush=True)
        # 4) grading -----------------------------------------------------------------------------------------
        for i in batch:
            q = qid_of(i)
            gp = os.path.join(out, "grade", f"{q}.json")
            if os.path.exists(gp) or not os.path.exists(os.path.join(out, "gen", f"{q}.json")):
                continue
            g = json.load(open(os.path.join(out, "gen", f"{q}.json"), encoding="utf-8"))
            res = grade_answer(g["answer"], ds[i], timeout=args.grade_timeout, which="private")
            json.dump(res, open(gp, "w", encoding="utf-8"))
        # 5) report ------------------------------------------------------------------------------------------
        subprocess.run([PY, os.path.join(HERE, "suite_report.py"), out], check=False)
        done = len([f for f in os.listdir(os.path.join(out, "grade"))])
        el = time.time() - t_start
        print(f"[suite] {done}/{len(order)} questions done, {el / 3600:.2f} h elapsed", flush=True)
    print("[suite] finished ->", os.path.join(out, "report.html"))


if __name__ == "__main__":
    main()