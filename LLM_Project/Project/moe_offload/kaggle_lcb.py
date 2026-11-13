"""LiveCodeBench x Gemma 4 26B-A4B (QAT Q4_0) on Kaggle (2x T4): score + FIFO expert-slot misses per question.

Phases, all driven by a wall-clock budget so the run finishes inside Kaggle's 12 h limit:
  0. setup     restore results from a previous version's output (if attached), download model + tokenizer,
               start Ollama, register the GGUF
  1. generate  Ollama, PARALLEL questions at a time, thinking on, two requests per question (thinking until
               <channel|> or THINKING_BUDGET tokens -> wrap-up line + <channel|> -> answer <= ANSWER_TOKENS);
               finished answers are graded on the private tests by CPU workers in the background
  2. trace     Ollama is stopped; one worker per GPU replays each prompt+answer through the model once
               (teacher forced) and records every token's top-8 experts in all 30 layers; FIFO over
               K_SLOTS slots per layer -> misses per (token, layer) + full-resolution heatmap PNG
  3. report    report.html, results.csv, summary.json in RUN_DIR
"""

from __future__ import annotations

import contextlib
import csv
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

HF_REPO = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"  # tokenizer + chat template + config
GGUF_REPO, GGUF_FILE = "google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "gemma-4-26B_q4_0-it.gguf"
MODEL = "gemma4-26b-qat-q4_0"
WRAP_UP = (
    "\n\nI have reached my thinking budget, so I will stop here and write the final solution with the best "
    "approach found so far."
)
LCB_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
FMT_STARTER = (
    "### Format: You will use the following starter code to write the solution to the problem and enclose "
    "your code within delimiters.\n```python\n{starter}\n```\n\n"
)
FMT_STDIN = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
    "```python\n# YOUR CODE HERE\n```\n\n"
)

DEFAULTS = dict(
    RUN_DIR="/kaggle/working/lcb_results",
    WORK="/tmp/lcb",
    K_SLOTS=29,
    THINKING_BUDGET=3072,
    ANSWER_TOKENS=1536,
    NUM_CTX=8192,
    PARALLEL=8,
    TEMPERATURE=1.0,
    TOP_K=64,
    TOP_P=0.95,
    SEED=0,
    LIMIT=0,
    GEN_UNTIL_H=8.5,
    TRACE_UNTIL_H=11.2,
    FINISH_BY_H=11.6,
    GRADE_WORKERS=2,
    GRADE_TIMEOUT=6.0,
    TRACE_MM="fp16",
)


class Run:
    def __init__(self, cfg, t0):
        self.c = {**DEFAULTS, **cfg}
        self.t0 = t0
        self.out = self.c["RUN_DIR"]
        for sub in ("gen", "trace", "grade", "heatmaps"):
            os.makedirs(os.path.join(self.out, sub), exist_ok=True)
        os.makedirs(self.c["WORK"], exist_ok=True)
        self.ollama = None

    # ------------------------------------------------------------------ utils
    def h(self):
        return (time.time() - self.t0) / 3600

    def log(self, *a):
        print(f"[{self.h():5.2f} h]", *a, flush=True)

    def path(self, sub, q, ext="json"):
        return os.path.join(self.out, sub, f"{q}.{ext}")

    # ------------------------------------------------------------------ 0. setup
    def restore_previous(self):
        n = 0
        for prev in glob.glob("/kaggle/input/**/lcb_results", recursive=True):
            if os.path.abspath(prev) == os.path.abspath(self.out):
                continue
            for sub in ("gen", "trace", "grade", "heatmaps"):
                for f in glob.glob(os.path.join(prev, sub, "*")):
                    dst = os.path.join(self.out, sub, os.path.basename(f))
                    if not os.path.exists(dst):
                        shutil.copy2(f, dst)
                        n += 1
        if n:
            self.log(f"restored {n} files from a previous version's output")

    def download(self):
        from huggingface_hub import hf_hub_download, snapshot_download

        snapshot_download(HF_REPO, allow_patterns=["*.json", "*.jinja"])
        blob = self.find_blob()
        if blob:
            self.log("model already registered in Ollama")
            return None
        t = time.time()
        p = hf_hub_download(GGUF_REPO, GGUF_FILE, local_dir=os.path.join(self.c["WORK"], "gguf"))
        self.log(f"downloaded GGUF ({os.path.getsize(p) / 2**30:.1f} GB) in {time.time() - t:.0f}s")
        return p

    def ollama_env(self):
        return dict(
            os.environ,
            OLLAMA_HOST="127.0.0.1:11434",
            OLLAMA_MODELS=os.path.join(self.c["WORK"], "ollama"),
            OLLAMA_NUM_PARALLEL=str(self.c["PARALLEL"]),
            OLLAMA_KEEP_ALIVE="-1",
            OLLAMA_FLASH_ATTENTION="0",  # Gemma 4's 512-wide heads: no FA kernel on T4
            OLLAMA_MAX_LOADED_MODELS="1",
        )

    def ollama_up(self):
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=3).read()
            return True
        except Exception:
            return False

    def start_ollama(self):
        if self.ollama_up():
            return
        self.ollama = subprocess.Popen(
            ["ollama", "serve"],
            env=self.ollama_env(),
            start_new_session=True,
            stdout=open(os.path.join(self.c["WORK"], "ollama.log"), "a"),
            stderr=subprocess.STDOUT,
        )
        for _ in range(120):
            if self.ollama_up():
                return
            time.sleep(1)
        raise RuntimeError("ollama serve did not start; see " + os.path.join(self.c["WORK"], "ollama.log"))

    def stop_ollama(self):
        if self.ollama is not None:
            try:
                os.killpg(self.ollama.pid, signal.SIGTERM)
                self.ollama.wait(timeout=60)
            except Exception:
                with contextlib.suppress(Exception):
                    os.killpg(self.ollama.pid, signal.SIGKILL)
            self.ollama = None
        subprocess.run(["pkill", "-f", "ollama"], check=False)
        time.sleep(5)

    def find_blob(self):
        blobs = glob.glob(os.path.join(self.c["WORK"], "ollama", "blobs", "sha256-*"))
        blobs = [b for b in blobs if os.path.getsize(b) > 10 * 2**30]
        return max(blobs, key=os.path.getsize) if blobs else None

    def register_model(self, gguf):
        if gguf is None:
            return self.find_blob()
        mf = os.path.join(self.c["WORK"], "Modelfile")
        open(mf, "w").write(f'FROM {gguf}\nTEMPLATE """{{{{ .Prompt }}}}"""\nPARAMETER num_ctx {self.c["NUM_CTX"]}\n')
        t = time.time()
        subprocess.run(
            ["ollama", "create", MODEL, "-f", mf], env=self.ollama_env(), check=True, stdout=subprocess.DEVNULL
        )
        blob = self.find_blob()
        os.remove(gguf)  # Ollama's blob is the same file: keep one copy on disk
        self.log(f"registered model in Ollama in {time.time() - t:.0f}s; tracer will read {blob}")
        return blob

    # ------------------------------------------------------------------ 1. generate (+ background grading)
    def api(self, prompt, **opts):
        stop = opts.pop("stop", None)
        body = dict(model=MODEL, prompt=prompt, raw=True, stream=False, options=opts)
        if stop:
            body["options"]["stop"] = stop
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        return json.loads(urllib.request.urlopen(req, timeout=7200).read())

    def generate_one(self, row, seed):
        c = self.c
        q = f"### Question:\n{row['question_content']}\n\n"
        starter = (row.get("starter_code") or "").strip()
        q += FMT_STARTER.format(starter=starter) if starter else FMT_STDIN
        q += "### Answer: (use the provided format with backticks)\n\n"
        msgs = [{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": q}]
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=False)
        common = dict(temperature=c["TEMPERATURE"], top_k=c["TOP_K"], top_p=c["TOP_P"], seed=seed, num_ctx=c["NUM_CTX"])
        t0 = time.time()
        a = self.api(prompt, num_predict=c["THINKING_BUDGET"], stop=["<channel|>"], **common)
        think, budget_hit = a["response"], False
        if think.startswith("<|channel>"):
            if a.get("done_reason") == "length":
                budget_hit, think = True, think + WRAP_UP
            think += "<channel|>"
            b = self.api(prompt + think, num_predict=c["ANSWER_TOKENS"], **common)
            answer, done_b = b["response"], b.get("done_reason")
            ntok, secs = a["eval_count"] + b["eval_count"], (a["eval_duration"] + b["eval_duration"]) / 1e9
        else:  # model skipped the thinking channel
            answer, done_b, think = think, a.get("done_reason"), ""
            ntok, secs = a["eval_count"], a["eval_duration"] / 1e9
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
            eval_tokens=ntok,
            eval_seconds=secs,
            wall_seconds=time.time() - t0,
        )

    def grade_worker(self):
        from grade import grade_answer

        while True:
            item = self.grade_q.get()
            if item is None:
                return
            i, q = item
            try:
                g = json.load(open(self.path("gen", q), encoding="utf-8"))
                res = grade_answer(g["answer"], self.ds[i], timeout=self.c["GRADE_TIMEOUT"], which="private")
                json.dump(res, open(self.path("grade", q), "w", encoding="utf-8"))
            except Exception as ex:
                print(f"[grade] {q} failed: {ex}", flush=True)

    def generate_phase(self):
        import queue

        c = self.c
        self.grade_q = queue.Queue()
        self.graders = [threading.Thread(target=self.grade_worker, daemon=True) for _ in range(c["GRADE_WORKERS"])]
        for t in self.graders:
            t.start()
        for i in self.order:
            q = self.qid[i]
            if os.path.exists(self.path("gen", q)) and not os.path.exists(self.path("grade", q)):
                self.grade_q.put((i, q))
        todo = [i for i in self.order if not os.path.exists(self.path("gen", self.qid[i]))]
        self.log(f"generation: {len(todo)} questions to do, {len(self.order) - len(todo)} already done")
        if not todo:
            return
        self.start_ollama()
        it = iter(todo)
        done_n, tok_n, t_start, last = 0, 0, time.time(), time.time()

        def job(i):
            for attempt in range(3):
                try:
                    return self.generate_one(self.ds[i], seed=c["SEED"] * 100003 + i)
                except Exception as ex:
                    self.log(f"{self.qid[i]}: generation error ({ex}); retry {attempt + 1}")
                    time.sleep(15)
                    self.start_ollama()
            return None

        with ThreadPoolExecutor(c["PARALLEL"]) as ex:
            futs = {}
            while True:
                while len(futs) < c["PARALLEL"] and self.h() < c["GEN_UNTIL_H"]:
                    i = next(it, None)
                    if i is None:
                        break
                    futs[ex.submit(job, i)] = i
                if not futs:
                    break
                fin, _ = wait(list(futs), return_when=FIRST_COMPLETED)
                for f in fin:
                    i = futs.pop(f)
                    g = f.result()
                    if g is None:
                        continue
                    json.dump(g, open(self.path("gen", g["question_id"]), "w", encoding="utf-8"))
                    self.grade_q.put((i, g["question_id"]))
                    done_n += 1
                    tok_n += g["eval_tokens"]
                if time.time() - last > 600:
                    last = time.time()
                    rate = done_n / max(time.time() - t_start, 1) * 3600
                    left = len(todo) - done_n
                    self.log(
                        f"generated {done_n}/{len(todo)} this session, {tok_n / (time.time() - t_start):.0f} tok/s,"
                        f" {rate:.0f} questions/h -> {left / max(rate, 1e-9):.1f} h left for all"
                    )
        self.log(f"generation phase over: {done_n} new answers, {tok_n} tokens")

    # ------------------------------------------------------------------ 2. trace
    def trace_phase(self, gguf):
        import torch

        self.stop_ollama()
        todo = [
            self.qid[i]
            for i in self.order
            if os.path.exists(self.path("gen", self.qid[i]))
            and not os.path.exists(self.path("trace", self.qid[i], "npz"))
        ]
        self.log(f"trace phase: {len(todo)} answers to trace")
        if not todo or gguf is None:
            return
        n = max(1, torch.cuda.device_count())
        deadline = self.t0 + self.c["TRACE_UNTIL_H"] * 3600
        procs = []
        for d in range(n):
            part = todo[d::n]
            if part:
                procs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            os.path.join(HERE, "kg_trace_worker.py"),
                            self.out,
                            gguf,
                            f"cuda:{d}",
                            str(deadline),
                            str(self.c["K_SLOTS"]),
                            self.c["TRACE_MM"],
                        ]
                        + part
                    )
                )
        for p in procs:
            p.wait()
        self.log(f"trace phase over: {len(glob.glob(os.path.join(self.out, 'trace', '*.npz')))} traced in total")

    # ------------------------------------------------------------------ 3. report
    def finish(self):
        for _ in self.graders:
            self.grade_q.put(None)
        limit = self.t0 + self.c["FINISH_BY_H"] * 3600
        for t in self.graders:
            t.join(timeout=max(1, limit - time.time()))
        json.dump(
            dict(
                thinking_budget=self.c["THINKING_BUDGET"],
                answer_tokens=self.c["ANSWER_TOKENS"],
                temperature=self.c["TEMPERATURE"],
                top_k=self.c["TOP_K"],
                top_p=self.c["TOP_P"],
                n_questions=len(self.order),
                k=self.c["K_SLOTS"],
                engine="ollama on Kaggle 2x T4",
            ),
            open(os.path.join(self.out, "suite.json"), "w"),
            indent=1,
        )
        import numpy as np

        rows = []
        for i in self.order:
            q = self.qid[i]
            if not os.path.exists(self.path("gen", q)):
                continue
            g = json.load(open(self.path("gen", q), encoding="utf-8"))
            r = (
                json.load(open(self.path("grade", q), encoding="utf-8"))
                if os.path.exists(self.path("grade", q))
                else None
            )
            row = dict(
                question_id=q,
                title=g["title"],
                difficulty=g["difficulty"],
                platform=g["platform"],
                verdict=r["verdict"] if r else "",
                private_passed=r["private"]["passed"] if r else "",
                private_total=r["private"]["total"] if r else "",
                generated_tokens=g["eval_tokens"],
                budget_hit=g["budget_hit"],
                answer_truncated=g["answer_truncated"],
            )
            tp = self.path("trace", q, "npz")
            if os.path.exists(tp):
                z = np.load(tp)
                m = z["fifo_decode"].astype(np.int64)
                T, L = m.shape
                ph = bytes(z["phases"]).decode()
                th = np.array([c == "T" for c in ph])
                row.update(
                    traced_tokens=T,
                    fifo_misses=int(m.sum()),
                    fifo_misses_per_token=round(m.sum() / max(T, 1), 3),
                    fifo_miss_rate=round(m.sum() / max(T * L * 8, 1), 5),
                    prefill_misses=int(z["fifo_prefill"].sum()),
                    thinking_misses_per_token=round(m[th].sum() / max(th.sum(), 1), 3),
                    answer_misses_per_token=round(m[~th].sum() / max((~th).sum(), 1), 3),
                )
            rows.append(row)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(self.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        graded = [r for r in rows if r["verdict"]]
        traced = [r for r in rows if "fifo_misses" in r]
        summ = dict(
            questions=len(self.order),
            generated=len(rows),
            graded=len(graded),
            traced=len(traced),
            pass_at_1=round(sum(r["verdict"] == "AC" for r in graded) / max(len(graded), 1), 4),
            fifo_miss_rate=round(
                sum(r["fifo_misses"] for r in traced) / max(sum(r["traced_tokens"] for r in traced) * 30 * 8, 1), 5
            ),
            by_difficulty={
                d: dict(n=len(x), pass_at_1=round(sum(r["verdict"] == "AC" for r in x) / max(len(x), 1), 4))
                for d in ("easy", "medium", "hard")
                for x in [[r for r in graded if r["difficulty"] == d]]
            },
            hours=round(self.h(), 2),
        )
        json.dump(summ, open(os.path.join(self.out, "summary.json"), "w"), indent=1)
        try:
            import suite_report

            suite_report.main(self.out)
        except Exception as ex:
            self.log(f"report failed: {ex}")
        self.log("SUMMARY " + json.dumps(summ))
        if summ["traced"] < summ["questions"]:
            self.log(
                "Not finished in this session. Add this version's output as an input of the notebook "
                "(Add Input -> Notebook Output) and Save Version again: the run resumes where it stopped."
            )

    # ------------------------------------------------------------------ main
    def main(self):
        import numpy as np
        from datasets import load_dataset
        from transformers import AutoTokenizer

        self.restore_previous()
        self.ds = load_dataset("drproduck/livecodebench-v6", split="train")
        self.qid = self.ds["question_id"]
        order = np.random.default_rng(self.c["SEED"]).permutation(len(self.ds)).tolist()
        self.order = order[: self.c["LIMIT"]] if self.c["LIMIT"] else order
        gguf_dl = self.download()
        self.tok = AutoTokenizer.from_pretrained(HF_REPO)
        self.start_ollama()
        blob = self.register_model(gguf_dl)
        self.generate_phase()
        self.trace_phase(blob)
        self.finish()


def main(cfg=None, t0=None):
    Run(cfg or {}, t0 or time.time()).main()