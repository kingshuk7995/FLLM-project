"""Phase 1 sampling with Ollama, as in the original pipeline: same GGUF, thinking on, budget forcing, and grading
in the background.

Writes data/gen/<split>/<qid>__s<k>.json and data/grade/<split>/<qid>__s<k>.json. Ollama can't change the router, so
this only produces samples of the unmodified model; the routing experiments of Phase 5 use eval/generate.py.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from ..common import (
    ANSWER_TOKENS,
    GGUF_FILE,
    GGUF_REPO,
    HF_REPO,
    TEMPERATURE,
    THINK_CLOSE,
    THINK_OPEN,
    THINKING_BUDGET,
    TOP_K,
    TOP_P,
    WRAP_UP,
    read_json,
    sample_seed,
)
from .generate import build_prompt
from .harness import Graders, Problems

MODEL = "gemma4-26b-qat-q4_0"


class Ollama:
    def __init__(self, work, parallel=8, num_ctx=8192):
        self.work, self.parallel, self.num_ctx, self.p = work, parallel, num_ctx, None

    def env(self):
        return dict(
            os.environ,
            OLLAMA_HOST="127.0.0.1:11434",
            OLLAMA_MODELS=os.path.join(self.work, "ollama"),
            OLLAMA_NUM_PARALLEL=str(self.parallel),
            OLLAMA_KEEP_ALIVE="-1",
            OLLAMA_FLASH_ATTENTION="0",
            OLLAMA_MAX_LOADED_MODELS="1",
        )

    def up(self):
        try:
            urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=3).read()
            return True
        except Exception:
            return False

    def start(self):
        if self.up():
            return
        os.makedirs(self.work, exist_ok=True)
        self.p = subprocess.Popen(
            ["ollama", "serve"],
            env=self.env(),
            start_new_session=True,
            stdout=open(os.path.join(self.work, "ollama.log"), "a"),
            stderr=subprocess.STDOUT,
        )
        for _ in range(120):
            if self.up():
                return
            time.sleep(1)
        raise RuntimeError("ollama serve did not start")

    def stop(self):
        if self.p is not None:
            try:
                os.killpg(self.p.pid, signal.SIGTERM)
                self.p.wait(timeout=60)
            except Exception:
                with contextlib.suppress(Exception):
                    os.killpg(self.p.pid, signal.SIGKILL)
            self.p = None
        subprocess.run(["pkill", "-f", "ollama"], check=False)
        time.sleep(5)

    def blob(self):
        blobs = [
            b
            for b in glob.glob(os.path.join(self.work, "ollama", "blobs", "sha256-*"))
            if os.path.getsize(b) > 10 * 2**30
        ]
        return max(blobs, key=os.path.getsize) if blobs else None

    def register(self):
        """Register the GGUF with Ollama. The tracer reads Ollama's blob too, so only one copy stays on disk."""
        from huggingface_hub import hf_hub_download, snapshot_download

        snapshot_download(HF_REPO, allow_patterns=["*.json", "*.jinja"])
        if self.blob():
            return self.blob()
        gguf = hf_hub_download(GGUF_REPO, GGUF_FILE, local_dir=os.path.join(self.work, "gguf"))
        self.start()
        mf = os.path.join(self.work, "Modelfile")
        open(mf, "w").write(f'FROM {gguf}\nTEMPLATE """{{{{ .Prompt }}}}"""\nPARAMETER num_ctx {self.num_ctx}\n')
        subprocess.run(["ollama", "create", MODEL, "-f", mf], env=self.env(), check=True, stdout=subprocess.DEVNULL)
        os.remove(gguf)
        return self.blob()

    def api(self, prompt, **opts):
        stop = opts.pop("stop", None)
        body = dict(model=MODEL, prompt=prompt, raw=True, stream=False, options=opts)
        if stop:
            body["options"]["stop"] = stop
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        return json.loads(urllib.request.urlopen(req, timeout=7200).read())


def generate_one(ol, tok, row, sample, cfg):
    seed = sample_seed(row["question_id"], sample)
    prompt = build_prompt(tok, row)
    common = dict(temperature=TEMPERATURE, top_k=TOP_K, top_p=TOP_P, seed=seed, num_ctx=ol.num_ctx)
    a = ol.api(prompt, num_predict=cfg.get("think", THINKING_BUDGET), stop=[THINK_CLOSE], **common)
    think, budget_hit = a["response"], False
    if think.startswith(THINK_OPEN):
        if a.get("done_reason") == "length":
            budget_hit, think = True, think + WRAP_UP
        think += THINK_CLOSE
        b = ol.api(prompt + think, num_predict=cfg.get("answer", ANSWER_TOKENS), **common)
        answer, done_b, ntok = b["response"], b.get("done_reason"), a["eval_count"] + b["eval_count"]
    else:
        answer, done_b, think, ntok = think, a.get("done_reason"), "", a["eval_count"]
    return dict(
        question_id=row["question_id"],
        sample=sample,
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
    )


def run(data_dir, split_rows, samples, deadline, tok, parallel=8, work="/tmp/lcb", log=print):
    """Generate and grade samples[split] samples for every row of split_rows. Resumable; returns the GGUF blob."""
    problems = Problems()
    graders = Graders(problems)
    ol = Ollama(work, parallel)
    ol.start()
    blob = ol.register()
    jobs = []
    for split, rows in split_rows.items():
        os.makedirs(os.path.join(data_dir, "gen", split), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "grade", split), exist_ok=True)
        for r in rows:
            for s in range(samples[split]):
                gp = os.path.join(data_dir, "gen", split, f"{r['question_id']}__s{s}.json")
                if not os.path.exists(gp):
                    jobs.append((split, r, s, gp))
                else:
                    _ensure_grade(data_dir, split, r["question_id"], s, gp, graders)
    log(f"generation: {len(jobs)} samples to do")
    it = iter(jobs)
    done, t0, toks, last = 0, time.time(), 0, time.time()
    with ThreadPoolExecutor(parallel) as ex:
        futs = {}
        while True:
            while len(futs) < parallel and time.time() < deadline:
                j = next(it, None)
                if j is None:
                    break
                futs[ex.submit(_gen_job, ol, tok, j)] = j
            if not futs:
                break
            fin, _ = wait(list(futs), return_when=FIRST_COMPLETED)
            for f in fin:
                j = futs.pop(f)
                g = f.result()
                if g is None:
                    continue
                split, r, s, gp = j
                _write(gp, g)
                _ensure_grade(data_dir, split, r["question_id"], s, gp, graders)
                done += 1
                toks += g["eval_tokens"]
            if time.time() - last > 600:
                last = time.time()
                log(f"generated {done}/{len(jobs)}; {toks / max(time.time() - t0, 1):.0f} tok/s")
    log(f"generation phase over: {done} new, {toks} tokens")
    ol.stop()
    graders.close()
    return blob


def _gen_job(ol, tok, j):
    _split, r, s, _gp = j
    for attempt in range(3):
        try:
            return generate_one(ol, tok, r, s, {})
        except Exception as ex:
            print(f"{r['question_id']}: generation error ({ex}); retry {attempt + 1}", flush=True)
            time.sleep(15)
            ol.start()
    return None


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _ensure_grade(data_dir, split, qid, s, gen_path, graders):
    gr = os.path.join(data_dir, "grade", split, f"{qid}__s{s}.json")
    if os.path.exists(gr):
        return
    g = read_json(gen_path)
    graders.submit(qid, g["answer"], lambda res: _write(gr, res))


def restore_report(report_dir, data_dir):
    """Copy the original report's 150 generations and grades in as eval sample s0, saving 150 Ollama runs."""
    os.makedirs(os.path.join(data_dir, "gen", "eval"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "grade", "eval"), exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(report_dir, "gen", "*.json")):
        q = os.path.basename(f)[:-5]
        dst = os.path.join(data_dir, "gen", "eval", f"{q}__s0.json")
        if os.path.exists(dst):
            continue
        g = read_json(f)
        g["sample"] = 0
        _write(dst, g)
        grp = os.path.join(report_dir, "grade", f"{q}.json")
        if os.path.exists(grp):
            shutil.copy2(grp, os.path.join(data_dir, "grade", "eval", f"{q}__s0.json"))
        n += 1
    return n
