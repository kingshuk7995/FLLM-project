"""Live demo: Gemma 4 26B-A4B on an 8 GB GPU with a real expert cache, original vs trained routers.

    python demo_live/server.py                 # then open http://127.0.0.1:8765
    python demo_live/server.py --selftest 48   # generate 48 tokens with each router set and print the misses

The model runs in the project's offloading engine (moe_offload/): attention, dense FFN and embeddings stay on the
GPU, all 3,840 routed experts stay in CPU RAM, and every MoE layer keeps k expert slots on the GPU (k = 29 on an
8 GB card). When the router picks an expert that is not in a slot, it is copied host -> GPU on a CUDA stream: a
real miss, counted per token and per layer, with real step times. "Original" and "ours" share all weights except
the 30 routers (projection, scale, per-expert scale); switching swaps those 90 tensors in place.

The trained routers are read from the patched GGUF registered with Ollama for the final evaluation (the largest
blob in ../moecache-local/ollama/blobs), or from a router.pt (--ours). Every generation is saved to
demo_live/runs/<time>_<model>.json (summary, per-token timing and misses, text) and appended to runs/summary.csv.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import glob
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import psutil
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, "moe_offload"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import DynamicCache

from engine import _sample
from expert_cache import ExpertSlotCache, OffloadedExperts, make_policy
from gguf_reader import GGUFFile
from loader import OffloadedGemma4
from run_experiment import FMT_STARTER, FMT_STDIN, LCB_SYSTEM

GB = 1024**3
RUNS = os.path.join(HERE, "runs")
ROUTER_TENSORS = (
    ("proj.weight", "blk.{}.ffn_gate_inp.weight"),
    ("scale", "blk.{}.ffn_gate_inp.scale"),
    ("per_expert_scale", "blk.{}.ffn_down_exps.scale"),
)
MODELS = {"original": "Original routers", "ours": "Ours (trained routers)"}
STOP_IDS = (1, 106, 50)  # <eos>, <turn|>, <|tool_response>
CSV_FIELDS = (
    "id", "time", "model", "policy", "k", "prompt_hash", "prompt_tokens", "generated_tokens", "think_tokens",
    "answer_tokens", "prefill_s", "decode_s", "tok_per_s", "ms_per_token", "ms_per_token_p50", "misses_per_token",
    "miss_rate", "hit_rate", "decode_misses", "prefill_misses", "gb_copied", "gpu_used_peak_gb", "torch_alloc_gb",
    "proc_ram_peak_gb", "sys_ram_peak_gb", "stopped_by",
)  # fmt: skip


# ------------------------------------------------------------------------------------------------ routers
def router_params(om):
    return [
        {"proj.weight": l.router.proj.weight, "scale": l.router.scale, "per_expert_scale": l.router.per_expert_scale}
        for l in om.model.model.layers
    ]


def read_routers(path, om):
    """The 30 trained routers as tensors shaped like the engine's, from a patched GGUF or a router.pt."""
    params = router_params(om)
    if path.endswith(".pt"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        src = [{k: sd[k].float().numpy() for k, _ in ROUTER_TENSORS} for sd in ck["routers"]]
    else:
        g = GGUFFile(path)
        src = [
            {k: np.frombuffer(np.asarray(g.raw(n.format(l))).tobytes(), "<f4") for k, n in ROUTER_TENSORS}
            for l in range(len(params))
        ]
    return [
        {k: torch.from_numpy(np.array(s[k], np.float32)).to(p[k].device, p[k].dtype).view(p[k].shape) for k in p}
        for s, p in zip(src, params)
    ]


def default_ours():
    pt = os.path.join(PROJECT, "moe-cache", "kaggle", "data", "router", "ours", "router.pt")
    if os.path.exists(pt):
        return pt
    blobs = glob.glob(os.path.join(os.path.dirname(PROJECT), "moecache-local", "ollama", "blobs", "sha256-*"))
    return max(blobs, key=os.path.getsize) if blobs else None


# ------------------------------------------------------------------------------------------------ stats
class Sampler(threading.Thread):
    """Memory and GPU readings twice a second; peaks are tracked between reset_peaks() calls."""

    def __init__(self):
        super().__init__(daemon=True)
        self.proc = psutil.Process()
        self.latest, self.peak = {}, {}
        self.lock = threading.Lock()
        self.gpu_name = torch.cuda.get_device_name(0)
        self._util, self._util_t = None, 0.0

    def read(self):
        free, total = torch.cuda.mem_get_info()
        vm = psutil.virtual_memory()
        if time.time() - self._util_t > 1.0:  # GPU utilisation from nvidia-smi, at most once a second
            self._util_t = time.time()
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2, check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )  # fmt: skip
                self._util = float(out.stdout.split()[0])
            except Exception:
                self._util = None
        return dict(
            gpu_used_gb=(total - free) / GB,
            gpu_total_gb=total / GB,
            torch_alloc_gb=torch.cuda.memory_allocated() / GB,
            torch_reserved_gb=torch.cuda.memory_reserved() / GB,
            proc_ram_gb=self.proc.memory_info().rss / GB,
            sys_ram_gb=(vm.total - vm.available) / GB,
            sys_ram_total_gb=vm.total / GB,
            gpu_util=self._util,
            cpu_percent=psutil.cpu_percent(),
        )

    def run(self):
        while True:
            try:
                s = self.read()
                with self.lock:
                    self.latest = s
                    for k in ("gpu_used_gb", "proc_ram_gb", "sys_ram_gb", "torch_alloc_gb"):
                        self.peak[k] = max(self.peak.get(k, 0.0), s[k])
            except Exception as ex:  # a failed reading must not stop the sampler
                print("[demo] stats reading failed:", ex)
            time.sleep(0.5)

    def reset_peaks(self):
        with self.lock:
            self.peak = dict(self.latest)

    def snapshot(self):
        with self.lock:
            return dict(self.latest), dict(self.peak)


# ------------------------------------------------------------------------------------------------ demo state
class Demo:
    def __init__(self, args):
        self.args = args
        self.state, self.error, self.log = "loading", None, []
        self.om, self.routers, self.active = None, {}, None
        self.busy = threading.Lock()
        self.stop = threading.Event()
        self.sampler = None
        self.info = {}

    # ---- loading
    def load(self):
        a = self.args

        class Tee(io.TextIOBase):
            def write(s, text):
                sys.__stdout__.write(text)
                for line in text.splitlines():
                    if line.strip():
                        self.log.append(line)
                return len(text)

        try:
            with contextlib.redirect_stdout(Tee()):
                print(f"[demo] loading Gemma 4 26B-A4B with k={a.k} expert slots per layer ...")
                om = OffloadedGemma4(k=a.k, policy="lru", vram_budget_gb=a.vram_budget_gb, reserve_gb=a.reserve_gb)
                self.om = om
                self.k_max = om.k
                self.warm_page_cache()
                self.routers["original"] = [{k: v.detach().clone() for k, v in p.items()} for p in router_params(om)]
                ours = a.ours or default_ours()
                if not ours or not os.path.exists(ours):
                    raise FileNotFoundError("trained routers not found: pass --ours <patched GGUF or router.pt>")
                print(f"[demo] trained routers from {ours}")
                self.routers["ours"] = read_routers(ours, om)
                same = all(
                    torch.equal(self.routers["original"][l][k], self.routers["ours"][l][k])
                    for l in range(om.n_layers)
                    for k in self.routers["ours"][l]
                )
                if same:
                    raise ValueError(f"{ours} holds the original routers, not trained ones")
                self.active = "original"
                self.sampler = Sampler()
                self.sampler.start()
                time.sleep(0.6)
                # one short unsaved generation with each router set: the first forward passes after loading are
                # slower (kernel set-up), so without this the first measured run would be penalised
                t0 = time.time()
                for name in ("original", "ours"):
                    warm = dict(model=name, prompt="Print hello world in Python.", raw=True, max_new_tokens=24,
                                thinking_budget=24, save=False)  # fmt: skip
                    self.generate(warm, lambda ev: None)
                print(f"[demo] warm-up generation done ({time.time() - t0:.0f}s)")
                self.info = dict(
                    gpu=self.sampler.gpu_name,
                    k=om.k,
                    k_max=self.k_max,
                    n_layers=om.n_layers,
                    n_experts=om.n_experts,
                    top_k=om.top_k,
                    expert_mib=om.expert_bytes / 2**20,
                    slot_gb=om.k * om.n_layers * om.expert_bytes / GB,
                    dense_gpu_gb=om.dense_bytes / GB,
                    pinned_layers=om.n_pinned,
                    ours_source=os.path.basename(ours),
                    load_seconds=round(om.load_seconds),
                )
                print("[demo] ready")
            self.state = "ready"
        except Exception as ex:  # shown on the page
            self.state, self.error = "error", f"{type(ex).__name__}: {ex}"
            print("[demo] load failed:", self.error)

    def warm_page_cache(self):
        """Read the unpinned expert layers once, so they sit in the OS file cache before the first run. Otherwise
        the first generation pays for cold disk reads and the comparison depends on which model runs first."""
        om = self.om
        layer_bytes = om.expert_bytes * om.n_experts
        pageable = [i for i in range(om.n_layers) if i not in om.pinned_layers]
        t0 = time.time()
        with open(om.expert_file, "rb", buffering=0) as f:
            for i in pageable:
                f.seek(i * layer_bytes)
                left = layer_bytes
                while left > 0:
                    left -= len(f.read(min(left, 64 << 20)))
        print(f"[demo] {len(pageable)} unpinned expert layers read into the OS file cache ({time.time() - t0:.0f}s)")

    # ---- configuration
    def use_routers(self, name):
        if self.active != name:
            for p, src in zip(router_params(self.om), self.routers[name]):
                for k in p:
                    p[k].copy_(src[k])
            self.active = name

    def set_k(self, k):
        om = self.om
        k = int(min(max(k, om.top_k), self.k_max))
        if k == om.k:
            return
        act_fn = om.expert_modules[0].act_fn
        for layer in om.model.model.layers:
            layer.experts = nn.Identity()
        om.caches, om.expert_modules = [], []
        gc.collect()
        torch.cuda.empty_cache()
        for i, layer in enumerate(om.model.model.layers):
            cache = ExpertSlotCache(
                i, k, om.sources[i], make_policy(om.policy_name), om.device, om.copy_stream, om.recorder
            )
            mod = OffloadedExperts(cache, om.cfg.hidden_size, om.inter, act_fn, om.layout)
            layer.experts = mod
            om.caches.append(cache)
            om.expert_modules.append(mod)
        om.k = k
        torch.cuda.synchronize()

    # ---- generation
    def prompt_ids(self, text, raw, starter):
        tok = self.om.tokenizer
        if raw:
            msgs = [{"role": "user", "content": text}]
        else:  # the LiveCodeBench prompt used in every evaluation of this project
            q = f"### Question:\n{text.strip()}\n\n"
            q += FMT_STARTER.format(starter=starter.strip()) if starter.strip() else FMT_STDIN
            q += "### Answer: (use the provided format with backticks)\n\n"
            msgs = [{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": q}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    @torch.inference_mode()
    def generate(self, req, emit):
        om, tok, rec = self.om, self.om.tokenizer, self.om.recorder
        model_name = req.get("model", "original")
        policy = req.get("policy", "lru")
        if model_name not in MODELS or policy not in ("lru", "fifo"):
            raise ValueError("unknown model or policy")
        self.set_k(int(req.get("k", om.k)))
        self.use_routers(model_name)
        om.set_policy(policy)
        om.set_oracle(None)
        prompt = req.get("prompt", "")
        ids = self.prompt_ids(prompt, bool(req.get("raw")), req.get("starter", ""))
        max_new = int(req.get("max_new_tokens", 2048))
        budget = int(req.get("thinking_budget", 1024)) or None
        temperature, seed = float(req.get("temperature", 1.0)), int(req.get("seed", 0))
        think_open = tok.convert_tokens_to_ids("<|channel>")
        think_close = tok.convert_tokens_to_ids("<channel|>")
        close_ids = tok.encode(
            "\n\nI have reached my thinking budget, so I will stop here and write the final solution "
            "with the best approach found so far.",
            add_special_tokens=False,
        ) + [think_close]

        self.stop.clear()
        self.sampler.reset_peaks()
        torch.cuda.reset_peak_memory_stats()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}_{model_name}_{policy}_k{om.k}"
        prompt_hash = hashlib.sha1(json.dumps([ids], separators=(",", ":")).encode()).hexdigest()[:10]
        emit(dict(type="start", id=run_id, model=model_name, policy=policy, k=om.k, prompt_tokens=len(ids),
                  prompt_hash=prompt_hash))  # fmt: skip

        # ---- prefill: all prompt tokens at once; their experts stream through the slots
        om.reset_caches()
        cache = DynamicCache(config=om.cfg)
        gen = torch.Generator(device=om.device)
        gen.manual_seed(seed)
        torch.cuda.synchronize()
        t0 = time.time()
        rec.phase = "prefill"
        out = om.model(input_ids=torch.tensor([ids], device=om.device), past_key_values=cache, use_cache=True,
                       logits_to_keep=1)  # fmt: skip
        logits = out.logits[0, -1]
        torch.cuda.synchronize()
        t_prefill = time.time() - t0
        prefill_misses = int(sum(rec.prefill_misses))
        emit(dict(type="prefill", seconds=t_prefill, misses=prefill_misses, accesses=int(sum(rec.prefill_accesses))))

        # ---- decode: one token per step, every top-8 expert must be in a slot
        tokens, phases, ms, layer_misses = [], [], [], []
        in_think, n_think, inject, budget_hit_at, stopped_by = False, 0, [], None, "max_new_tokens"
        think_ids, answer_ids, sent = [], [], {"think": "", "answer": ""}
        for _ in range(max_new):
            if self.stop.is_set():
                stopped_by = "user"
                break
            if inject:
                nxt = inject.pop(0)
            else:
                nxt = _sample(logits, gen, temperature, 64, 0.95)
                if in_think and budget is not None and n_think >= budget and nxt != think_close:
                    budget_hit_at = len(tokens)
                    inject = list(close_ids)
                    nxt = inject.pop(0)
            phase = "think" if (in_think or nxt == think_open) else "answer"
            if nxt == think_open:
                in_think = True
            elif nxt == think_close:
                in_think = False
            elif in_think:
                n_think += 1
            tokens.append(nxt)
            phases.append(phase)
            (think_ids if phase == "think" else answer_ids).append(nxt)
            if nxt in STOP_IDS:
                stopped_by = "eos"
                break
            ts = time.time()
            rec.begin_decode_step(len(tokens) - 1)
            out = om.model(input_ids=torch.tensor([[nxt]], device=om.device), past_key_values=cache, use_cache=True)
            logits = out.logits[0, -1]
            torch.cuda.synchronize()
            dt = (time.time() - ts) * 1000
            per_layer = list(rec.decode_misses[-1])
            ms.append(dt)
            layer_misses.append(per_layer)
            # streamed text: decode the whole phase and send what is new (handles multi-token characters)
            if phase == "think":
                text = tok.decode([t for t in think_ids if t not in (think_open, think_close)])
                text = text[len("thought") :].lstrip("\n") if text.startswith("thought") else text
            else:
                text = tok.decode(answer_ids, skip_special_tokens=True)
            delta = text.removeprefix(sent[phase])
            if not text.startswith(sent[phase]):
                emit(dict(type="reset_text", phase=phase))
            sent[phase] = text
            snap, _ = self.sampler.snapshot()
            emit(dict(type="token", i=len(tokens) - 1, phase=phase, text=delta, ms=dt, misses=sum(per_layer),
                      layers=per_layer, stats=snap))  # fmt: skip
        torch.cuda.synchronize()
        t_total = time.time() - t0
        del cache

        # ---- summary and saved record
        lm = np.array(layer_misses, dtype=np.int32).reshape(-1, om.n_layers)
        msa = np.array(ms, dtype=np.float64)
        T = len(msa)
        ph = np.array(phases[:T])
        decode_misses = int(lm.sum())
        _, peak = self.sampler.snapshot()

        def per_tok(mask):
            return float(lm[mask].sum() / max(mask.sum(), 1))

        summary = dict(
            id=run_id,
            time=stamp,
            model=model_name,
            model_label=MODELS[model_name],
            policy=policy,
            k=om.k,
            gpu=self.sampler.gpu_name,
            prompt_hash=prompt_hash,
            prompt_tokens=len(ids),
            generated_tokens=len(tokens),
            think_tokens=int(sum(p == "think" for p in phases)),
            answer_tokens=int(sum(p == "answer" for p in phases)),
            thinking_budget=budget,
            budget_hit_at=budget_hit_at,
            temperature=temperature,
            seed=seed,
            prefill_s=round(t_prefill, 3),
            decode_s=round(float(msa.sum() / 1000), 3),
            total_s=round(t_total, 3),
            tok_per_s=round(T / max(msa.sum() / 1000, 1e-9), 3),
            ms_per_token=round(float(msa.mean()) if T else 0.0, 2),
            ms_per_token_p50=round(float(np.median(msa)) if T else 0.0, 2),
            ms_per_token_p90=round(float(np.percentile(msa, 90)) if T else 0.0, 2),
            decode_misses=decode_misses,
            prefill_misses=prefill_misses,
            misses_per_token=round(decode_misses / max(T, 1), 3),
            misses_per_token_think=round(per_tok(ph == "think"), 3),
            misses_per_token_answer=round(per_tok(ph == "answer"), 3),
            miss_rate=round(decode_misses / max(T * om.n_layers * om.top_k, 1), 5),
            hit_rate=round(1 - decode_misses / max(T * om.n_layers * om.top_k, 1), 5),
            copies=int(rec.copy_count),
            gb_copied=round(rec.copy_bytes / 1e9, 3),
            gb_copied_decode=round(decode_misses * om.expert_bytes / 1e9, 3),
            misses_per_token_by_layer=[round(float(x), 3) for x in lm.mean(0)] if T else [],
            gpu_used_peak_gb=round(peak.get("gpu_used_gb", 0.0), 3),
            torch_alloc_gb=round(torch.cuda.max_memory_allocated() / GB, 3),
            proc_ram_peak_gb=round(peak.get("proc_ram_gb", 0.0), 3),
            sys_ram_peak_gb=round(peak.get("sys_ram_gb", 0.0), 3),
            expert_slot_gb=round(om.k * om.n_layers * om.expert_bytes / GB, 3),
            stopped_by=stopped_by,
        )
        think_text = tok.decode([t for t in think_ids if t not in (think_open, think_close)])
        record = dict(
            summary=summary,
            prompt=prompt,
            prompt_mode="raw" if req.get("raw") else "livecodebench",
            thinking=think_text[len("thought") :].lstrip("\n") if think_text.startswith("thought") else think_text,
            answer=tok.decode(answer_ids, skip_special_tokens=True),
            tokens=[int(t) for t in tokens],
            phases="".join("T" if p == "think" else "A" for p in phases),
            ms_per_token=[round(x, 2) for x in ms],
            misses_per_token=lm.sum(1).tolist(),
            misses_by_layer=lm.tolist(),
        )
        if req.get("save", True):
            os.makedirs(RUNS, exist_ok=True)
            with open(os.path.join(RUNS, run_id + ".json"), "w", encoding="utf-8") as f:
                json.dump(record, f)
            new = not os.path.exists(os.path.join(RUNS, "summary.csv"))
            with open(os.path.join(RUNS, "summary.csv"), "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(summary)
        emit(dict(type="done", summary=summary))
        return summary


def list_runs():
    out = []
    for p in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            s = r["summary"]
            s["prompt_preview"] = r.get("prompt", "")[:120]
            out.append(s)
        except Exception as ex:  # a damaged file is skipped, not fatal
            print(f"[demo] skipping {os.path.basename(p)}: {ex}")
    return out


# ------------------------------------------------------------------------------------------------ http
def make_handler(demo):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(os.path.join(HERE, "index.html"), "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                snap = demo.sampler.snapshot()[0] if demo.sampler else {}
                busy = demo.busy.locked()
                self._json(dict(state="busy" if busy else demo.state, error=demo.error, log=demo.log[-12:],
                                info=demo.info, stats=snap, models=MODELS))  # fmt: skip
            elif path == "/api/runs":
                self._json(list_runs())
            elif path == "/api/run":
                rid = self.path.split("id=", 1)[-1]
                p = os.path.join(RUNS, os.path.basename(rid) + ".json")
                if not os.path.exists(p):
                    return self._json({"error": "not found"}, 404)
                with open(p, encoding="utf-8") as f:
                    self._json(json.load(f))
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = self.path.split("?")[0]
            if path == "/api/stop":
                demo.stop.set()
                return self._json({"ok": True})
            if path != "/api/generate":
                return self._json({"error": "not found"}, 404)
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if demo.state != "ready":
                return self._json({"error": f"model is {demo.state}"}, 409)
            if not demo.busy.acquire(blocking=False):
                return self._json({"error": "a generation is already running"}, 409)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def emit(ev):
                    try:
                        self.wfile.write((json.dumps(ev) + "\n").encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        demo.stop.set()  # the page was closed: stop generating

                try:
                    demo.generate(req, emit)
                except Exception as ex:
                    emit(dict(type="error", error=f"{type(ex).__name__}: {ex}"))
            finally:
                demo.busy.release()

    return H


def selftest(demo, n):
    prompt = (
        "Given an array of integers nums and an integer target, return the indices of the two numbers that add "
        "up to target. Each input has exactly one solution, and you may not use the same element twice."
    )
    for name in ("original", "ours", "original"):  # the repeat shows whether run order matters
        s = demo.generate(
            dict(model=name, prompt=prompt, max_new_tokens=n, thinking_budget=n, seed=0, temperature=1.0),
            lambda ev: None,
        )
        print(
            f"[selftest] {name:8s} {s['generated_tokens']} tok  {s['tok_per_s']:.2f} tok/s  "
            f"{s['ms_per_token']:.1f} ms/tok  {s['misses_per_token']:.1f} misses/tok  "
            f"hit rate {s['hit_rate']:.3f}  GPU {s['gpu_used_peak_gb']:.2f} GB  RAM {s['proc_ram_peak_gb']:.2f} GB"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--k", type=int, default=29, help="expert slots per layer (29 = the 8 GB budget of the report)")
    ap.add_argument("--vram-budget-gb", type=float, default=8.0)
    ap.add_argument("--reserve-gb", type=float, default=1.6)
    ap.add_argument("--ours", help="trained routers: patched GGUF or router.pt (default: the Ollama blob)")
    ap.add_argument("--selftest", type=int, metavar="N", help="generate N tokens with each router set and exit")
    a = ap.parse_args()
    demo = Demo(a)
    if a.selftest:
        demo.load()
        if demo.state != "ready":
            sys.exit(1)
        selftest(demo, a.selftest)
        return
    threading.Thread(target=demo.load, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(demo))
    print(f"[demo] open http://{a.host}:{a.port}  (the model loads in the background)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
