"""Constants, seeding, run directories and small JSON helpers shared by every entry point."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model, dataset and generation settings of the original report. Everything else imports these.
HF_REPO = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
GGUF_REPO, GGUF_FILE = "google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "gemma-4-26B_q4_0-it.gguf"
LCB_DATASET = "drproduck/livecodebench-v6"
THINKING_BUDGET, ANSWER_TOKENS = 3072, 1536
TEMPERATURE, TOP_K, TOP_P = 1.0, 64, 0.95
K_SLOTS, N_LAYERS, N_EXPERTS, TOP_K_EXPERTS = 29, 30, 128, 8
TOTAL_SLOTS = K_SLOTS * N_LAYERS
HIDDEN, EXPERT_INTERMEDIATE = 2816, 704
BYTES_PER_EXPERT_Q4 = (285474816 + 142737408) // 128  # gate_up + down tensors in Q4_0, no bias
WRAP_UP = (
    "\n\nI have reached my thinking budget, so I will stop here and write the final solution with the best "
    "approach found so far."
)
THINK_OPEN, THINK_CLOSE = "<|channel>", "<channel|>"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sample_seed(problem_id: str, sample: int) -> int:
    """Seed for one (problem, sample) pair. Same value in every process and on every machine."""
    return int.from_bytes(hashlib.sha256(f"{problem_id}/{sample}".encode()).digest()[:4], "little")


def git_hash() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        )
    except Exception:
        return "unknown"


def make_run(name: str, config: dict, runs_dir: str | None = None) -> str:
    """Create runs/<run_id>/ with a run.json (config, git hash, command line) and return its path."""
    runs_dir = runs_dir or os.environ.get("MOECACHE_RUNS") or os.path.join(ROOT, "runs")
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    path = os.path.join(runs_dir, run_id)
    os.makedirs(path, exist_ok=True)
    meta = dict(run_id=run_id, argv=sys.argv, git=git_hash(), config=config, started=time.time())
    with open(os.path.join(path, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, default=str)
    return path


def write_json(path: str, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def find_gguf() -> str:
    """Find the GGUF: $MOECACHE_GGUF, then the HF cache or a Kaggle input, then download it."""
    p = os.environ.get("MOECACHE_GGUF")
    if p and os.path.exists(p):
        return p
    import glob

    roots = [os.environ.get("HF_HOME", ""), os.path.expanduser("~/.cache/huggingface"), "/kaggle/input", "/tmp/lcb"]
    for r in roots:
        if r:
            hits = glob.glob(os.path.join(r, "**", GGUF_FILE), recursive=True)
            if hits:
                return hits[0]
    from huggingface_hub import hf_hub_download

    return hf_hub_download(GGUF_REPO, GGUF_FILE)
