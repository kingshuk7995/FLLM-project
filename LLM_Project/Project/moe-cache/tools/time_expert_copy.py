"""Time host -> GPU expert copies on this machine and what they cost per sample, in place of hardware timing.

    python tools/time_expert_copy.py [--results runs/<id>-ours-ollama/results.json] [--repeats 500]

One expert of Gemma 4 26B-A4B in the QAT Q4_0 GGUF is gate+up (2816 x 1408) plus down (704 x 2816) = 5,947,392
weights; Q4_0 stores 32 weights in 18 bytes, so 3,345,408 bytes. The copies use buffers of exactly that size
(contents do not matter for the timing), from pinned host memory, as an offloading runtime would.

Three measurements, all with CUDA events:
  single     copy one expert and wait for it: the cost when each miss is handled on its own
  batch      copy 8 experts back to back, then wait: one token-layer's worth of misses, per expert
  pageable   like single, but from ordinary (pageable) host memory, for reference

The measured times are then applied to the transfer counts of the final paired comparison (results.json of
tools/eval_ours_ollama.py): seconds of copying per sample and per generated token. This is copy time only: a real
runtime overlaps copies with compute and also pays kernel and scheduling costs, so it is an estimate of the transfer
part of decode time, not of end-to-end speed.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moecache.common import ROOT, make_run, write_json

HIDDEN, INTER = 2816, 704
EXPERT_BYTES = 3 * HIDDEN * INTER * 18 // 32  # Q4_0: blocks of 32 weights in 18 bytes
DEFAULT_RESULTS = os.path.join(ROOT, "runs", "20261110-142744-ours-ollama", "results.json")


def time_copies(torch, src, dst, repeats, group):
    """Mean milliseconds per expert, copying `group` experts back to back between synchronisations."""
    n = len(src)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(20):  # warm-up
        dst[i % n].copy_(src[i % n], non_blocking=True)
    torch.cuda.synchronize()
    total = 0.0
    for r in range(repeats):
        start.record()
        for j in range(group):
            k = (r * group + j) % n
            dst[k].copy_(src[k], non_blocking=True)
        end.record()
        end.synchronize()
        total += start.elapsed_time(end)
    return total / (repeats * group)


def gpu_info():
    q = "name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,driver_version"
    r = subprocess.run(
        ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True, check=False
    )
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=DEFAULT_RESULTS, help="results.json of the final paired comparison")
    ap.add_argument("--repeats", type=int, default=500)
    ap.add_argument("--pool", type=int, default=64, help="distinct experts cycled through (pinned host buffers)")
    a = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        sys.exit("no CUDA device")
    dev = torch.device("cuda:0")
    src = [torch.empty(EXPERT_BYTES, dtype=torch.uint8).pin_memory() for _ in range(a.pool)]
    for s in src:
        s.random_(0, 256)
    pageable = [s.clone() for s in src[:8]]
    dst = [torch.empty(EXPERT_BYTES, dtype=torch.uint8, device=dev) for _ in range(a.pool)]

    ms = dict(
        single=time_copies(torch, src, dst, a.repeats, 1),
        batch=time_copies(torch, src, dst, a.repeats // 4, 8),
        pageable=time_copies(torch, pageable, dst[:8], a.repeats // 4, 1),
    )
    info = gpu_info()  # read right after the copies, while the link is still at speed
    gbps = {k: EXPERT_BYTES / (v / 1e3) / 1e9 for k, v in ms.items()}
    print(f"GPU: {info}")
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"expert size: {EXPERT_BYTES:,} bytes ({EXPERT_BYTES / 2**20:.2f} MiB, Q4_0)")
    for k, v in ms.items():
        print(f"  {k:9s} {v * 1e3:8.1f} us per expert   {gbps[k]:6.2f} GB/s")

    with open(a.results, encoding="utf-8") as f:
        res = json.load(f)
    tokens = res["lengths_and_usage"]["tokens"]
    rows = []
    print(f"\ncopy time per sample, from the transfer counts of {os.path.relpath(a.results, ROOT)}:")
    print(
        f"  {'routers':9s} {'policy':12s} {'transfers':>10s} {'GB':>7s} {'s (single)':>11s} {'s (batch)':>10s}"
        f" {'ms/token (batch)':>17s}"
    )
    for t in res["transfers"]:
        n = t["transfers_per_sample"]
        row = dict(
            routers=t["routers"],
            policy=t["policy"],
            transfers_per_sample=n,
            gb_per_sample=n * EXPERT_BYTES / 1e9,
            s_single=n * ms["single"] / 1e3,
            s_batch=n * ms["batch"] / 1e3,
            ms_per_token_batch=n * ms["batch"] / tokens[t["routers"]],
        )
        rows.append(row)
        print(
            f"  {row['routers']:9s} {row['policy']:12s} {n:10,.0f} {row['gb_per_sample']:7.1f} "
            f"{row['s_single']:11.1f} {row['s_batch']:10.1f} {row['ms_per_token_batch']:17.2f}"
        )

    run = make_run("expert-copy", dict(vars(a), expert_bytes=EXPERT_BYTES))
    write_json(
        os.path.join(run, "results.json"),
        dict(
            gpu=info,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            expert_bytes=EXPERT_BYTES,
            us_per_expert={k: v * 1e3 for k, v in ms.items()},
            gb_per_s=gbps,
            tokens_per_sample=tokens,
            per_sample=rows,
        ),
    )
    print(f"\nwrote {run}")


if __name__ == "__main__":
    main()
