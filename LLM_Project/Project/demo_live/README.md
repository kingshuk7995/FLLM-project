# Live demo: real expert-cache misses, original vs trained routers

A local web page that runs Gemma 4 26B-A4B (QAT Q4_0) on an 8 GB GPU, streams the thinking and the answer token
by token, and measures what the report only simulated: **real** expert misses (host → GPU copies), real time per
token, and GPU/RAM use. A dropdown switches between the original routers and ours (the trained routers).

```bash
python demo_live/server.py          # open http://127.0.0.1:8765 ; the model loads in about 30 s
```

Needs the project's ML environment (PyTorch with CUDA, transformers with Gemma 4, psutil), the GGUF in the Hugging
Face cache, and the trained routers: by default the patched GGUF that the final evaluation registered with Ollama
(largest blob in `../moecache-local/ollama/blobs`), or `--ours path/to/router.pt` (from `python checkpoints.py fetch
--only routers`: `moe-cache/kaggle/data/router/ours/router.pt`). `--selftest 200` generates 200 tokens with each
router set and prints the numbers without starting the page.

## What runs

The project's own offloading engine ([moe_offload/](../moe_offload/)), not llama.cpp: llama.cpp/Ollama computes
offloaded experts on the CPU and never copies them to the GPU, so there is no expert cache whose misses it could
count, and the trained routers would not change its speed. Here:

* attention, dense FFN, norms and embeddings stay on the GPU; all 3,840 routed experts stay in CPU RAM;
* each of the 30 MoE layers keeps **k = 29** expert slots on the GPU (2.71 GB), as in the report;
* every top-8 expert that is not in a slot is copied host → GPU (3.19 MiB) on a CUDA stream before it is used:
  that copy is one **miss**, counted per token and per layer;
* "original" and "ours" share every weight except the 30 routers (projection, scale, per-expert scale); switching
  copies those 90 tensors in place, so both runs use exactly the same memory.

Eviction is LRU (or FIFO); the cache starts empty for every run. The unpinned expert layers are read into the OS
file cache at start-up, so the first run is not penalised by cold disk reads.

## What it shows

* **Live:** tokens/s, ms per token, misses per token and cache hit rate, GB copied, GPU memory (whole device, as in
  Task Manager's "Dedicated GPU memory"), process RAM (working set) and system RAM, GPU utilisation; charts of
  misses and time per token, with the last saved run of the other router set on the same question dashed.
* **Before vs after:** pick an original and an ours run; the page shows the ratio of misses per token, the speed-up,
  hit rates, MB copied per token, peak GPU memory and RAM, the two runs' curves over the generation, and misses per
  token for each layer.

Compare **per-token** numbers: the two runs generate different text of different lengths. On an easy question
both solve it, so quality is the same and the difference is speed and copies. GPU memory is the same by design
(the cache size is the fixed budget); a smaller k can be set to show how the trained routers hold up with less VRAM.

## Measured on an RTX 5050 Laptop GPU (8 GB)

The page's built-in example (LeetCode "Two Sum"), LRU, k = 29, thinking budget 512, seed 0; both runs solved it.
These are the two runs saved in `runs/`:

| | Original routers | Ours | |
|---|---|---|---|
| Expert misses per token | 75.3 | 27.7 | 2.7× fewer |
| Cache hit rate | 68.6% | 88.4% | |
| Decode speed | 8.29 tok/s (121 ms/token) | 10.23 tok/s (98 ms/token) | 1.23× faster |
| Prompt prefill | 8.0 s | 3.1 s | 2.6× faster |
| Whole answer (761 / 755 tokens) | 101 s | 78 s | |
| Copied host → GPU | 202.6 GB | 78.8 GB | |
| Peak GPU memory | 6.74 GB | 6.74 GB | same budget |

The miss counts are deterministic for a given seed (a repeated original run gives exactly the same count). The
speed-up is smaller than the miss reduction because about 85 ms of each token is compute that does not depend on
the cache; every miss costs roughly 0.45 ms here.

## Saved results

Every run is written to `demo_live/runs/<time>_<model>_<eviction>_k<k>.json`:

| Key | Contents |
|---|---|
| `summary` | tokens (thinking / answer), prefill and decode time, tok/s, ms/token (mean, p50, p90), misses per token (overall, thinking, answer, per layer), hit rate, GB copied, peak GPU memory, peak torch allocation, peak process and system RAM |
| `ms_per_token`, `misses_per_token`, `misses_by_layer` | per generated token: wall time of its forward pass, and its misses in each of the 30 layers |
| `prompt`, `thinking`, `answer`, `tokens`, `phases` | the text and token ids (`T` = thinking, `A` = answer) |

`runs/summary.csv` gets one row per run.
