# Expert-offloading cache experiment (Gemma 4 26B-A4B-it, QAT Q4_0)

Runs Gemma 4 26B-A4B-it from the 4-bit QAT checkpoint (`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`) on
LiveCodeBench with thinking mode on, inside an 8 GB VRAM budget. Every routed expert lives in CPU memory.
Each MoE layer keeps **k** experts in fixed GPU slots. A replacement policy (FIFO, LRU or Belady) decides
which slot is reused when the router picks an expert that is not resident. The scripts count every miss
by layer, by token, by expert and by phase (thinking vs. answer).

## Layout on the GPU and the CPU

| Where | What |
| --- | --- |
| GPU, always | attention q/k/v/o and dense FFN (Q4_0, fused int4 `tinygemm` kernel); router, norms, layer scalars (bf16); embeddings and tied lm_head (Q6_K dequantised to bf16) |
| GPU, k slots per layer | one flat byte buffer per slot, shaped like one expert (3.19 MiB: Q4_0 values + fp16 scales) |
| CPU | all 30 × 128 routed experts. Pinned where Windows allows it (about 7 GB, 18 of 30 layers); the remaining layers come from a memmap and are bounced through a small pinned staging ring. All H2D copies are async on a separate CUDA stream. |

The MoE block (`layer.experts`) is replaced by `OffloadedExperts` in [expert_cache.py](expert_cache.py).
After the router picks the top 8 experts of a token:

* **hit**: the expert's slot is used as is (LRU moves it to the back of the queue)
* **miss**: the policy picks a victim among the resident experts that this token does not need. The new
  expert is copied into the victim's slot on the copy stream, and the hits are computed while that copy is
  in flight.

Policies:

* **FIFO**: evict the expert that was loaded earliest.
* **LRU**: evict the expert that was used least recently.
* **Belady**: evict the expert whose next use is farthest in the future. This needs the future, so it
  replays the tokens of a previous run and uses that run's recorded routing trace as the oracle.

Prefill routes all prompt tokens at once. The union of their experts streams through the slots one expert
at a time, and prefill misses are reported separately from decode misses.

## Why the simulator is exact

The cached weights are bit-exact copies, so the policy never changes the model's numbers. Expert outputs
are always combined in router order, and prefill accumulation is atomic-free, so a replay under another
policy reproduces the original routing with zero drift. As a result, one generation's routing trace is
valid for every policy and every k. [simulate.py](simulate.py) uses the same `SlotBook`/policy classes as
the live cache. `run_experiment.py` checks for every item that live counts equal simulated counts.

## Whole-benchmark run: score + FIFO misses for every question

`lcb_suite.py` covers all 1055 LiveCodeBench questions with the FIFO policy. It processes them in a fixed
random order, in batches of 24, and can resume where it stopped.

1. **generate**: Ollama (llama.cpp) runs the *same* QAT Q4_0 GGUF. Dense weights and attention stay on the
   GPU, the experts of ~24 layers stay in CPU RAM, and 3 questions run in parallel, for about 17–24 tok/s
   in total versus 7–8 tok/s in the offloaded PyTorch engine. Each question takes two requests: thinking
   until `<channel|>` or `--thinking-budget` (3072) tokens, then the answer (`--answer-tokens`, 1536). When
   the budget runs out, a wrap-up line and `<channel|>` are appended, so the model always reaches its final
   answer.
2. **trace**: `route_worker.py`, a subprocess started after Ollama unloads its model, runs one
   teacher-forced, chunked forward through the offloaded engine and records every token's top-8 experts in
   all 30 layers. It takes about 6–20 s per question, compared with minutes of token-by-token decoding.
3. **FIFO**: the trace is replayed through k = 29 slots per layer with the same `SlotBook` code as the live
   cache. Outputs are `trace/<qid>.npz` (misses per token × layer) and a full-resolution
   `heatmaps/<qid>.png`.
4. **grade**: the generated code runs on the **private** tests (`grade.py`).
5. **report**: `results/<run>/report.html` is rebuilt after every batch. It has a scoreboard by difficulty,
   an aggregate layer × position heatmap, per-layer miss rates, misses vs. output length, a filterable table
   of every question, and a layer × token heatmap for each question.

Checked against a live decode (abc383_a, 3,583 tokens):

* The trace pass gives FIFO decode misses within **+0.2%** of the live slot cache (342,458 vs. 341,821),
  with per-layer correlation 0.999 and the same prefill misses.
* Per token, 96% of the selected experts are identical. The differences are near-ties at rank 8, where
  batched and incremental arithmetic round differently.
* Totals and per-layer patterns are therefore exact to within a fraction of a percent. Single-token columns
  of a heatmap are approximate.

Setup notes for this machine. `lcb_suite.py` starts its own `ollama serve` on port 11435 with these
settings if none is running:

* Flash attention is off, because Gemma 4's 512-wide attention heads need more shared memory than this
  laptop GPU's flash-attention kernel allows.
* `LLAMA_ARG_FIT_TARGET=1536` leaves 1.5 GB of VRAM free.
* `GGML_CUDA_NO_PINNED=1` is set because Windows caps page-locked memory at about 8 GB.

```powershell
cd moe_offload
$env:HF_HUB_OFFLINE=1; $env:HF_DATASETS_OFFLINE=1
python lcb_suite.py --run lcb_all_fifo        # resumes if interrupted
```

## Scoring (LiveCodeBench pass@1)

[grade.py](grade.py) runs the code from each answer on the problem's test cases:

* **Decoding the tests.** `private_test_cases` is base64, then zlib, then a pickled `str` of JSON. The
  pickle is decoded by hand (it holds a single string), so downloaded data is never unpickled. All 25,492
  private tests in the dataset decode.
* **Which code is graded.** The last ```` ```python ```` block of the final answer, i.e. the text after
  the thinking channel. A run that hits `--max-new-tokens` while still thinking scores **no code**.
* **stdin problems** (AtCoder, Codeforces). The program's stripped output lines are compared with the
  expected ones, falling back to a `Decimal` comparison per token.
* **functional problems** (LeetCode). The grader calls `Solution().<func_name>(*json_args)` and compares
  the result with `==`, as LCB does.
* **Execution.** Each test runs in its own `python -I` subprocess, in a temp directory, with a 6 s
  timeout and LCB's standard-library import prelude. The solution runs in a thread with a large stack,
  because Windows' 1 MB main-thread stack would crash deep recursion that LCB's Linux runners allow.
  Grading stops early after 2 timeouts.
* **Score.** An item scores **AC** when every test passes (public + private, the LCB definition). The
  report also shows private and public pass counts and the first failing test.

There is **no sandbox**: model-written code runs as your user on this machine. `run_experiment.py`
grades each item right after generating it (use `--no-grade` to skip). For older runs, call
`python grade.py results/<run>`.

## Files

| File | Purpose |
| --- | --- |
| `gguf_reader.py` | minimal GGUF parser (header + memmap) |
| `quant.py` | Q4_0 / Q6_K decoding, int4pack conversion, GPU linear/embedding modules |
| `loader.py` | builds the HF `Gemma4ForCausalLM` skeleton on `meta` and fills it from the GGUF; one-time expert repack to `$HF_HOME/moe_offload/*.bin`; chooses k from the VRAM budget |
| `expert_cache.py` | policies, slot bookkeeping, GPU slot cache, replacement MoE forward |
| `engine.py` | token-by-token prefill + decode (sampling or forced replay) with recording |
| `simulate.py` | offline FIFO/LRU/Belady simulation over recorded traces |
| `run_experiment.py` | LiveCodeBench driver |
| `report.py`, `report_template.html` | per-item HTML report |
| `grade.py` | runs the generated code on the LiveCodeBench public and private tests; writes `item_XXX.grade.json` |
| `backfill_prefill.py` | adds prefill expert sets to results recorded before that field existed |

## Running

```powershell
cd moe_offload
$env:HF_HUB_OFFLINE=1; $env:HF_DATASETS_OFFLINE=1
python run_experiment.py --n-items 3 --stratified --max-new-tokens 4096 `
    --policies lru,fifo,belady --run my_run
python report.py results\my_run      # -> results\my_run\report.html
```

Useful flags:

* `--k 16`: fix the slot count instead of deriving it from `--vram-budget-gb`.
* `--policies fifo`: the first non-Belady policy generates the text; the others replay the same tokens.
* `--k-grid 8,16,...`: the k values to simulate.
* `--ids 1873_A,abc...` or `--difficulty hard`: choose which problems to run.
* `--pin-gb 4`: set how much expert memory is page-locked.

## Limits on this machine

* Windows refuses page-locked memory beyond roughly 8 GB here, so about 12 of the 30 layers serve misses
  from a memmap through a pinned staging ring. The miss counts are unaffected; only the copy time changes.
* Decode runs at 5–8 tok/s depending on the policy (fewer misses means faster decoding). The forward pass
  needs the router's choice on the host in every layer, so the GPU waits once per layer.
* Long thinking traces can exceed `--max-new-tokens`. Those items score "no code" because the final
  answer was never written, so raise the limit to judge the model rather than the budget.

## Kaggle run (the baseline used by `moe-cache`)

`kaggle/` holds the 2×T4 version of the pipeline and its results. `build_kaggle_notebook.py` bundles
`kaggle_lcb.py` and its modules into one notebook with `%%writefile` cells.

| Path | What |
| --- | --- |
| `kaggle/lcb_gemma4_fifo_kaggle.ipynb` | the notebook, with the output of the run below (`LIMIT=150`) |
| `kaggle/lcb-gemma4-fifo-kaggle.log` | raw Kaggle log of that run |
| `kaggle/lcb_results/` | its output: `gen/`, `grade/`, `trace/` (routing + FIFO misses per question; from the `baseline_traces` checkpoint archive, `python ../checkpoints.py fetch --only baseline_traces`), `heatmaps/`, `results.csv`, `summary.json`, `report.html` |

Result: 150 problems, pass@1 **77.3%** (easy 98.1%, medium 86.8%, hard 39.5%), FIFO miss rate **37.1%** with
29 slots per layer, 2.5 h on Kaggle. `moe-cache` reuses these 150 problems as its eval set and these generations
as eval sample 0.