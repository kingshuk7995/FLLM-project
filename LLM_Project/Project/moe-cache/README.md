# moe-cache: "Predictable, not sticky" routing for offloaded MoE

Cache-aware routing for Gemma 4 26B-A4B (QAT Q4_0) on LiveCodeBench v6, sized for Kaggle 2×T4 (32 GB VRAM total). Design decisions and assumptions are logged in [docs/decisions.md](docs/decisions.md); the router is described in [docs/router.md](docs/router.md).

## Layout

| Path | Contents |
|---|---|
| `moecache/sim/` | event-atomic simulator (numba), online `LogicalCache`, slot allocation, trace I/O |
| `moecache/model/` | Q4_0 GGUF engines (`stream` per GPU, `resident` across both), router hooks |
| `moecache/predict/` | lookahead predictor, features, training, Gate 2 |
| `moecache/routing/` | cache bias, top-J, SMoE, PSR-lite, temporal constraint, calibrated substitution, KL-budget allocation |
| `moecache/train/` | `L_KL + λ L_miss + μ L_pred + ν L_util`, windowed router training, ReMoE / JRA / Temporal baselines |
| `moecache/eval/` | Ollama sampling, tracing, sim-in-the-loop generation, grading, stats, `report.html` |
| `moecache/pipeline.py` | one entry point per Kaggle phase |
| `tools/` | budget, splits, gates, dry runs |
| `moecache/vendor/` | `gguf_reader`, `quant`, `grade` from the original pipeline, unchanged |

## Local checks

Any Python 3.10+ environment with `requirements.txt` installed (PyTorch with CUDA for the dry runs):

```powershell
cd moe-cache
$env:HF_HUB_OFFLINE=1; $env:HF_DATASETS_OFFLINE=1
python -m pytest tests -q
python tools\gate1.py --report ..\moe_offload\kaggle\lcb_results   # 6 min, real numbers
python tools\budget.py
python tools\dryrun_pipeline.py --report ..\moe_offload\kaggle\lcb_results
```

The dry run is a plumbing test: it trains on a few eval problems on purpose (`MOECACHE_DRYRUN=1` bypasses the leak assertion), with tiny budgets. Do not read anything into its metrics.

## Kaggle run order

```
python build_kaggle_notebook.py     # kaggle/moecache_kaggle.ipynb
```

Upload the notebook, select **GPU T4 ×2** and **Internet on**, set `PHASE`, *Save & Run All (Commit)*. After each session, *Add Input → Notebook Output* with that version (only the latest one is needed), then run the next phase or the same phase again. The attached output is copied into `/kaggle/working/data` first, so finished work is skipped and each version's output holds everything so far. `LIMIT` is the total problems per split, not an increment.

| Order | `PHASE` | Settings | What to check before moving on |
|---|---|---|---|
| 1 | `phase1` | `ONLY="eval,dev"`, `REPORT` = attached original `lcb_results` | traces in `data/traces` |
| 2 | `phase1` | `ONLY="train"` (attach step 1's output) | |
| 3 | `gates` | | **Gate 1**: FIFO → Belady ratio on your own traces |
| 4 | `phase2` | | **Gate 2**: ProbBelady closes ≥ 50% of the LFRU → Belady gap |
| 5 | `phase3` | | Gate 3 inputs: `calibrated_smoe.json`, per-layer KL budget |
| 6 | `phase4` | `CONFIG_FILE` defaults to `configs/train_router.yaml`; for 6 h sessions set `BUDGET_H = 5.25` and rerun with the latest output attached until `[step 400/400]` | **Gate 4**: KL, gap, usage entropy in `data/router/ours/metrics.json` |
| 7 | `phase5` | `CONFIG_FILE` defaults to `configs/eval_matrix.yaml` | `data/eval/report.html` |

Set `LIMIT = 4` first for a fast, cheap end-to-end check on the T4s.

## Memory

| Job | Engine | Peak on one T4 (15.1 GB usable) | Source |
|---|---|---|---|
| Teacher-forced tracing | `stream` | 4.4 GB | measured locally on a real 4.3K-token trace |
| Router training, window 1024 | `stream` + checkpointing | ≤ 9.6 GB | `tools/budget.py` upper estimate; measured 5.84 GB at window 64 and 6.15 GB at window 512 locally |
| Batched generation, batch 8 / 16 | `resident`, layers split across the 2 GPUs | 9.3 / 11.6 GB per GPU | `tools/budget.py` |

The two-device `resident` split was first exercised locally with one CPU and one GPU (`tools/dryrun_generate.py`). On
the two T4s it loaded with 7.31 / 6.46 GB per GPU and generated at 4–5 tok/s (`kaggle/moecache-kaggle.log`, the
`[engine]` and `[original]` lines), which is why the final comparison was generated with Ollama.

## Ablation: μ = 0 (does L_pred help?)

```
python build_mu0_notebook.py [--mu M] [--lam L] [--seed S]   # kaggle/<name>_ablation.ipynb
```

Its input is a small Kaggle Dataset made with `python tools/pack_mu0_dataset.py` (0.9 GB zip: train traces, the
10 dev traces used for evaluation, predictor, layer weights, the μ = 0.1 metrics), so it runs from any Kaggle
account. Upload the zip as a dataset, attach it, select **GPU T4 ×2** and **Internet on**, and run. It trains the
routers with the main run's exact settings except μ = 0, stops after the dev evaluation at `STOP_STEP`, and compares
with the μ = 0.1 run both at the same step and at the closest output KL. Results land in `data/router/mu0/`.

| Run | `STOP_STEP` | Inputs | Time | Notebook |
|---|---|---|---|---|
| 1 (done) | 133 | dataset | ~2.5 h | `kaggle/mu0_ablation_run.ipynb` |
| 2 (done) | 266 (the default now) | dataset + run 1's output, resumed at step 133 | ~2.3 h (~5.5 h from step 0) | `kaggle/mu0_ablation_run2.ipynb` (rebuild: no flags) |
| 3 (μ = 0.3, done) | 133 | dataset | ~2.5 h | `kaggle/mu03_ablation_run.ipynb` (rebuild: `--mu 0.3`) |
| 4 (μ = 0, λ = 0.3, done) | 133 | dataset | ~2.5 h | `kaggle/mu0_lam03_ablation_run.ipynb` (rebuild: `--lam 0.3`) |
| 5 (μ = 0.1, seed 1, done) | 133 | dataset | ~2.5 h | `kaggle/mu01_s1_ablation_run.log` (Kaggle log; rebuild: `--mu 0.1 --seed 1`) |
| 6 (μ = 0, λ = 0.3, seed 1, done) | 133 | dataset | ~2.5 h | `kaggle/mu0_lam03_s1_ablation_run.log` (Kaggle log; rebuild: `--lam 0.3 --seed 1`) |

Run 1's KL (0.0086) was well below μ = 0.1's (0.0139) at step 133, so run 2 continued μ = 0 to see whether its KL
catches up. It does not: μ = 0 hardly moves after round 1 (KL 0.0088 and 135k transfers at step 266, against 0.0171
and 60k for μ = 0.1). Run 4 raises λ instead, and lands on μ = 0.1's KL (0.0139 at step 133): there μ = 0.1 needs 30%
fewer transfers, but its gap is not smaller relative to the Belady misses (0.495 vs 0.451). Run 3 adds a third value
of μ, so the effect can be read as a trend over μ = 0, 0.1, 0.3. Runs 5 and 6 repeat the matched pair (μ = 0.1 and
run 4) with another seed: the ratio is the same (0.70) and each run lands within about 1% of its seed-0 transfers,
so the difference is not noise. The dev metrics of every run are in `kaggle/data/router/<run>/metrics.json`, downloaded
with `tools/fetch_kaggle_outputs.py`. See `notebooks/results.ipynb` §5b.

If a session is cut short, attach its own output too and run again; it resumes from the last checkpoint.

### Dev evaluation on all 130 dev traces

The training runs score themselves on only the first 10 dev traces (5 problems). `kaggle/dev_eval.ipynb` trains
nothing: it rescores the saved routers (the ablation runs, the main run's final routers and the original routing) on
all 130 dev traces (65 problems), one trace at a time, and compares the matched-KL pair problem by problem with a
bootstrap over problems.

```
python tools/fetch_kaggle_outputs.py <owner>/<notebook> --skip-copies   # the runs' router.pt files
python tools/pack_dev_eval_dataset.py                                   # 2.8 GB zip: dev traces + routers
python build_dev_eval_notebook.py                                       # kaggle/dev_eval.ipynb
```

Upload the zip as a dataset, attach it, GPU T4 ×2, Internet on; about 5 h (one queue of four routers per T4).
Results: `data/eval_dev/<run>.jsonl` (one line per trace) and `summary.json`. As a check, the mean over the first 10
traces of each run must reproduce that run's own dev evaluation; on Kaggle it did, exactly, for all 8 routers.
The run took 5.45 h (`kaggle/dev_eval_run.log`, results in `kaggle/data/eval_dev/`): on all 65 problems μ = 0.1
needs 0.711× the transfers of μ = 0, λ = 0.3 (95% CI 0.707–0.715), fewer on every problem, at 1.10× the KL.

The routers it scored are kept in `kaggle/data/routers/<run>_<step>/` (the `.pt` files come from the `routers`
checkpoint archive, see the top-level README), next to `kaggle/data/traces/dev/` and `kaggle/data/predictor.pt`.
So with the `routers` and `traces_dev` archives installed, the same rescoring runs locally on a CUDA GPU, no zip
needed:

```bash
python tools/eval_dev_routers.py --data kaggle/data --out <dir> --runs original ours_400 mu0_133 mu0_266 mu03_133 mu0_lam03_133 mu0_lam03_s1_133 mu01_s1_133
```

## After Kaggle: local evaluation and report

The trained routers are evaluated locally with Ollama (`tools/eval_ours_ollama.py`, steps `patch`, `generate`,
`grade`, `trace`, `compile`), then `tools/report_data.py` and `tools/build_report.py` build `report.html`. Large
files go to `$MOECACHE_WORK`, by default `../../moecache-local` (next to the `Project` folder). These three tools
only run locally and are not bundled into the Kaggle notebook. The evaluation's generations, grades and traces are
the `trained_eval` checkpoint archive, so `compile`, `report_data.py` and `build_report.py` can be rerun without
generating anything; the Ollama model itself is not shared, and `patch` rebuilds it from the base GGUF and
`kaggle/data/router/ours/router.pt`.

## Where the results are

| Path | What |
|---|---|
| `kaggle/moecache_kaggle.ipynb` | the notebook, with the output of its last Kaggle run (`phase5`, `LIMIT = 4`) |
| `kaggle/moecache-kaggle.log`, `kaggle/moecache-kaggle-phase1.log` | raw Kaggle logs of that run and of an earlier `phase1` run |
| `kaggle/mu0_ablation_run.ipynb` | the μ = 0 ablation as run on Kaggle; the other `*_run*.ipynb` are the later ablation runs |
| `kaggle/dev_eval.ipynb`, `kaggle/dev_eval_run.log` | rescoring of all routers on the 130 dev traces, and its Kaggle log |
| `kaggle/data/` | everything the Kaggle phases wrote: generations, grades, traces, predictor, routers, Phase 5 eval (the `*.pt` and `*.npz` files come from the checkpoint archives: `python ../checkpoints.py fetch`) |
| `kaggle/data/router/<run>/metrics.json` | dev metrics of every router-training run, step by step |
| `kaggle/data/routers/<run>_<step>/` | the router checkpoints rescored on all dev traces, with their metrics |
| `runs/` | local runs: Gate 1 tables, router-training configs, the final paired comparison (`*-ours-ollama`) |
| `report.html` | the full project report |
| `../notebooks/results.ipynb` | a walk-through of all of the above |