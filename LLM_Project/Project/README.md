# Predictable, not sticky: cache-aware routing for offloaded MoE

Gemma 4 26B-A4B does not fit on an 8 GB GPU. With 29 of the 128 routed experts per layer kept on the GPU, every
other expert the router picks has to be copied in from host memory (a *miss*, or *transfer*). This project measures
those transfers on LiveCodeBench v6 with thinking on, then tries to reduce them in two ways:

* **better eviction**: LRU, LFRU, a learned lookahead predictor (ProbBelady), per-layer slot budgets;
* **trained routers**: the routers are fine-tuned so that the experts they will pick next are predictable, with an
  output-KL anchor to the original model.

Design decisions and assumptions are logged in [moe-cache/docs/decisions.md](moe-cache/docs/decisions.md).

## Results at a glance

| | Original routing | Trained routers |
|---|---|---|
| Baseline, 150 problems, FIFO (`moe_offload`) | pass@1 77.3%, miss rate 37.1% | |
| Best online eviction on our traces (Gate 1/2) | LFRU 28.6%, ProbBelady 27.0%, Belady (offline) 18.4% | |
| Final comparison, 65 problems | pass@1 81.9%, 289,908 transfers per sample (LRU) | pass@1 77.2%, 62,857 transfers per sample (ProbBelady) |

The trained routers need **4.6× fewer transfers**, but pass@1 drops by 4.7 points (95% CI −9.7 to 0.0), mostly
on hard problems, so they are not quality-equivalent within the 3-point equivalence margin.

Short ablations show the predictability term pays off: at the same output KL it gives 30% fewer transfers than
training without it, with two seeds agreeing to within 1%, and rescored on all 65 dev problems it gives fewer
transfers on every one of them (0.71×, 95% CI 0.707–0.715; about 0.77× at exactly equal KL). But the saving comes
from fewer inherent misses; the online-vs-optimal gap does not shrink relative to them, so it works, just not by
the mechanism we predicted.
[WRITEUP.md](WRITEUP.md) is the report (every number links to the file it was read from),
[notebooks/results.ipynb](notebooks/results.ipynb) walks through every number, and
[moe-cache/report.html](moe-cache/report.html) is the full interactive report.

## Quick start

```bash
pip install -r moe-cache/requirements.txt gdown
```

The repository itself (about 40 MB) holds the code and every *result*: metrics, tables, logs, notebooks with their
outputs, generations and grades. That is enough to read and recompute every number in the report, with no GPU:

| What | Command |
|---|---|
| Walk through all results | open `notebooks/results.ipynb` (runs in seconds) |
| Check that WRITEUP.md matches the saved outputs | `python reports/build_reports.py --check` |
| Interactive replay of one answer | open `demo/index.html` in a browser |
| Unit tests | `cd moe-cache && python -m pytest tests -q` |

The *checkpoints* (model weights and recorded routing traces, 10.6 GB) are not in git/zip. They are needed to
rerun an analysis on the raw routes or to use the trained routers; see the next section.

## Checkpoints

All the runs together took 50–60 GPU hours (Kaggle 2×T4 and local RTX 5050 / 5060 Laptop GPUs), so their outputs are
shared instead of recomputed. They live in a Google Drive folder as seven archives, and
[`checkpoints.py`](checkpoints.py) downloads, verifies and unpacks them into the exact paths the code reads:

```bash
python checkpoints.py list               # the archives, their sizes, and which are installed
python checkpoints.py fetch              # download all of them (10.6 GB) and unpack into place
python checkpoints.py fetch --only routers traces_dev   # or just what you need
python checkpoints.py check              # verify every installed file (size and CRC-32)
python checkpoints.py clean              # delete installed checkpoints again (only files fetch can restore exactly)
```

Each download is checked against [`checkpoints/manifest.json`](checkpoints/manifest.json) (in git: the SHA-256 of
every archive, and the size and CRC-32 of every file in it) before anything is unpacked. `fetch` can be run again
at any time: files already in place and intact are skipped. Add `--delete-archives` to remove each archive once
it is unpacked.

**If the Drive download fails** (Google limits automated downloads of large shared files), download the folder in a
browser from the link in `DRIVE_FOLDER_URL` at the top of `checkpoints.py`, then unpack from there:

```bash
python checkpoints.py fetch --from ~/Downloads/checkpoints        # the folder holding the .zip files
```

| Archive | Size | Files | Unpacks into | Contents |
|---|---|---|---|---|
| `routers` | 0.9 GB | 17 | `moe-cache/kaggle/data/` | the Phase 2 lookahead predictor (`predictor.pt`); the main run's trained routers and refit predictor (`router/ours/`); every router checkpoint rescored on the dev set (`routers/<run>_<step>/`: the six μ/λ/seed ablations and the main run at step 400) |
| `traces_eval` | 4.0 GB | 260 | `moe-cache/kaggle/data/traces/eval/` | routing traces of the original model on the 65 eval problems × 4 samples: top-8 experts per token and layer, top-32 router logits, compressed router inputs |
| `traces_dev` | 2.1 GB | 130 | `moe-cache/kaggle/data/traces/dev/` | the same for the 65 dev problems × 2 samples, plus the teacher distributions (top-64 log-probs) |
| `traces_train` | 0.8 GB | 65 | `moe-cache/kaggle/data/traces/train/` | the same for the 65 train problems |
| `trained_eval` | 2.6 GB | 753 | `$MOECACHE_WORK` (default `../moecache-local/`) | the final evaluation of the trained routers in Ollama: 164 generations, their grades and routing traces, and the local regrade of the original model's answers |
| `baseline_traces` | 0.1 GB | 150 | `moe_offload/kaggle/lcb_results/trace/` | routing traces and FIFO misses of the first pipeline's 150-problem baseline |
| `phase5_smoke` | 0.02 GB | 24 | `moe-cache/kaggle/data/eval/` | routing traces of the Phase 5a smoke test on Kaggle |

`trained_eval` unpacks into the work directory of the local tools, outside the repository: `../moecache-local/`
next to it, or wherever `$MOECACHE_WORK` (or `--work DIR`) points.

**Which archives a task needs**

| To … | Archives | Then |
|---|---|---|
| recompute the eviction table (Gate 1) | `traces_eval` | `cd moe-cache && python tools/gate1.py --traces kaggle/data/traces/eval --fit-on kaggle/data/traces/dev` (also `traces_dev`) |
| reproduce the baseline's misses in the tests | `baseline_traces` | `cd moe-cache && python -m pytest tests -q` (the test is skipped without it) |
| rescore routers on the dev set (ablation, WRITEUP §4.7) | `routers`, `traces_dev` | `cd moe-cache && python tools/eval_dev_routers.py --data kaggle/data --out <dir> --runs original ours_400 mu0_133 …` (CUDA GPU) |
| rebuild the final comparison and the report | `routers`, `traces_eval`, `trained_eval` | `cd moe-cache && python tools/eval_ours_ollama.py compile`, `python tools/report_data.py`, `python tools/build_report.py` |
| re-export the demo's routes | `traces_eval`, `trained_eval` | `python moe-cache/tools/export_demo_data.py` |
| run the trained routers in Ollama | `routers` | `cd moe-cache && python tools/eval_ours_ollama.py patch` (writes a GGUF with the trained routers), then the `generate` step |
| continue or redo training | `routers`, `traces_train`, `traces_dev` | see [moe-cache/README.md](moe-cache/README.md) |

**Not included**, because they can be rebuilt or downloaded:

* the base model, `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (14 GB), downloaded from Hugging Face on first use
  (or set `MOECACHE_GGUF` to a local copy);
* the Ollama model with the trained routers (14 GB), which `tools/eval_ours_ollama.py patch` rebuilds from the base
  GGUF and `router/ours/router.pt`;
* the zips uploaded as Kaggle Datasets, which `tools/pack_mu0_dataset.py` and `tools/pack_dev_eval_dataset.py`
  rebuild from the files above.

## Layout

| Path | Contents |
|---|---|
| [moe_offload/](moe_offload/README.md) | first pipeline: offloaded PyTorch engine with live FIFO/LRU/Belady slot caches, LiveCodeBench grader, and the Kaggle FIFO baseline in `kaggle/` |
| [moe-cache/](moe-cache/README.md) | main project: simulator, predictor, routing rules, router training, the 5-phase Kaggle pipeline, local evaluation |
| [WRITEUP.md](WRITEUP.md) | the project report: problem, method, every result, scope |
| [reports/](reports/build_reports.py) | the WRITEUP template and the script that fills it from the saved outputs, with a source link for every number |
| [notebooks/results.ipynb](notebooks/results.ipynb) | all results, read from the saved outputs (runs in seconds, no GPU) |
| [demo/](demo/index.html) | interactive replay of one real answer through the 29-slot cache, original vs trained routers, plus the results charts (open `index.html` in a browser) |
| [checkpoints.py](checkpoints.py), [checkpoints/](checkpoints/manifest.json) | fetch, verify and pack the checkpoints; the manifest of every checkpoint file |

### Files and folders

```
Project/
├── README.md                    this file
├── WRITEUP.md                   the report (generated: python reports/build_reports.py)
├── checkpoints.py               fetch / check / pack the checkpoints
├── checkpoints/manifest.json    every checkpoint file, its archive, size and CRC-32 (archives are on Drive)
├── reports/                     WRITEUP.md.j2 (template) and build_reports.py
├── notebooks/results.ipynb      walk-through of every result
├── demo/                        index.html, demo_data.js (routes of one answer), demo_facts.js (numbers + sources)
├── moe_offload/                 first pipeline: offloaded engine, grader, FIFO baseline
│   └── kaggle/
│       ├── lcb_gemma4_fifo_kaggle.ipynb, *.log      the baseline run on Kaggle, with its output
│       └── lcb_results/         gen/, grade/, results.csv, summary.json, report.html, heatmaps/
│           └── trace/*.npz      routing + FIFO misses per problem           [baseline_traces]
└── moe-cache/                   main project
    ├── moecache/                library: sim/, model/, predict/, routing/, train/, eval/, pipeline.py
    ├── tools/                   gates, splits, packing, local evaluation, report and demo export
    ├── tests/                   unit tests (pytest)
    ├── configs/                 train_router.yaml, eval_matrix.yaml
    ├── docs/                    decisions.md (design decisions), router.md
    ├── data/splits.json         eval / dev / train problem lists
    ├── report.html              the interactive report
    ├── runs/                    local runs, each with run.json (command, config, git commit) and results
    └── kaggle/                  every Kaggle notebook with its output, and the raw logs
        └── data/                everything the Kaggle runs wrote
            ├── traces/{eval,dev,train}/   index.jsonl in git; *.npz           [traces_eval, traces_dev, traces_train]
            ├── predictor.pt               Phase 2 lookahead predictor          [routers]
            ├── router/ours/               main run: router.pt, predictor_round.pt [routers], metrics.json
            ├── router/<run>/metrics.json  training-time dev metrics of each ablation run
            ├── routers/<run>_<step>/      rescored checkpoints: *.pt [routers], metrics.json
            ├── eval/                      Phase 5a smoke test: tables, figures; *.npz [phase5_smoke]
            ├── eval_dev/                  dev rescoring of every router: per-trace jsonl, summary.json
            ├── gen/, grade/               generations and grades of the traced problems
            └── runs/, calibrated_smoe.json, layer_weights.json, router_config.yaml
../moecache-local/               work dir of the local tools ($MOECACHE_WORK)          [trained_eval]
```

Items marked `[archive]` come from that checkpoint archive; everything else is in git.

## Reproducing

Every result is already saved, so nothing has to be rerun to inspect it:

* the Kaggle notebooks contain the output of their runs, and the raw Kaggle logs sit next to them;
* `moe-cache/kaggle/data/` and `moe_offload/kaggle/lcb_results/` hold everything those runs wrote (the weights and
  traces among it come from the checkpoints);
* `moe-cache/runs/` holds the local runs, each with a `run.json` (command line, config, git hash).

To run things again, see the READMEs of [moe_offload](moe_offload/README.md) and [moe-cache](moe-cache/README.md).
The Kaggle notebooks are generated by each project's `build_kaggle_notebook.py`. Python dependencies are in
`moe-cache/requirements.txt`; the full pipeline also needs Ollama and a CUDA GPU (Kaggle 2×T4 for the phases).

## References (with links)

- Fewer Expert Transfers Without Changing Routing — https://neurips.cc/virtual/2026/156996
- Reproducible Evaluation of MoE Expert Caching — https://arxiv.org/pdf/2608.07911
- SeqMoE — https://arxiv.org/pdf/2609.12978
- SpecPrefetch — https://arxiv.org/pdf/2607.24787
- SpecMD — https://arxiv.org/html/2602.03921v1
- HybriMoE — https://arxiv.org/pdf/2504.05897
- SAEM — https://arxiv.org/html/2608.21614
- Fiddler (ICLR 2025) — https://proceedings.iclr.cc/paper_files/paper/2025/hash/8cd1ce03ea58b3d7dfd809e4d42f08ea-Abstract-Conference.html
- Not All Models Suit Expert Offloading (ICLR 2026) — https://proceedings.iclr.cc/paper_files/paper/2026/file/6a7a2238da2b755e6dc1dbe278c60c2a-Paper-Conference.pdf
- Mixture of Cache-Conditional Experts (TMLR 2025) — https://arxiv.org/abs/2412.00099
- SMoE expert substitution — https://arxiv.org/pdf/2508.18983
- Prefetch-Steered Routing — https://arxiv.org/abs/2610.34721
- ReMoE (ICML 2026) — https://arxiv.org/pdf/2605.27081
- Cache-Aware Joint Router Adaptation — https://arxiv.org/html/2609.04895v1
- Temporal MoE (NeurIPS 2026 On-Device workshop) — https://neurips.cc/virtual/2026/170072
- MELINOE — https://arxiv.org/abs/2602.11192
- Sticky Routing — https://arxiv.org/pdf/2607.08780
- Temporally Extended MoE — https://arxiv.org/abs/2604.20156
- Cache-Aware Routing (NeurIPS 2026 ELLIS workshop) — https://neurips.cc/virtual/2026/164462
- ExpertCache (ICSME 2025) — https://orbilu.uni.lu/bitstream/10993/65750/1/ICSME25-ExpertCache.pdf
- Cacheable by Design? — https://arxiv.org/pdf/2608.18261
- Depth-aware sensitivity of MoE — https://arxiv.org/pdf/2608.13565
- DraftExpert — https://arxiv.org/abs/2607.24434
- ArborKV (ICML 2026; source of the constrained budget-allocation idea) — https://arxiv.org/abs/2605.22106
- LiveCodeBench — https://livecodebench.github.io