# Decisions and assumptions log

## Settings taken from the original pipeline (`moe_offload/`)

| Setting | Value | Where |
|---|---|---|
| Thinking / answer budgets | Thinking: `num_predict=3072` until `<channel|>`; on budget, append the WRAP_UP line and `<channel|>`; the answer then gets `num_predict=1536`. Reproduced exactly. | `moe_offload/kaggle_lcb.py` |
| Cold or warm cache | Warm: each layer's unique prompt experts stream through slots one at a time in ascending id before decode. Replicated, and **FIFO matches stored per-token, per-layer misses exactly on all 150 traces**. | `moe_offload/kg_trace_worker.py`, `tests/test_sim.py` |
| Eval problem list | First 150 of `default_rng(0).permutation(1055)` over `drproduck/livecodebench-v6`. Verified equal to the report's `gen/` directory. | `tools/make_splits.py` |
| Grading | Private tests only, with `moe_offload/grade.py` vendored unchanged. | `moecache/vendor/grade.py` |
| Compute | **2×T4 only (32 GB VRAM total).** Phases 4–5 are sized for it. | Project constraint |

## Novelty check: Joint Router Adaptation contains a predictability-style term

arXiv 2609.04895v1. Its temporal loss is ℓT = Σₑ p^R_{t+1,e}(1 − mₑ(s^T_t)), with s^T_t = p^R_t + p^T_t and p^T a learned next-token forecast of the same layer. The paper states that native-router distributions "remain differentiable" and that targets provide "teacher-forced supervision". So a term that makes the future routing covered by a forecast already exists. **Our remaining differences:**

| Aspect | Joint Router Adaptation | This project |
|---|---|---|
| Horizon | one token (one MoE position in spatio mode) | c = 8 tokens, discounted |
| Cache state in loss | soft top-B surrogate only, no cache trajectory | resident set from the deployed online policy, replayed on hard routes |
| Forecast input to eviction | one-step priority s = p^R + p^T | predictor over c tokens, ProbBelady eviction |
| Training scope and anchor | backbone trainable, language-modeling loss | router only, output-KL to the frozen original |
| Gates | none | rank gate and entropy token gate |
| Layer budgets | global weight | per-layer KL budgets |
| Evaluation | GSM8K, MATH, CommonsenseQA, short reasoning | execution-graded LiveCodeBench, long thinking traces; length is a cost |

The μ ablation (WRITEUP §4.7) therefore tests whether a multi-token, deployed-policy forecast term improves on one-step coverage, not whether it is the first predictability term.

## Model and compute

- **Weights: the QAT Q4_0 GGUF, not bitsandbytes NF4.** NF4 would be a different model from Ollama's. The original tracer (`moe_offload/t4_trace.py`) already runs the GGUF exactly in fp32/fp16, so we extend that (`moecache/model/load.py`).
- **32 GB budget: two engine layouts.** All experts plus KV caches cannot sit on one 16 GB T4 alongside the rest of the model (`tools/budget.py`).
  - `stream`, one process per GPU: experts streamed per layer. Used for traces and router training. Local measurement on a real 4.3K-token trace: 4.42 GB peak.
  - `resident`, one process across both GPUs (layers 0–14 and 15–29): used for token-by-token batched sampling with routing overrides. Budget tool: batch 16 fits at 11.6 GB per GPU.
- **Router training: windowed truncated backprop.** The prefix runs under `no_grad` (KV cache and the student's hard routes); only a window of tokens (default 1024) is back-propagated, through a `FrozenCache`, with per-layer activation checkpointing. L_miss, L_pred and L_util are computed from the routers applied to detached inputs, outside the checkpoints, so they need no backprop through the layers. L_KL gradients are truncated at the window start. Full backprop through 4.7K tokens would need an estimated 40–80 GB. Local: 5.84 GB peak at window 64. `tools/budget.py` estimates 9.6 GB at window 1024 on a T4 (15.1 GB usable).
- **Throughput limit.** Phase 5 at 4 samples per problem is 2.3M tokens per routing-changing configuration, about 10 h at the 60–80 tok/s of the existing Kaggle run; 15 configurations is a week of Kaggle time. `configs/eval_matrix.yaml` defaults to 2 samples and 7 configurations, sequential and resumable. **That is fewer than 4 samples per problem.** The engine then measured 4–5 tok/s on 2×T4, so the final paired comparison was run in Ollama instead (`tools/eval_ours_ollama.py`): 4 samples per problem for the original model, 164 answers for the trained routers.
- **Sensitivity curves (Phase 3)** are restricted to 15 dev traces and 800 tokens at SMoE thetas (0.1, 0.2, 0.3, 0.35) for the same reason: about 2 h on one T4 by estimate. The full run would be tens of hours.

## Scope and storage

- Traces store the top-32 router logits (not all 128), and a 64-d int8 random projection of the router input (not 256-d fp16). Train traces keep features on every 4th token. Reason: the 20 GB Kaggle output limit. Top-32 covers MRS (top-16) and SMoE/top-J (top-16).
- Dev and train come from the other 905 v6 problems (1 removed as a duplicate of an eval problem by title). CodeContests and TACO are not added: tracing them does not fit the T4 budget.
- `Trace.logits()` reconstructs dense logits from top-32; missing entries get row-min − 1.

## Metrics and definitions

- LFRU score: decayed frequency ÷ (1 + age in events). LFU uses decay 0.99 per event, scaled to the per-token rate in shared-pool mode.
- MRS on the report's traces uses **rank-based pseudo-scores** because those traces store only the top-8. Real logits are used for our own traces.
- Prefill misses are excluded from miss rate (matches the report), and reported separately.
- r̄: per-event union ÷ capacity is the constant 8/29 at B = 1. We report the distribution of the union over c = 8 tokens ÷ capacity, and prefill union ÷ capacity, which do vary.

## Phase 2 and 4 adjustments found during dry runs

- Predictor: the first version (one EMA, no skip) was worse than LFRU on real routes. Two changes: fast and slow EMAs (β = 0.1 and 0.01), and per-layer skip coefficients on log EMA and router probability, so it starts as a frequency/recency rule. Route-only cross-fit (118 train / 32 test report traces, eval-set data, plumbing check only): ProbBelady 27.81% vs LFRU 28.88% miss rate, 10% of the LFRU→Belady gap closed; recall@8 0.39. With the router-input features from Phase 1 the final predictor closes 15.7% of the gap (recall@8 0.40), short of Gate 2's ≥ 50% target (`kaggle/data/runs/*-gate2/gate2.json`).
- L_pred is normalised per event (P̂ = P / ΣP). Unnormalised, the multi-label score sums to about the number of experts used, making the term ~300 against L_KL ~1e-4 at μ = 0.1. Normalising makes it a cross-entropy on a distribution; the gradient direction is unchanged.
- Measured peaks in dry runs: 5.84 GB at window 64, 6.15 GB at window 512 (local RTX 5050), well under the 9.6 GB estimate for window 1024.

## Results before Phase 1 (local, on the original report's 150 traces)

- Gate 1: FIFO 37.05% → Belady 18.41% per-layer (2.01×). See `runs/*-gate1/gate1.json`. The allocated-slot row was cross-fit on two halves of the eval traces, since no dev traces existed at that point; the Phase 1 rerun (`runs/20261109-085232-gate1/`) fits the allocation on the dev traces instead.
- Phase rule (demote thinking-only experts at the thinking-end marker): no measurable effect on FIFO/LRU (37.05→37.05%, 32.86→32.86%).
- `tools/budget.py`: 29 slots/layer fits 8 GB. The tool's naive maximum (63) omits the 1.6 GB reserve, bf16 embeddings and driver overhead that `moe_offload/loader.py` counts when it derives 29, so 29 is kept.

## Later results

The Kaggle phases and the local Ollama evaluation that followed are summarised in `notebooks/results.ipynb` at the
top of the repository and in `report.html`. Raw numbers are in `kaggle/data/` (phases 1–5) and
`runs/20261110-142744-ours-ollama/` (final paired comparison, run with `tools/eval_ours_ollama.py`).

## μ = 0 ablation

- Run as a separate, shorter job (`build_mu0_notebook.py`) because there is no Kaggle time for a full 400-step
  second run. `stop_step` in `train_router.Config` ends training right after a round-boundary dev evaluation, where
  the μ = 0.1 run was also evaluated (steps 133 and 266), on the same 10 dev traces (all 130 in the rescoring below).
- First run, to step 133 (`kaggle/mu0_ablation_run.ipynb`): with L_pred, transfers, Belady misses and the gap are
  all about 0.56–0.59× of μ = 0, at 1.6× the output KL; gap/Belady 0.495 vs 0.459. So L_pred adds miss-reduction
  pressure but does not shrink the gap relative to the inherent misses, and the KL is not matched.
- Resume fix: a run ended by `stop_step` is checkpointed after its round-boundary refit and evaluation, so a resumed
  run would have refit the predictor a second time and logged a duplicate evaluation. The loop now skips the boundary
  work when the last saved evaluation is that step's (non-final) one. Runs that never resume at a round boundary
  (the main run) are unaffected.
- Second run, to step 266 (`kaggle/mu0_ablation_run2.ipynb`), resumed from the step-133 checkpoint to get a
  μ = 0 point near μ = 0.1's KL. It did not get there: μ = 0 stalls after round 1 (KL 0.0086 → 0.0088, ProbBelady
  transfers 136k → 135k), while μ = 0.1 goes on to 60k at KL 0.0171. gap/Belady: μ = 0.1 0.495 → 0.516, μ = 0
  0.459 → 0.447. Reading: without L_pred, λ = 0.1 alone stops reducing misses after round 1 (41% fewer transfers
  than the original routing, against 74% with L_pred), and L_pred's savings come from fewer inherent misses, not a
  smaller relative gap. For a KL-matched comparison, μ = 0 was then run with a larger λ (next item).
- Third and fourth runs, both to step 133 from scratch: μ = 0.3 (`kaggle/mu03_ablation_run.ipynb`) and μ = 0 with
  λ = 0.3 (`kaggle/mu0_lam03_ablation_run.ipynb`). The λ = 0.3 run matches μ = 0.1's output KL at step 133 (0.01389
  vs 0.01392). At that KL, μ = 0.1 has 0.70× the ProbBelady transfers, 0.68× the Belady misses and 0.75× the gap;
  gap/Belady is 0.495 vs 0.451. μ = 0.3: KL 0.0295, 47k transfers, gap/Belady 0.520.
- Conclusion for Gate 4: L_pred improves the transfers-vs-KL trade-off, but by lowering the inherent misses. The gap
  as a share of them grows with μ, so the proposed mechanism (a smaller online-vs-optimal gap) is not supported.
- Seed repeat of the matched pair (seed 1, both to step 133): μ = 0.1 KL 0.01371, 75,455 transfers, gap/Belady 0.499;
  μ = 0, λ = 0.3 KL 0.01362, 107,331 transfers, gap/Belady 0.453. Transfer ratio at matched KL 0.703 (seed 0: 0.702);
  each run is within 2% of its seed-0 KL and 1% of its transfers. The 30% saving is well above run-to-run noise.
- Dev rescoring (`kaggle/dev_eval.ipynb`): the saved routers scored on all 130 dev traces (65 problems) instead of
  the first 10. Each run's first 10 traces reproduce its training-time dev metrics exactly. Seed-1 pair at step 133:
  transfers 0.711× (95% CI 0.707–0.715, bootstrap over problems), fewer on 65 of 65 problems, but output KL 1.10×
  (1.07–1.13): the pair matched KL on the 10 traces, not quite on all 130. At equal KL (linear through the two μ = 0
  points) μ = 0.1 still needs about 0.77× the transfers. gap/Belady 0.489 vs 0.449, as on the 10 traces.