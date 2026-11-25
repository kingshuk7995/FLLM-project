# FLLM: Foundation of Large Language Models (AI60213)

Coursework for **Foundation of Large Language Models (AI60213)** by **Group 10**: three assignments, a video
project and the course project.

| Member | Roll no. |
|---|---|
| Shubhajeet Das | 24AI10013 |
| Kingshuk Patra | 24AI10031 |
| Putha Sai Dharanidhar Ram | 24AI10004 |
| Hansini Arangi | 24AI10018 |

## At a glance

| Work | Topic | Model and data | Main deliverables |
|---|---|---|---|
| [Assignment 1](#assignment-1-auditing-and-exploiting-loras-low-rank-assumption) | How low-rank is a fine-tuning update? Rank allocation, LoRA placement, LoRA on the embedding table | `bert-base-uncased`; SST-2, MRPC | [notebook](Assignment1/Starter_Assignment_1_FLLM_Audit_LoRA.ipynb), [report](Assignment1/reflection.pdf) |
| [Assignment 2](#assignment-2-peft-with-prefix-tuning-and-lora) | Parameter-efficient fine-tuning: prefix tuning vs LoRA for summarisation | `Qwen2.5-0.5B-Instruct`; SAMSum | [notebook](Assignment2/Assignment2_Sol_KP_final.ipynb) |
| [Assignment 3](#assignment-3-soft-prompt-tuning-chain-of-thought-and-critique-fine-tuning) | Soft-prompt tuning for direct answers, chain of thought and critique | `Qwen2.5-0.5B-Instruct`; GSM8K-style arithmetic | [notebook](assignment3/Assignment3_Sol_KP.ipynb), [report](assignment3/report/Group10_assignment_3_report.pdf) |
| [Video project](#video-project-vineppo) | VinePPO: Monte-Carlo credit assignment for RL on LLM reasoning, re-implemented and compared with PPO | `Qwen2.5-0.5B`; GSM8K | [video](https://youtu.be/BKIUi0U-L3o), [notebook](VideoProject/VinePPO_GSM8K.ipynb) |
| [Course project](#course-project-predictable-not-sticky) | Cache-aware router training for offloaded mixture-of-experts inference | Gemma 4 26B-A4B; LiveCodeBench v6 | [report](LLM_Project/Project/WRITEUP.md), [slides](LLM_Project/Project/presentation/final_deck/final_deck.pdf), [live demo](LLM_Project/Project/demo_live/README.md) |

---

## Assignment 1: Auditing and exploiting LoRA's low-rank assumption

Folder: [Assignment1/](Assignment1/). Problem statement:
[Assignment_1_FLLM_Auditing_and_Exploiting_LoRA.pdf](Assignment1/Assignment_1_FLLM_Auditing_and_Exploiting_LoRA.pdf).

We fully fine-tuned `bert-base-uncased` on SST-2 (val. acc. 0.9266) and MRPC (0.7500), then used those updates as
ground truth for three questions.

1. **Is the fine-tuning update ΔW low-rank?** We took the SVD of ΔW for every Q/K/V/O and FFN matrix in all 12
   layers (144 matrices across both tasks) and measured the effective rank k₉₀/k₉₉, the number of singular values
   needed to hold 90%/99% of the energy. ΔW is low-rank, but not uniformly so. Early layers need ranks of
   150–450, late layers collapse to single digits, and FFN matrices need 1.5–2× the rank of attention projections.
   The rank is lower on MRPC than on SST-2.
2. **Can that rank profile guide LoRA?** We counted BERT-base's parameters and computed the VRAM budget, then
   compared eight parameter-matched configurations on SST-2:

   | Configuration | Val. acc. | Trainable params |
   |---|---|---|
   | uniform LoRA, r = 8 | 0.9243 | 1.33 M |
   | variable rank from SVD (same budget) | 0.9186 | 1.33 M |
   | LoRA on bottom / top half | 0.9174 / 0.9243 | 0.67 M |
   | full fine-tuning of bottom / top half | 0.9163 / 0.9209 | 42.5 M |
   | hybrid: LoRA bottom + full fine-tuning top | **0.9266** | 43.2 M |

   Allocating rank from the SVD profile did not beat uniform r = 8. Where the adapters went mattered more: both
   LoRA and full fine-tuning do better on the top layers.
3. **LoRA on the embedding table.** We derived a lookup-compatible low-rank update, E[t] + (α/r)·A[t]·B, and
   verified that it merges bit-exactly into the table. Adding it to the adapters cost 250k more parameters (+19%)
   and lowered accuracy by 0.006. The SVD shows why: the embedding update is close to full rank (k₉₀ = 587,
   k₉₉ = 744 of 768).

| File | Contents |
|---|---|
| [Starter_Assignment_1_FLLM_Audit_LoRA.ipynb](Assignment1/Starter_Assignment_1_FLLM_Audit_LoRA.ipynb) | solution notebook with outputs (Parts 1–3); exported as [notebook2pdf.pdf](Assignment1/notebook2pdf.pdf) |
| [params_vram_calculation.ipynb](Assignment1/params_vram_calculation.ipynb) | parameter inventory of BERT-base and the GPU memory budget per configuration |
| [reflection.tex](Assignment1/reflection.tex), [reflection.pdf](Assignment1/reflection.pdf) | the report |
| [sst2_matrix_ranks.csv](Assignment1/sst2_matrix_ranks.csv) | k₉₀ / k₉₉ of every SST-2 weight matrix |
| [questions.ipynb](Assignment1/questions.ipynb) | the blank assignment notebook |

## Assignment 2: PEFT with prefix tuning and LoRA

Folder: [Assignment2/](Assignment2/). Problem statement: [FLLM_Assignment_2.pdf](Assignment2/FLLM_Assignment_2.pdf).

Dialogue summarisation on SAMSum (3,000 training and 50 test dialogues) with `Qwen2.5-0.5B-Instruct` in FP16.

* **Q1:** zero-shot baseline, scored with ROUGE-1 and ROUGE-L.
* **Q2–Q3:** prefix tuning with 20 virtual tokens and a reparameterisation MLP, including a check of the
  trainable-parameter count and an evaluation after tuning.
* **Q4:** a sweep over prefix lengths of 5, 20 and 100 tokens. The final losses differ by only about 0.02 and
  their order changes between runs, so one epoch cannot separate the three lengths. Most of the parameters sit in
  the fixed-size MLP, so 100 tokens cost only about 1.5% more parameters than 5. The real cost is about 40% more
  key/value positions in attention.
* **Q5:** LoRA (r = 8, α = 16, on `q_proj` and `v_proj`) compared with prefix tuning.

| Method | ROUGE-1 | ROUGE-L | Trainable params |
|---|---|---|---|
| Zero-shot | 0.3070 | 0.2301 | none |
| Prefix tuning (20 tokens) | 0.3515 | 0.2512 | 0.81 M |
| LoRA (r = 8) | 0.3501 | 0.2576 | 0.54 M (0.11%) |

[Assignment2_Sol_KP_final.ipynb](Assignment2/Assignment2_Sol_KP_final.ipynb) is the submitted solution with
outputs. [Assignment2_Sol_KP.ipynb](Assignment2/Assignment2_Sol_KP.ipynb) is an earlier draft, and
[Assignment2_Starter.ipynb](Assignment2/Assignment2_Starter.ipynb) is the starter.

## Assignment 3: Soft-prompt tuning, chain of thought and critique fine-tuning

Folder: [assignment3/](assignment3/). Problem statement: [Assignment3.pdf](assignment3/Assignment3.pdf).

We trained three separate 20-token input soft prompts (`direct`, `cot`, `critique`) on a frozen
`Qwen2.5-0.5B-Instruct`. That is 17,920 trainable parameters, 0.0036% of the model. The implementation includes
the following:

* causal label masking that keeps a real EOS supervised even when the pad token equals EOS;
* soft-prompt insertion that works with both left and right padding;
* gradient accumulation weighted by token count, so that long targets are not under-weighted;
* fingerprint checks after every training arm, which confirm that no base weight changed.

| Condition | Solving accuracy (n = 100) |
|---|---|
| frozen, direct / CoT | 0.33 / 0.47 |
| tuned, direct / CoT | 0.10 / 0.41 |
| CoT with the critique-tuned prompt | 0.08 |

Tuning fixed the output format (100% compliance for direct, 96% for CoT), but the direct prompt suppressed the
reasoning that its correct answers had depended on. Training on critiques did not transfer to solving. The tuned
critic broke the frozen model's habit of accepting every answer (balanced accuracy 0.50 → 0.63), but it located
the first error in only 2 of 50 incorrect solutions. Every comparison comes with Wilson intervals and an exact
McNemar test.

**Submission.** Submit one ZIP, `Group10_assignment_3.zip`, with exactly these three files at its root:

| File in ZIP | Source in this repo |
|---|---|
| `Group10_assignment_3_solution.ipynb` | `assignment3/Assignment3_Sol_KP.ipynb` (rename) |
| `Group10_assignment_3_report.pdf` | `assignment3/report/Group10_assignment_3_report.pdf` |
| `results.json` | `assignment3/assignment3_cft/run_20261102T153043_997284Z/results.json` |

The run folder [assignment3_cft/run_20261102T153043_997284Z/](assignment3/assignment3_cft/run_20261102T153043_997284Z/)
also holds the predictions for every condition (`predictions_*.jsonl`) and the solving, paired-outcome and
critique tables.

## Video project: VinePPO

Folder: [VideoProject/](VideoProject/). **Video: <https://youtu.be/BKIUi0U-L3o>**

The paper is *VinePPO: Unlocking RL Potential for LLM Reasoning through Refined Credit Assignment* (Kazemnejad
et al., ICML 2025; [2410.01679v2.pdf](VideoProject/2410.01679v2.pdf)). PPO learns a value network to decide
which reasoning steps earned the final reward. VinePPO drops that network and instead estimates each step's value
with Monte-Carlo rollouts from that point in the solution.

* [policy_based_rl_shubhajeet.pdf](VideoProject/policy_based_rl_shubhajeet.pdf): handwritten derivations of the
  policy-gradient theorem, reward-to-go, why a baseline keeps the gradient unbiased, and why the value function is
  close to the variance-minimising baseline.
* [VinePPO_GSM8K.ipynb](VideoProject/VinePPO_GSM8K.ipynb): an end-to-end re-implementation of the official
  repository's algorithm, which runs on an 8 GB laptop GPU. It covers the following:
  * a LoRA SFT warm-up on `Qwen2.5-0.5B`;
  * episode generation that splits solutions into steps and estimates per-step values with Monte-Carlo rollouts;
  * a shared PPO trainer with clipping, a KL penalty to the reference model and whitened advantages;
  * a PPO baseline with a learned critic and GAE.

  It also reproduces the paper's analyses: how well each method predicts state values, how well it ranks
  alternative next steps, how step advantages are distributed, and the variance of the policy gradient.

| Analysis (short run: 5 iterations, LoRA) | PPO critic | VinePPO, Monte-Carlo with K = 4 |
|---|---|---|
| MSE of the value estimate against ground truth | 21.89 | **0.011** |
| Ranking of alternative next steps (non-tied pairs; random = 0.41) | 0.52 | **0.78** |
| Total policy-gradient variance | 6.37 | **4.25** |

With only 5 iterations, GSM8K test accuracy stays close to the SFT start for both methods (SFT 0.343, PPO 0.352,
VinePPO 0.345). The credit-assignment diagnostics above, however, already show the paper's effect.

## Course project: Predictable, not sticky

**Cache-aware routing for offloaded mixture-of-experts inference**

Folder: [LLM_Project/Project/](LLM_Project/Project/) ·
[full report (WRITEUP.md)](LLM_Project/Project/WRITEUP.md) ·
[slides](LLM_Project/Project/presentation/final_deck/final_deck.pdf) ·
[project README](LLM_Project/Project/README.md) ·
[design decisions](LLM_Project/Project/moe-cache/docs/decisions.md)

> **In one line:** we fine-tuned only the routers of Gemma 4 26B-A4B, 0.043% of its parameters. On an 8 GB GPU
> that holds 29 of 128 experts per layer, the trained routers need **4.6× fewer expert copies** from host memory.
> That beats what the best possible eviction rule achieves with the original routing. On real hardware, in the
> live demo's standard setting (LRU, 29 slots, the LeetCode "Two Sum" coding question), **generating the answer
> took 300 s instead of 372 s**. The cost is 4.7 points of pass@1 on LiveCodeBench, almost all of it on hard
> problems.

### 1. The problem

Gemma 4 26B-A4B is a mixture-of-experts (MoE) model. Each of its **30 layers** has **128 experts**, and a learned
router sends every token to **8** of them.

| Quantity | Value |
|---|---|
| Parameters in total / active per token | 25.23 B / 3.82 B |
| Routed experts (3,840 in all) | 22.84 B parameters, 93.5% of each layer's weights |
| Shared weights (attention, dense MLP, embeddings, routers) | 2.40 B parameters, kept on the GPU |
| One expert in Q4_0 (3 × 2816 × 704 parameters) | 3.19 MiB |
| One cache slot in every layer | 95.7 MiB |

On an **8 GB GPU** the shared weights, the memory already in use and a 1.6 GB reserve leave room for

$$k = \left\lfloor \frac{\text{VRAM budget} - \text{in use} - \text{reserve}}{\text{layers} \times \text{bytes per expert}} \right\rfloor = \mathbf{29}$$

experts per layer: 870 in total, 22.7% of all experts, taking 2.71 GiB. An expert the router picks that is not on
the GPU must first be copied over PCIe. That copy is a **miss**, or **transfer**. With the original routers and
FIFO eviction, **37%** of the experts each token needs are misses. These copies, not the arithmetic, set the speed
of offloaded inference.

There are two ways to reduce the misses:

1. **Better eviction:** keep the right 29 experts on the GPU. This never changes the model's output, but it is
   bounded by Belady's rule (evict the expert needed furthest in the future), which requires knowing the future.
2. **Different routing:** fine-tune the routers so that the experts they pick are cheaper to serve. This can go
   below the Belady bound, but it changes the model, so quality has to be measured.

**Sticky vs predictable.** The simplest cache-friendly router is a *sticky* one, which keeps reusing the same
experts. That makes LRU look good but starves tokens of the specialised experts they need. We aim instead for
*predictable* routing. The router may switch experts as the context changes, as long as the switches follow a
pattern that a lookahead predictor can forecast. Prefetching and eviction can then plan around those switches.

### 2. Setup

| | |
|---|---|
| Model | Gemma 4 26B-A4B, QAT Q4_0 GGUF: 30 layers (25 sliding-window, 5 global attention), 128 experts, top-8 |
| Cache | 29 slots per layer, 870 in total |
| Benchmark | LiveCodeBench v6 with thinking on (3,072-token thinking budget); the generated code is executed against the private tests |
| Splits | disjoint eval / dev / train sets of 150 / 101 / 803 problems; 65 problems per split were traced (compute limit) |
| Hardware | Kaggle 2×T4 for tracing and training; a local RTX 5050 Laptop GPU (8 GB) with Ollama for the final generations; an RTX 5060 Laptop GPU for copy timing; 50–60 GPU hours in total |
| Metrics | expert transfers per answer (recorded routes replayed through the cache simulator); pass@1 for quality |

**Traces.** For every generated answer we record the 8 experts picked at each token and layer, the top-32 router
logits and a compressed router input. Train and dev traces also store the original model's next-token
distribution (top-64 log-probs plus a tail bucket). That distribution is the teacher signal for router training.

**Cache simulator** (`moecache/sim/`). The simulator replays recorded routes through a per-layer cache, one event
per token and layer, under any eviction rule: FIFO, LRU, LFU, LFRU, MRS, Belady, Belady with limited lookahead,
and ProbBelady. The current token's own experts are never evicted. The simulator is unit-tested against
hand-worked cases, and the demo's JavaScript port reproduces its counts exactly.

### 3. Method

#### 3.1 Learned eviction: ProbBelady

A small MLP per layer predicts how likely each expert is to be used over the next c = 8 tokens, with a discount of
γ = 0.8 per token. Its inputs are the router input, the current router probabilities, a moving average of past
usage and the thinking/answer phase. **ProbBelady** evicts the resident expert with the lowest predicted score.
In other words, it is Belady's rule with the unknown future replaced by a forecast.

#### 3.2 Router training

**What is trained.** Only the routers are trained: per layer, the projection $A_l$ (128 × 2816), the input scale
$\sigma_l$ (2816) and the per-expert scale $s_l$ (128). That is 90 tensors and 10.9 M parameters, **0.043%** of
the model. The experts, attention, norms, embeddings and LM head stay frozen.

**Objective.**

$$\mathcal L = \mathcal L_{\text{KL}} + \lambda\,\mathcal L_{\text{miss}} + \mu\,\mathcal L_{\text{pred}} + \nu\,\mathcal L_{\text{util}}, \qquad \lambda=\mu=\nu=0.1$$

| Loss | What it does | How |
|---|---|---|
| $\mathcal L_{\text{KL}}$ | keeps the outputs | forward KL to the stored teacher distribution (top-64 tokens plus a tail bucket). It is the only term that back-propagates through the network, and the only one that trains $s_l$ |
| $\mathcal L_{\text{miss}}$ | lowers the expected miss | the routing probability on experts that are neither resident under the deployed cache nor protected: $\sum_e \pi_{t,l}(e)\,\mathbf 1[e\notin C_{t,l}]\,\mathbf 1[e\notin R_{t,l}]$. It is weighted per token and per layer. Its gradient is the closed form $c\,\pi_k(a_k-\bar a)$, checked with SymPy and autograd |
| $\mathcal L_{\text{pred}}$ | **makes routing predictable** (the new term) | a discounted cross-entropy that pulls the router's choices 1–8 tokens ahead towards the predictor's forecast made at token $t$: $\sum_j \gamma^{j-1}\,\mathrm{CE}(\hat q_{t,l},\,\pi_{t+j,l})$ |
| $\mathcal L_{\text{util}}$ | prevents routing collapse | a hinge that activates when a layer's usage entropy, averaged over the window, falls more than δ = 0.1 below the original model's |

The protections and weights used in these losses:

* **Rank gate $R$:** the original router's top 3 experts per token are never penalised.
* **Token gate $g_t$:** lowers the weight right after an uncertain token.
* **Layer weights $\omega_l$:** proportional to the misses a layer saves per unit of KL.

**Two gradient paths.** $\mathcal L_{\text{KL}}$ follows the long path, from the LM head back through every later
layer to the router weights. The three cache terms act directly on each router's softmax, within its own layer.
They need the cached set $C_{t,l}$ and the forecast $\hat P_{t,l}$, which are recomputed at every step but treated
as constants.

**One training step:**

1. Pick a random train trace and a random 1,024-token window in the original model's own answer (teacher forcing).
2. Run the prefix before the window without gradients, to fill the KV cache and record the student's routes.
3. Run the window forward with autograd.
4. Replay the student's own hard routes through the simulator (ProbBelady, 29 slots) to get $C_{t,l}$.
5. Run the frozen predictor to get $\hat P_{t,l}$.
6. Compute all four losses and call `backward()` once.

Windowing and checkpointing bring memory down from an estimated 40–80 GB for full back-propagation through a
4.7 K-token answer to **about 7 GB on one 16 GB T4**.

**Training loop.** Training alternates in three rounds, EM-style. At each round boundary we re-trace 40 sequences
with the current routers and refit the predictor. In between, the routers train against the frozen predictor.
Main run: 400 AdamW steps (learning rate 1e-4, cosine schedule, 50 warm-up steps, gradients clipped to norm 1.0),
4 sequences per step on 2×T4, spread over several Kaggle sessions.

**Deployment.** `eval_ours_ollama.py patch` writes the trained router tensors in place into the Q4_0 GGUF, with a
byte check. The patched model has the same shapes and no adapters, so any GGUF runtime (Ollama, for example) runs
it unchanged.

### 4. Results

The work ran in phases. Each phase ended with a go/no-go check (a *gate*) whose target was fixed before the run.

#### 4.1 Baseline and the eviction ceiling (Gates 1–2)

The baseline is the original model with FIFO on 150 eval problems: pass@1 **77.3%**, miss rate **37.1%**. That
means 89 of the 240 experts each token uses across all layers must be copied. 83% of answers hit the thinking
budget.

| Eviction rule (original routes) | Miss rate | vs FIFO |
|---|---|---|
| FIFO | 37.1% | 1.00 |
| LRU | 32.8% | 0.89 |
| LFRU (frequency + recency) | 28.6% | 0.77 |
| **ProbBelady** (learned) | **27.0%** | 0.73 |
| Belady (offline optimum) | 18.4% | 0.50 |

* With the original routing, even perfect eviction only halves the transfers. **Eviction alone is capped at 2×.**
* ProbBelady is the best online rule, with recall@8 of 0.40 for the next token's experts. It closes only
  **15.7%** of the LFRU → Belady gap, short of the 50% target, so Gate 2 was missed. It is still used as the
  deployed policy.
* Prefetching (15.3% of the gap closed) and demoting thinking-only experts when the answer starts (no change) did
  not help.
* **Going below 18.4% requires different routes.**

#### 4.2 Training-free routing (Phase 3)

The SMoE substitution rule swaps a non-resident expert for a resident one that scores almost as well. With a fixed
margin α = 0.2, it cut transfers from 293k to 193k per answer at unchanged pass@1 (75.0% vs 75.0%). This was only
a 4-problem smoke test; the per-layer calibrated variant did not finish within the last Kaggle session.

#### 4.3 Router training (Phase 4)

On dev traces, transfers under ProbBelady fell from 229k to **58k** per trace over training (3.95×). Over the same
run, output KL rose from 0.0001 to 0.018, and usage entropy fell from 4.21 to 3.39 nats: the layers use fewer
distinct experts, but routing does not collapse. 90% of the reduction came in the first round (by step 133).

#### 4.4 Final evaluation: trained vs original routers

The final evaluation used 65 eval problems: 260 answers from the original model (4 samples per problem) and 164
from the trained routers. Both were generated in stock Ollama, and their routes were replayed through the
simulator.

| Routers | Eviction | Transfers per answer | Miss rate |
|---|---|---|---|
| original | FIFO | 327,452 | 37.1% |
| original | LRU | 289,908 | 32.8% |
| original | ProbBelady | 238,260 | 27.0% |
| original | Belady (optimal) | 162,475 | 18.4% |
| trained | LRU | 80,645 | 8.9% |
| trained | **ProbBelady** | **62,857** | **7.0%** |
| trained | Belady (optimal) | 41,925 | 4.6% |

**Efficiency**

* The trained routers with ProbBelady need **4.6× fewer transfers** than the original routers with LRU (ratio
  0.217, 95% CI 0.209–0.225).
* They need **2.6× fewer** than the original routers with *perfect* eviction.
* Even with plain LRU (8.9%), the trained routes beat Belady on the original routes (18.4%).
* They use 87 distinct experts per layer per answer instead of 120.

**Quality**

| | Original | Trained |
|---|---|---|
| pass@1, all 65 problems | **81.9%** | **77.2%** |
| easy / medium / hard | 98.1% / 79.5% / 60.3% | 98.1% / 81.1% / 40.2% |
| answer truncated (1,536-token cap) | 14.6% | 18.7% |
| thinking budget hit (3,072) | 81.9% | 84.9% |
| finished but wrong | 0.8% | 0.0% |

* Pass@1 drops by **4.7 points** (paired 95% CI −9.7 to 0.0). That misses the ±3-point equivalence margin.
* Easy and medium problems are preserved, and every program the trained model finished was correct.
* The loss comes from hard problems (−20 points) and matches the rise in truncation. The trained answers run
  slightly longer (3,768 vs 3,679 tokens).

#### 4.5 Does the predictability term help? (Ablation, Gate 4)

We trained the same routers without $\mathcal L_{\text{pred}}$ (μ = 0), with other λ, μ and seed settings, and
rescored every checkpoint on all 130 dev traces (65 problems):

| Checkpoint (step) | Output KL | ProbBelady transfers | Belady | Gap / Belady | Entropy |
|---|---|---|---|---|---|
| original routing | 0.0001 | 240,004 | 163,468 | 0.468 | 4.24 |
| μ = 0, λ = 0.1 (133) | 0.0065 | 137,446 | 94,486 | 0.455 | 3.89 |
| μ = 0, λ = 0.1 (266, stalled) | 0.0066 | 136,801 | 94,869 | 0.442 | 3.90 |
| μ = 0, λ = 0.3, seed 0 (133) | 0.0100 | 109,261 | 75,501 | 0.447 | 3.79 |
| μ = 0, λ = 0.3, seed 1 (133) | 0.0098 | 108,262 | 74,719 | 0.449 | 3.78 |
| **μ = 0.1, seed 1 (133)** | **0.0108** | **77,008** | 51,716 | 0.489 | 3.56 |
| **μ = 0.1, main run (400)** | **0.0144** | **59,715** | 39,732 | 0.503 | 3.41 |
| μ = 0.3 (133) | 0.0252 | 48,480 | 32,119 | 0.509 | 3.30 |

* **The term pays off.** At matched output KL, μ = 0.1 needs **0.711×** the transfers of μ = 0 (95% CI
  0.707–0.715, paired bootstrap over problems), with fewer transfers on **65 of 65** problems. Interpolated to
  exactly equal KL, it is about 0.77×. The two seeds agree to within 1.9%.
* **Without it, training stalls.** With μ = 0, transfers stop improving after the first round (137.4k → 136.8k).
  A larger λ moves them further, but not as far as μ = 0.1 gets.
* **The mechanism we predicted was falsified.** We expected $\mathcal L_{\text{pred}}$ to help the online policy
  close the gap to Belady. Instead the gap, as a share of the Belady misses, *grows* with μ (0.45 → 0.50 → 0.51).
  $\mathcal L_{\text{pred}}$ lowers the inherent misses: it makes the routes cheaper for *any* cache. The method
  works, but not for the reason we proposed.

#### 4.6 From copies to time

**PCIe copy time.** We timed real 3.19 MiB Q4_0 expert copies from pinned host memory on an RTX 5060 Laptop GPU
(PCIe 5.0 ×8). Each took **179 µs** (18.7 GB/s) when 8 were copied back to back. Applied to the transfer counts
from §4.4:

| Configuration | Copied per answer | Copy time per answer | Per token |
|---|---|---|---|
| original routers, LRU | 970 GB | 51.9 s | 14.1 ms |
| original routers, Belady | 544 GB | 29.1 s | 7.9 ms |
| trained routers, ProbBelady | 210 GB | **11.2 s** | **3.0 ms** |

This counts copy time only; a real runtime overlaps copies with compute.

**Live demo on real hardware** ([demo_live/](LLM_Project/Project/demo_live/README.md)). The project's own
offloading engine ran on an 8 GB RTX 5050 Laptop GPU in the demo's standard setting: LRU eviction, k = 29 slots
per layer, and the LeetCode "Two Sum" coding question with a 1,024-token thinking budget and seed 0. Both models
solved it.

| | Original | Trained |
|---|---|---|
| **generation time (whole answer)** | **372.3 s** | **299.8 s** (1.24× faster, −19%) |
| tokens generated | 1,400 | 1,388 |
| expert misses per token | 78.3 | **27.6** (2.8× fewer) |
| cache hit rate | 67.4% | 88.5% |
| decode speed | 3.97 tok/s | 4.77 tok/s |
| prompt prefill | 14.9 s | 4.6 s |
| copied host → GPU | 377 GB | 137 GB |
| peak GPU memory | 6.83 GB | 6.92 GB |

The run files are `demo_live/runs/20261120-154250_original_lru_k29.json` and `20261120-155117_ours_lru_k29.json`.
Miss counts are deterministic for a given seed. Wall-clock times vary between sessions: an earlier pair of runs
with the same settings took 269 s and 227 s. The speed-up is smaller than the miss reduction because most of each
token's time is compute that the cache does not affect.

### 5. Discussion

**What held up**

* Training 0.043% of the parameters, anchored on output KL, reorganises routing so that a 22.7% cache serves it
  far better: 4.6× fewer copies, well past the 2× ceiling of any eviction rule on the original routes.
* The predictability term contributes about 23–29% fewer copies at equal KL, consistently across seeds and
  problems.
* The saving is real on hardware: on an 8 GB laptop GPU, the Two Sum answer took 300 s instead of 372 s, with
  2.8× fewer expert misses per token.
* Deployment needs only 90 patched tensors. Training fits in about 7 GB on a T4, and the patched model runs in
  stock Ollama.

**What did not**

* **Quality:** the method is not quality-neutral at this operating point. Hard problems lose about 20 points, in
  line with more truncation; long reasoning seems to need the original routing.
* **Mechanism:** the gap between online eviction and the optimum did not shrink. The trained routes are cheaper in
  themselves instead.
* **Predictor alone:** the learned lookahead beats hand-written eviction rules but closes only 15.7% of the gap to
  Belady.

**Beyond edge offloading.** Routing locality also matters in server inference:

* fewer all-to-all transfers, and hot-expert replication, under expert parallelism;
* smaller working sets in HBM-bound batched decoding;
* offloading cold experts to DRAM or CXL for 0.5–1 T-parameter models.

In large-batch serving, less diverse routing creates straggler GPUs, so it needs a load-balance guard such as
$\mathcal L_{\text{util}}$.

**Next steps**

1. Re-run hard problems with 6–8 K thinking tokens, and check whether the 27 truncated traces are loops or
   genuinely long answers.
2. Sweep gentler (λ, μ), or protect 4 experts instead of 3, to meet the ±3-point quality bar. Step 133 already
   gives 90% of the reduction.
3. Make the top-8 selection differentiable (straight-through, Gumbel-top-k or sparsemax). At present
   $\partial\mathcal L_{\text{KL}}/\partial z_e = 0$ for any expert outside the chosen 8.
4. Build a fused, asynchronous-prefetch Q4_0 kernel in llama.cpp, so that the 51.9 s → 11.2 s cut in copy time
   becomes tokens/s.
5. Try a stateful router that sees the cache and picks how many experts each token gets: fewer resident experts
   for routine tokens, more for pivotal ones.

**Scope.** Some planned work was not done because of time:

* Only 65 problems per split were traced.
* Of the training-free baselines, only fixed-α SMoE was evaluated.
* Beyond the μ ablation, the six other planned ablations and the trained baselines (ReMoE, Joint-Router, Temporal
  MoE) were not run; the baselines are implemented in the code.

### 6. What is in the project

| Part | What we built |
|---|---|
| [moe_offload/](LLM_Project/Project/moe_offload/README.md) | first pipeline: a PyTorch engine that offloads experts, with live FIFO/LRU/Belady slot caches; a GGUF reader and Q4_0 dequantisation; a LiveCodeBench grader; the 150-problem Kaggle FIFO baseline |
| [moe-cache/](LLM_Project/Project/moe-cache/README.md) | main library: cache simulator, eviction policies, lookahead predictor, routing rules (bias, PSR, SMoE, calibrated substitution, KL budget allocation), router training with the four losses, ReMoE and temporal baselines, paired statistics, unit tests |
| [moe-cache/kaggle/](LLM_Project/Project/moe-cache/kaggle/) | the 5-phase Kaggle pipeline on 2×T4 (tracing, predictor, router training, ablations, evaluation): every notebook saved with its outputs, plus the raw logs |
| [moe-cache/tools/](LLM_Project/Project/moe-cache/tools/) | gates, splits, timing of expert copies, dataset packing, local Ollama evaluation (GGUF patching), report and demo export |
| [notebooks/results.ipynb](LLM_Project/Project/notebooks/results.ipynb) | walk-through of every result from the saved outputs (no GPU, runs in seconds) |
| [reports/](LLM_Project/Project/reports/build_reports.py) | generates `WRITEUP.md` from a template, linking every number (172 read, 30 computed) to its source; `--check` runs 50 cross-checks |
| [demo/](LLM_Project/Project/demo/index.html) | browser replay of one real answer through the 29-slot cache, original vs trained routers, with FIFO/LRU/Belady (LRU: 267,906 vs 88,508 copies, 3.0×) |
| [demo_live/](LLM_Project/Project/demo_live/README.md) | live web demo: the model runs on the GPU, tokens stream in, and real misses, speed and memory are measured |
| [checkpoints.py](LLM_Project/Project/checkpoints.py) | downloads, verifies (SHA-256, CRC-32) and unpacks the 10.6 GB of checkpoints (trained routers, routing traces) from Google Drive |

Presentation material in [presentation/](LLM_Project/Project/presentation/):

* [final_deck/final_deck.pdf](LLM_Project/Project/presentation/final_deck/final_deck.pdf): the 33-slide final deck
  (the model, router training, results, discussion);
* [slides.pdf](LLM_Project/Project/presentation/slides.pdf), with per-speaker slides and word-for-word scripts in
  `speaker_1..3/` and the speaking plan in [SPEAKERS.md](LLM_Project/Project/presentation/SPEAKERS.md);
* [router_training.pdf](LLM_Project/Project/presentation/router_training.pdf): the four losses, their gradients
  and code, the trainable-parameter count and the training VRAM;
* [predictor_cache.pdf](LLM_Project/Project/presentation/predictor_cache.pdf): how the lookahead predictor is
  trained and scored, and how the simulator builds the cached set, with real values from a recorded trace.