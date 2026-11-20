# Speaker 2: the repository and the method

**Slides 5–9** (`speaker_2/slides.pdf`) plus a **code tour in VS Code** · **about 13–14 minutes** · about 40% of the talk

Lines in `>` boxes are spoken; *Cue:* lines are reminders; **Do:** lines are actions on the laptop. To open a file
at a line in VS Code: `Ctrl+P`, type `file.py:LINE`, Enter. Symbols: **λ** lambda, **μ** mu, **ν** nu, **γ** gamma,
**π** pi.

Files you will open, in order (open them as tabs before the talk):
`moe_offload/kaggle/lcb_results/summary.json`, `moe_offload/expert_cache.py`, `moe-cache/moecache/sim/cache.py`,
`moe-cache/tests/test_sim.py`, `moe-cache/moecache/model/gemma4_router.py`, `moe-cache/moecache/predict/predictor.py`,
`moe-cache/moecache/predict/dataset.py`, `moe-cache/moecache/train/losses.py`, `moe-cache/moecache/train/teacher_cache.py`,
`moe-cache/moecache/train/train_router.py`, `moe-cache/docs/decisions.md`, `moe-cache/README.md`,
`moe-cache/tools/eval_ours_ollama.py`.

---

## Slide 5: Architecture, the repository (about 1 min)

> Thank you. Before the method, here is how the repository is organised, because we will point to these files all
> the way through.
>
> There are two pipelines. On the left, `moe_offload` is our **first pipeline**. It actually runs Gemma with the
> experts offloaded and a real GPU cache, and it produced our baseline. On the right, `moe-cache` is the **main
> project**: the simulator, the predictor, router training, and the five Kaggle phases.
>
> Around them are the report, WRITEUP.md, a notebook that recomputes every result without a GPU, and the demo you
> just saw. Every run is saved with its outputs in `kaggle/` and `runs/`. And `docs/decisions.md` logs every design
> decision and the reason for it.

---

## Code tour 1: the baseline and the simulator (about 2 min 30 s)

**Do:** switch to VS Code. Open `moe_offload/kaggle/lcb_results/summary.json`.

> This is our starting point. The first pipeline ran the original model on 150 eval problems on Kaggle: pass@1
> 77.3 percent, with a FIFO miss rate of 37.1 percent.

**Do:** open `moe_offload/expert_cache.py` at line 128 (`SlotBook`).

> In that pipeline the cache is real. `SlotBook` holds the expert slots on the GPU, and `access_step` loads the
> experts each token needs. But running the model live for every eviction rule and every router would take far too
> long. So the main project replaces it with an **offline simulator**.

**Do:** open `moe-cache/moecache/sim/cache.py` at the top.

> The docstring gives its rules, and they copy the live cache exactly. An *event* is one token at one layer. Hits are
> counted against the cache at the start of the event. Every needed expert that is missing is loaded. And an expert
> the current token needs is never evicted.

**Do:** go to line 311 (`_victim`).

> The key design choice is this function. Every eviction rule is just a different *priority* for the same victim
> search. FIFO uses insertion time, LRU the time of last use, LFRU frequency divided by age. Belady, at line 335,
> uses the next use, which is the future. And the last branch, line 343, is our ProbBelady, which uses the
> predictor's score. Because all rules share one compiled kernel, they cannot drift apart.

**Do:** open `moe-cache/tests/test_sim.py` at line 170.

> How do we know the simulator is right? This test replays the baseline's 150 recorded answers and reproduces the
> FIFO misses the live engine stored, **exactly**, on every trace. Other tests check hand-worked cases, and that
> Belady is never worse than any other rule.

---

## Code tour 2: recording the routes (about 1 min)

**Do:** open `moe-cache/moecache/model/gemma4_router.py` at line 49 (`HookedRouter`).

> To record routes, we re-implemented Gemma's router as a drop-in replacement with hooks. With no override,
> `forward` does the same arithmetic as the original. A test checks that it matches bit for bit. `_capture` stores,
> for each token and layer, the top-8 experts, the top-32 router logits, and a compressed 64-number projection of the
> router input that the predictor later uses.
>
> These sizes were a constraint, not a choice: Kaggle keeps only 20 GB of output, which is logged in
> decisions.md. The same `select` hook is what lets us change the routing during generation.

**Do:** switch back to the slides, slide 6.

---

## Slide 6: Architecture, with the predictor in code (about 3 min)

> Now the method, and the idea in our title. One way to cut misses is *sticky* routing: force the router to keep
> the same experts token after token. That makes any cache look good, but it starves tokens of the experts they
> need. We want *predictable* routing instead. The router may still switch experts, as long as the switch can be
> forecast early enough to keep the right experts on the GPU.
>
> The key design choice is that **we train only the routers**. The experts and attention layers stay frozen. Each
> router is just a projection from the hidden state to 128 expert scores, plus scales.
>
> The frozen model gives the hidden state h, the router turns it into routes, and the cache simulator replays them
> through 29 slots per layer, with the eviction policy we will deploy.
>
> That policy is **ProbBelady**. Belady's rule evicts the expert needed furthest in the future. ProbBelady replaces
> the future with a forecast: evict the expert least likely to be used in the next 8 tokens.

**Do:** switch to VS Code, `moe-cache/moecache/predict/predictor.py`.

> The forecast comes from this predictor: one small MLP shared by all 30 layers, with a layer embedding. Its inputs
> are the projected router input, the router probabilities, a fast and a slow moving average of past usage, and
> whether we are thinking or answering. The skip terms on line 29 matter. Our first version, without them, was worse
> than LFRU. With them, the predictor starts out as a frequency and recency rule and learns to improve on it.

**Do:** open `moe-cache/moecache/predict/dataset.py` at line 30 (`future_target`).

> Its target is how often each expert is used over the next 8 tokens, discounted by gamma, 0.8.

**Do:** open `moe-cache/moecache/sim/cache.py` at line 300 (`_score_of`).

> One detail keeps the simulation honest. At token t, ProbBelady reads the forecast made at token t, which uses only
> that token's router input and past usage. When one cache is shared across layers, a layer that has not been routed
> yet gets the previous token's forecast, at line 304. Only Belady sees the future, and only as the bound.

**Do:** switch back to the slides.

> Training alternates in rounds, three in total. When the routers change, the predictor trained on the old routes is
> out of date. So at the start of each round we refit it on fresh routes from the current routers.

---

## Slide 7: The learning objective (about 2 min 30 s)

> The loss has four terms. The idea is: keep the outputs, change the routes.
>
> First, **L-KL**: the KL divergence from the original model's stored next-token distribution. Routes are free to
> change, as long as the output does not.
>
> Second, **L-miss**, the expected miss. We simulate the router's own routes through the deployed cache to find the
> experts that are resident on the GPU, and penalise the routing probability on experts that are *not*.
>
> Third, **L-pred**, our new term. At token t the predictor forecasts, as P-hat, which experts will be needed.
> L-pred is a cross-entropy that pulls the router's actual routing over the next 8 tokens toward that forecast. So
> routing becomes easier to foresee: predictable, rather than sticky.
>
> Fourth, **L-util**: a hinge penalty if a layer's usage entropy drops too far below the original's, so the router
> cannot collapse onto a few experts.
>
> Two gates protect quality. The original router's top 3 experts for a token are never penalised. And a token gate:
> right after a step where the model was uncertain, we push less on routing.
>
> The miss term is also weighted per layer. These weights come from Phase 3, where we measured, for each layer, how
> many misses we save per unit of KL. Layers where misses are cheap to remove weigh more. [Speaker 3] will show that
> this is visible in the demo.

**Do:** switch to VS Code, `moe-cache/docs/decisions.md` at line 13.

> We also checked novelty. One paper, Joint Router Adaptation, already has a one-token predictability term. This
> table lists our differences: an 8-token horizon, resident sets from the real deployed policy, only the routers
> trained, and the gates. So our ablation tests whether *this* version of the term helps.

**Do:** switch back to the slides.

---

## Slide 8: Contribution Code, the loss terms (about 1 min)

> This is our code for the two cache terms, from `losses.py`.
>
> In `expected_miss`, pi is the routing probability, tokens by layers by experts. We keep only experts that are not
> resident and not in the original top 3, sum over experts, weight by layer and token gate, and average.

*Cue: move to the second function.*

> In `predictability`, we first normalise the predictor's scores into a distribution. We found we needed this:
> without it the term was millions of times larger than the KL term. Then, for each lookahead j from 1 to 8, we
> take the forecast made j tokens earlier and the log routing probability now, and compute their cross-entropy. The
> `.detach()` matters: the forecast is a fixed target, so the gradient flows only into the router.

---

## Slide 9: Contribution Code, one training step (about 1 min)

> And this is one training step, from `train_router.py`. The first line is the KL term against the teacher.
>
> Then we run the student's own routes through the deployed policy. `predict_trace` gets the predictor's scores, and
> `simulate` replays the routes with ProbBelady and records which experts are resident at every step. That mask is a
> constant in the loss: we do not backpropagate through the simulator.
>
> Next, we compute the router probabilities pi on detached inputs, so these terms train only the routers. At the
> bottom, the four terms are combined. The same step also implements the ReMoE, Joint-Router and Temporal
> baselines, although we did not have time to train those.

---

## Code tour 3: training, the Kaggle phases and deployment (about 2 min)

**Do:** switch to VS Code, `moe-cache/moecache/train/train_router.py` at line 388.

> Around that step is the training loop. Here are the three rounds. At each round boundary we refit the predictor,
> at line 399, and evaluate on dev traces.

**Do:** go to line 452 (`assert_no_eval_leak`).

> And this assertion stops training if any eval problem appears in the training data.

**Do:** open `moe-cache/docs/decisions.md` at line 35.

> Memory was the hard constraint. Backpropagating through a whole 4,700-token answer would need 40 to 80 GB. So we
> backpropagate through a 1,024-token window, with activation checkpointing. That fits in under 10 GB on one T4. Each
> T4 trains on its own sequences, and the gradients are averaged between the two GPUs.

**Do:** open `moe-cache/README.md` and scroll to **"Kaggle run order"**.

> The whole project runs as five phases on Kaggle, from `pipeline.py`. Each phase ends with a *gate*: a target we set
> before the run, which decides whether to go on. Phase 1 records the traces, Phase 2 trains the predictor,
> Phase 3 measures each layer's sensitivity, Phase 4 trains the routers, and Phase 5 evaluates.

**Do:** open `moe-cache/tools/eval_ours_ollama.py` at the top, then line 67 (`write_routers`).

> Finally, deployment. The trained routers change only three small tensors per layer. This tool writes them into a
> copy of the model file, then compares every byte with our checkpoint. That model runs in a standard Ollama, at
> full speed, which is how we generated the final answers.
>
> So that is the method and the code. [Speaker 3] will now show what it achieved.

**Do:** switch back to the slides, go to slide 10, and step aside for Speaker 3.

---

## Q&A notes

| Question | Answer |
| --- | --- |
| Why train only the routers? | They are a tiny part of the model, the experts and attention stay exactly as trained, and the result drops into the original GGUF file and runs in Ollama unchanged. |
| How do you get gradients through a discrete cache? | We don't. The simulator gives the resident sets, which are treated as constants. The gradient flows through the router probabilities π only (`expected_miss` is linear in π). |
| Why a simulator instead of the real engine? | Eviction does not change the output, so one recorded trace scores every rule. It is much faster, and `tests/test_sim.py::test_fifo_matches_report_exactly_on_every_trace` shows it matches the live cache exactly (that test needs the `baseline_traces` checkpoint; without it, it is skipped). |
| Is the simulation causal? | Yes. Belady is the only rule allowed to see the future, as the offline bound. ProbBelady's score at token t is computed from that token's router input and past usage; with one cache shared across layers, layers not yet routed at t use the previous token's forecast (`sim/cache.py`, lines 300–307). |
| Why EM-style rounds? | When the routers change, the predictor trained on the old routes goes stale, so we refit it on 40 fresh traces before training further. |
| What is recall@8 = 0.40? | Of the experts the next token actually uses, 40% are in the predictor's top 8. |
| Why normalise L_pred? | The forecast is multi-label and sums to about the number of experts used. Without normalising, the term was about 300 against an L_KL of about 1e-4 (`docs/decisions.md`, line 55). Normalising makes it a cross-entropy and keeps the gradient direction. |
| Where do the layer weights come from? | Phase 3: for each layer, misses saved per unit of KL, from `routing/allocate_kl.py`, `layer_weights_from_allocation` (mean 1, clipped to 0.1–10). They are stored in `kaggle/data/layer_weights.json`. |
| Hyperparameters? | λ = μ = ν = 0.1, 400 AdamW steps, lr 1e-4 with a cosine schedule and 50 warm-up steps, 4 sequences per step, 1,024-token windows, 3 rounds, c = 8, γ = 0.8, r0 = 3 (`kaggle/data/router_config.yaml`). |
| How do you know the hooked router is correct? | `tests/test_hooks.py::test_hooks_without_override_are_exact` compares it with the transformers implementation bit for bit. |
| What exactly is "sticky" routing? | Forcing the router to keep the same experts token after token. Predictable routing may switch, as long as the switch can be forecast. |
