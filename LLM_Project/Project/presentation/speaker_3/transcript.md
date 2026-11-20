# Speaker 3: results, the improved demo, and what they mean

**Slides 10–19** (`speaker_3/slides.pdf`), **demo, part 2**, **WRITEUP.md §4–6** · **about 13–14 minutes** · about 40%
of the talk

Lines in `>` boxes are spoken; *Cue:* lines are reminders; **Do:** lines are actions on the laptop. Symbols: **μ** mu,
**λ** lambda. You also lead the Q&A at the end.

Files you will open (as tabs before the talk): `WRITEUP.md` (preview), `moe-cache/moecache/eval/stats.py`,
`moe-cache/kaggle/data/router/ours/metrics.json`, `demo/index.html` (browser), `notebooks/results.ipynb`.

---

## Slide 10: Benchmark Methods and Evaluation (about 1 min 30 s)

> Thank you. Before the numbers, here is how we measure them. Every method is scored on the same recorded routes,
> with 29 slots per layer.
>
> We compare against hand-written eviction rules: FIFO, LRU, LFU, LFRU, which combines frequency and recency, and
> MRS. Belady is the offline optimum: no eviction rule can beat it on the same routes. We also implemented SMoE, a
> training-free rule that swaps a near-tied expert that is not on the GPU for one that is. And our key ablation is
> the same training with mu equal to zero, so without L-pred, matched on KL, with two seeds.

*Cue: point to the metrics table.*

> Our main metric is transfers per answer. For quality we use pass@1, and we compare the two models *paired by
> problem*.

**Do:** switch to VS Code, `moe-cache/moecache/eval/stats.py`.

> This is the statistics code. We resample problems 10,000 times to get a 95 percent confidence interval for the
> difference. And we call the models equivalent only if that whole interval lies within plus or minus 3 points, at
> line 29.

**Do:** switch back to the slides.

---

## Slide 11: Results, eviction alone (about 1 min 15 s)

> First question: how far can eviction alone go with the original routes?
>
> FIFO misses 37.1 percent of the experts, LRU 32.8 and LFRU 28.6. Belady, the optimum, is at 18.4 percent. So
> perfect eviction would halve the transfers, and the best hand-written rule gets less than half of the way there.
>
> Our ProbBelady, in orange, reaches 27.0 percent, better than every hand-written rule. But our Gate 2 target was to
> close 50 percent of the gap from LFRU to Belady, and it closed only 15.7 percent. The predictor finds only 40
> percent of the next token's experts in its top 8. Forecasting 8 out of 128 experts is hard, and that limits how
> close an online rule can get to Belady.
>
> We report that gate as missed. ProbBelady is still the best online rule we have, so we kept it as the deployed
> policy. The more important lesson is that eviction is capped at 2 times. To go further, the routes themselves had
> to change.

---

## Slide 12: Results, trained routers (about 1 min 45 s)

> And this is what changing the routes achieved. 65 eval problems, generated in Ollama, with the routes replayed
> through the simulator.
>
> The original routers with LRU need about 290 thousand transfers per answer. Our trained routers with ProbBelady
> need about 63 thousand. That is **4.6 times fewer**, with a 95 percent confidence interval of 4.4 to 4.8.
>
> More importantly, this goes well past the eviction limit. Even with optimal Belady, the original routes need 162
> thousand, and we are 2.6 times below that. With plain LRU, our routers already reach an 8.9 percent miss rate,
> lower than perfect eviction on the original routes, at 18.4 percent.

**Do:** switch to VS Code, `moe-cache/kaggle/data/router/ours/metrics.json`.

> This file is the training log on dev traces. At step 0 we have 229 thousand transfers. By step 133, the end of the
> first round, 76 thousand, and at step 400, 58 thousand. So 90 percent of the gain came in the first round. Over the
> same steps the output KL rose from almost zero to 0.018, and usage entropy fell from 4.2 to 3.4. The routers use
> fewer experts, but they do not collapse: 87 distinct experts per layer per answer, against 120 before.
>
> Now let us see this in the demo.

---

## Demo, part 2: the improved version (about 3 min)

**Do:** switch to the browser, `demo/index.html`, section **"Replay one answer"**. Set **Layer 15** and click **LRU**.
Make sure **Speed** is **fast**, then press **Play** and let it run to the end.

> Same answer, same layer, same LRU cache as before, but now look at the right panel: our **trained** routers. There
> is much less red. Layer 15 now needs **4,827** copies instead of 8,431.

*Cue: point to the two lines in the chart.*

> In the chart, the orange line rises much more slowly than the blue one, from the very first tokens.

**Do:** in **Layer**, choose **27**.

> But the gain is not the same everywhere. At layer 27 it drops from almost **12,000 to 1,490**: 8 times fewer. Middle
> layers improve about 2 times, and the last layers 6 to 8 times.
>
> This matches the per-layer weights [Speaker 2] described. The last layers got the highest weights, up to twice the
> average, because their misses were cheapest to remove in KL. Across the 30 layers of this answer, the rank
> correlation between a layer's weight and its improvement is 0.73. That is one answer, so we read it as an
> observation, not a proof.

**Do:** click **Belady (optimal)**, still on layer 27.

> Even perfect eviction on the original routes needs **6,835** copies here. Our routers with plain LRU needed 1,490.
> No eviction rule can get that, because it comes from the routes themselves.

**Do:** scroll down to the table **"The whole answer, all 30 layers"**.

> Over the whole answer: with LRU, 268 thousand copies become 89 thousand, 3 times fewer. With Belady, 150 thousand
> become 47 thousand. The last column checks every count against our Python simulator, and they all match.
>
> This one answer gives 3 times under LRU. The headline 4.6 is the average over 65 problems, and it uses ProbBelady
> for our routers, which this page does not simulate.

**Do:** scroll down to the bar chart under **"Results"** and hover one bar.

> Every number on this page also shows the file and line it came from.

**Do:** switch back to the slides, slide 13.

---

## Slide 13: Results, quality (about 1 min 15 s)

> Now the cost. Overall pass@1 drops from 81.9 to 77.2 percent, a drop of 4.7 points. The paired 95 percent interval
> goes from minus 9.7 to zero. The whole interval is not within 3 points, so by our own rule the trained routers are
> **not** quality-equivalent.

*Cue: point to the four pairs of bars.*

> By difficulty: easy problems are unchanged at 98.1 percent, and medium ones are about equal. Hard problems drop by
> 20 points, from 60 to 40 percent. Answers are also a little longer, and more often cut off at the token limit:
> 18.7 percent against 14.6.
>
> Our reading is that hard problems need long, careful reasoning, and that reasoning depends most on the routing the
> model was trained with. A KL of 0.018 is small per token, but small changes can add up over thousands of tokens.
> Either way, the operating point we chose is too aggressive for hard problems.

---

## Slide 14: Results, does the predictability term help? (about 2 min)

> Next, our central question: does the new term, L-pred, actually help? We trained the same routers with mu equal to
> zero, and rescored every saved router on all 130 dev traces.
>
> The x-axis is output KL, how far the model drifts from the original. The y-axis is transfers. Blue is the
> original, green is mu equal to zero, orange is mu above zero. Lower is better.
>
> At about the same KL, L-pred gives **0.71 times the transfers**, with a confidence interval of 0.707 to 0.715, and
> fewer transfers on **all 65 of 65 problems**. At exactly equal KL it is about 0.77. Two seeds agree within 2
> percent. And without L-pred, training stalls after the first round: the two green points at steps 133 and 266 sit
> on top of each other.
>
> But here is the honest part. We expected L-pred to shrink the gap between our online ProbBelady and optimal Belady.
> We measure that gap as a share of Belady's own misses. It does *not* shrink. It grows with mu, from about 0.45 to
> 0.50 and 0.51.
>
> So L-pred works, but through a different mechanism. Even Belady's misses fall: the routes become cheaper for *any*
> cache, not easier for our cache to follow. Our reading is that pulling the routing toward a forecast concentrates
> it on experts that are already in use. The method passes, but the mechanism test of Gate 4 fails, and we report
> both.

**Do (optional, if time allows):** switch to `WRITEUP.md` §4.7, show the table, and click one number to show its
source in `kaggle/data/eval_dev/summary.json`. Then switch back.

---

## Slide 15: Results, copy time on a real GPU (about 1 min)

> To turn these counts into time, we timed real-size expert copies, 3.2 megabytes each, from pinned memory on an
> RTX 5060 laptop GPU. That is `tools/time_expert_copy.py`. Each expert takes **179 microseconds**, about 18.7
> gigabytes per second.
>
> Per answer, the original routers with LRU copy 970 gigabytes: 52 seconds of copying, or 14 milliseconds per token.
> Even optimal eviction needs 29 seconds. Our trained routers copy 210 gigabytes: 11 seconds, or 3 milliseconds per
> token.
>
> This is copy time only. A real runtime overlaps copies with compute, so it is the transfer part of decoding time,
> not end-to-end speed.

---

## Slide 16: Results, what worked and what did not (about 1 min)

> To sum up what worked: training only the routers, anchored on the output KL, lets a cache with less than a quarter
> of the experts serve routing far better. That gives 4.6 times fewer copies, well below any eviction rule. And
> L-pred is a real part of it: 23 to 29 percent fewer copies at equal KL, across seeds and problems.
>
> The limitations: it is not quality-neutral, since hard problems lose 20 points. The mechanism was not the one we
> predicted. The learned predictor alone closes only 15.7 percent of the gap to Belady. And our scope was limited:
> 65 problems per split. We built the ReMoE, Joint-Router and Temporal baselines but did not have time to train
> them, and six further ablations were not run. Section 6 of WRITEUP.md lists exactly what was and was not done.

---

## Slide 17: Conclusion (about 1 min 15 s)

> In conclusion: predictable, not sticky. Three numbers: **4.6 times** fewer expert copies; **0.71 times** the
> transfers from the predictability term at matched KL; and a **4.7 point** cost in pass@1, mostly on hard problems.
>
> Eviction alone is bounded by Belady, at 2 times better than FIFO. Changing the routes goes far below that bound.
> Only the routers change, so the trained model runs in standard Ollama.

**Do:** switch to VS Code and open `notebooks/results.ipynb`.

> Finally, everything is reproducible. This notebook recomputes every result from the saved outputs in seconds,
> without a GPU. The report is generated by `reports/build_reports.py`, and its check mode re-verifies all 50
> cross-checks against the source files. The 10.6 GB of weights and traces are fetched by `checkpoints.py`.

**Do:** switch back to the slides.

---

## Slides 18–19: References (about 15 s)

> These are the papers we built on, and the LiveCodeBench benchmark. Thank you for listening. We are happy to take
> your questions.

*Cue: go back to slide 17 (Conclusion) for the Q&A. Send method or code questions to Speaker 2 and problem-setup
questions to Speaker 1.*

---

## Q&A notes

| Question | Answer |
| --- | --- |
| Why 260 original answers but only 164 trained answers? | Both were generated locally in Ollama on one 8 GB laptop GPU. The original model got 4 samples per problem, and the trained routers got as many as time allowed. The comparison is paired by problem, with a bootstrap over problems, so different sample counts per problem are handled. |
| Why Ollama and not your own engine? | Our PyTorch engine ran at only 4–5 tokens/s on the two T4s (`moe-cache/kaggle/moecache-kaggle.log`), far too slow for hundreds of long answers. Ollama runs the same GGUF with the trained router tensors written in. |
| Is the 4.7-point drop significant? | The 95% CI is −9.7 to 0.0, so it is borderline. But it is clearly not inside the ±3-point equivalence margin, so we do not claim the quality is unchanged. |
| How would you recover quality? | Choose a lower-KL operating point: the step-133 checkpoint (90% of the saving), or a smaller λ and μ. We did not measure pass@1 for those, so it is future work. |
| If the relative gap grows, is ProbBelady useless? | No. The absolute gap shrinks a lot, because Belady's own misses fall even more. Only the gap *as a share of* Belady's misses grows. |
| Why does the demo show 3× and not 4.6×? | One answer, LRU against LRU. The 4.6× is the mean over 65 problems of original + LRU against trained + ProbBelady. Over 65 problems, LRU against LRU is 290k vs 81k, about 3.6×. |
| Why do the last layers improve most? | They had the highest loss weights (`kaggle/data/layer_weights.json`, up to 2.1× the mean), which came from Phase 3's misses-saved-per-KL. On the demo answer, the rank correlation of weight and improvement is 0.73. `node presentation/demo_layer_stats.js` prints the per-layer table and that number, using the demo's own simulator. |
| Fewer distinct experts: is that collapse? | No. Usage entropy fell from 4.21 to 3.39 nats, and L_util stops it falling further. 87 of 128 experts per layer are still used per answer. |
| Was the ablation fair? | Matched on KL, two seeds per side, and every saved router rescored on the same 130 dev traces. μ = 0.1 had fewer transfers on 65 of 65 problems. |
| Is this a real speed-up? | Not measured end to end. The copy timing turns transfers into copy seconds; a real runtime overlaps copies with compute. End-to-end timing was out of scope (WRITEUP §6). |
| What about SMoE? | With a fixed threshold, a 4-problem smoke test went from 293k to 193k transfers per answer at the same pass@1 (75%). The calibrated version did not finish in the last Kaggle session. |
