# Presentation: who says and shows what

About **34 minutes** in total (28 minutes of speech plus demo and code navigation): slides, a code tour in VS Code, and the live demo, then Q&A. Present from the full
deck, `slides.pdf` (19 slides). Each speaker's folder holds their own slides, numbered as in the full deck, and their
word-for-word script. The script marks what to say (`>` boxes), what to do on the laptop (**Do:**), and answers to
likely questions.

| Speaker | Slides | What they cover | Shows | Time | Share |
| --- | --- | --- | --- | --- | --- |
| 1 | 1–4 | the problem, where 29 slots comes from, the data pipeline | WRITEUP.md §1, `loader.py`; **demo part 1**: the original routers' misses, where and when | ~6.5 min | 20% |
| 2 | 5–9 | repository, simulator, router hooks, predictor, loss, training loop, Kaggle phases, deployment | code tour: `moe_offload/`, `sim/cache.py`, `tests/test_sim.py`, `gemma4_router.py`, `predict/`, `losses.py`, `train_router.py`, `decisions.md`, `eval_ours_ollama.py` | ~13.5 min | 40% |
| 3 | 10–19 | evaluation method, all results and their interpretation, limitations, reproducibility; leads Q&A | `eval/stats.py`, training log; **demo part 2**: the improved version; `results.ipynb` | ~13.5 min | 40% |

The speaker shares come from the spoken word counts (about 3,800 words: 750 / 1,520 / 1,540), with the demo and code navigation
time added.

## Handoffs

Fill in the names in the scripts, where they say `[Speaker 2]` / `[Speaker 3]`.

* After the demo, Speaker 1: *"…[Speaker 2] will now show you how our code does that."*
* End of the code tour, Speaker 2: *"…[Speaker 3] will now show what it achieved."*
* End of slide 19, Speaker 3: *"Thank you for listening. We are happy to take your questions."*

## Set up before the talk (one laptop)

1. **Slides:** `presentation/slides.pdf`, full screen.
2. **VS Code** with the `Project/` folder open. `WRITEUP.md` in Markdown preview (`Ctrl+Shift+V`). Open as tabs the
   files listed at the top of each speaker's script. To jump to a line: `Ctrl+P`, then `file.py:LINE`.
3. **Browser:** `demo/index.html` (double-click it; it needs internet only for its fonts). Leave it at **Layer 15**,
   **LRU**, scrolled to "Replay one answer".
4. **Zoom:** VS Code at about 150% (`Ctrl+=`) so code is readable from the back of the room. Use `Alt+Tab` to switch
   windows.
5. Rehearse the demo clicks once: Play / Pause, Speed, Layer, and the FIFO / LRU / Belady buttons.

Nothing needs to be run live. The demo and every file shown are in the repository; the checkpoints are not needed.

## Q&A routing

* Problem setup, the demo's first half → Speaker 1.
* Code, simulator, predictor, loss, training, Kaggle, deployment → Speaker 2.
* Results, statistics, quality, ablation, timing, limitations → Speaker 3.

Speaker 1 can pass any technical question to the others.

## Files in this folder

| File | What |
| --- | --- |
| `slides.tex`, `slides.pdf` | the full deck |
| `speaker_<n>/slides.pdf`, `speaker_<n>/transcript.md` | each speaker's slides and script |
| `build_speaker_decks.py` | rebuilds `slides.pdf` and the three speaker PDFs (xelatex, MiKTeX preferred). To move a slide, change `SPEAKERS` at its top |
| `router_training.tex`, `router_training.pdf` | the four losses with their math and code, where each is back-propagated, the trainable-parameter count and the training VRAM; background for Speaker 2's Q&A |
| `demo_layer_stats.js` | `node presentation/demo_layer_stats.js` prints the per-layer demo numbers quoted in the scripts, using the demo's own simulator |
