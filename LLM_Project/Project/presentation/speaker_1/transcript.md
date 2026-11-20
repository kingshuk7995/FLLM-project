# Speaker 1: the problem, and what it looks like

**Slides 1–4** (`speaker_1/slides.pdf`), **WRITEUP.md §1**, **demo, part 1** · **about 6–7 minutes** · about 20% of the talk

How to use this script:

* Lines in `>` boxes are what you say. Everything else is a cue for you and is not read out.
* **Do:** lines are actions on the laptop: switching windows, clicking, scrolling.
* Pronunciation: **Gemma** (JEM-uh), **Belady** (BEL-uh-dee), **θ** = "theta", **KL** = "K-L".
* Before the talk (see `../SPEAKERS.md`), these should already be open: the slides, VS Code with the `Project`
  folder, `WRITEUP.md` in Markdown preview, and `demo/index.html` in a browser.

---

## Slide 1: Title (about 20 s)

> Good morning, everyone. We are Group 10, and our project is called "Predictable, not sticky: cache-aware routing
> for offloaded mixture-of-experts."
>
> I will explain the problem and show it in our demo. [Speaker 2] will walk you through our code, and [Speaker 3]
> will present our results.

---

## Slide 2: Problem Statement (about 1 min 45 s)

*Cue: start with the bullet points on the left.*

> We work with Gemma 4 26B, a mixture-of-experts model. Each of its 30 layers has 128 small feed-forward networks
> called *experts*, and a *router* picks just 8 of them for each token. So only about 4 billion parameters are
> active per token, but all 25 billion have to be stored somewhere. In the 4-bit format we use, one expert is about
> 3.2 megabytes.
>
> On an 8 GB GPU, they do not fit. There is room for only **29 of the 128 experts in each layer**, about 23 percent.
> The rest stay in CPU memory.
>
> So whenever the router picks an expert that is not on the GPU, we have to copy it over first. We call this a
> **miss**, or a **transfer**. With the original model and a simple first-in, first-out cache, **37 percent** of the
> experts a token needs are misses. These copies, not the arithmetic, are what make offloaded inference slow.

*Cue: point to the box on the right.*

> On the right, N is the total number of transfers: for every token and layer, the experts the router picked that
> were not already in the cache.
>
> There are two ways to make N smaller. One is a better *eviction policy*, P, which never changes the output. The
> other is to change the *router*, theta. That can save much more, but it changes the model, so we keep its outputs
> close to the original, measured by KL divergence, and we check the quality.

---

## WRITEUP.md, §1 (about 1 min)

**Do:** switch to VS Code. Show the preview of `WRITEUP.md`, scrolled to **"How the 29-expert budget breaks down"**.

> This is our report, WRITEUP.md. This box shows where the 29 comes from. Every number in the report is a link to
> the file and line it was read from.

**Do:** click the bold **29** in "Cache capacity". It opens `moe-cache/moecache/common.py` at line 23. (If it
does not jump to the line, press `Ctrl+G`, type `23` and press Enter.)

> The 29 is a constant shared by the whole project, here in common.py.

**Do:** press `Ctrl+P`, type `loader.py:289` and press Enter. Point to lines 290–294.

> And this is where it is computed, in the loader of our first pipeline: the 8 GB budget, minus the memory already in
> use, minus a 1.6 GB reserve, divided by the size of one expert slot across all 30 layers. That gives 29.

**Do:** switch back to the slides.

---

## Slide 3: Data pipeline (about 1 min)

*Cue: follow the boxes from left to right.*

> This is our data pipeline. We use LiveCodeBench version 6, a benchmark of coding problems, split into three
> separate sets: eval, dev and train. We traced 65 problems from each, because of our compute limits.
>
> Gemma writes an answer with thinking turned on, and we grade it by running the code against the tests.
>
> Then we replay the answer and record, at every token and layer, which 8 experts the router chose. For train and
> dev, we also store the original model's next-token probabilities, which are the teacher signal for training.

*Cue: point to the "Cache simulator" box.*

> Finally, a cache simulator replays these routes through 29 slots per layer, with any eviction rule, and counts the
> transfers. Because eviction never changes the output, one recorded answer lets us compare every rule fairly. We
> tune on dev and report final numbers only on eval.

---

## Slide 4: Live demo (about 30 s, then the demo)

> Now let me show you these misses in our demo. It replays one real answer, about 3,500 tokens long, and almost 90
> percent of it is thinking. I will focus on the left side, the **original** routers.

*Cue: point to the colour legend on the slide while saying the next line.*

> Each small square is one of the 128 experts of a layer. Green means needed and already on the GPU. Red means needed
> and copied in: a miss. A red outline means evicted to make room.

---

## Demo, part 1: the original routers (about 2 min)

**Do:** switch to the browser with `demo/index.html`. Scroll to **"Replay one answer"**. Leave the settings as they
are: **Layer 15**, **LRU**.

**Do:** press **Play**, let it run for about 5 seconds, then press **Pause**.

> This is layer 15 with an LRU cache. Look at the left panel: at each token, 8 squares light up. Most are green, but
> a few are red every time. Those are the copies.

**Do:** set **Speed** to **fast** and press **Play** again. Let it run to the end.

> For the whole answer, layer 15 alone needs **8,431 copies**, about 2.4 for every token.

*Cue: point to the chart "Copies so far on this layer" and its dashed line "thinking ends".*

> This chart shows *when*: the line climbs steadily, and about 90 percent of the copies happen during thinking.

**Do:** in **Layer**, choose **1**.

> And *where*: layer 1 needs over 14,000 copies, the worst of all 30 layers.

**Do:** in **Layer**, choose **15** again, then click **Belady (optimal)**.

> Belady's rule knows the whole future, so no eviction rule can do better. Even so, layer 15 still needs
> **4,665 copies**. Perfect eviction only halves the problem.

**Do:** scroll down to the table **"The whole answer, all 30 layers"**. Point to the "Original routers" column.

> Over all 30 layers, this one answer needs about **268 thousand copies** with LRU. That is about 77 of the 240
> experts every token needs. Even with optimal eviction, it is still 150 thousand.
>
> So eviction alone cannot solve this problem. We also have to change *which* experts the router picks. [Speaker 2]
> will now show you how our code does that.

**Do:** switch back to the slides, go to slide 5, and step aside for Speaker 2.

---

## Q&A notes (only if asked)

For anything about **training, the loss or the code**, say *"[Speaker 2] can answer that"*. For anything about
**results**, say *"[Speaker 3] can answer that"*.

| Question | Answer |
| --- | --- |
| What is a mixture-of-experts model? | A model where each layer has many small sub-networks (experts) and a router chooses a few of them for each token, so only a small part of the model runs per token. |
| Why exactly 29 experts per layer? | The 8 GB budget, minus the memory already in use and a 1.6 GB reserve, divided by 30 layers × 3.19 MB per expert slot (`moe_offload/loader.py`, lines 290–294). |
| What is pass@1? | The share of answers that pass all the test cases on the first try. |
| What does "replay the answer" mean? | We feed the finished answer back into the model, token by token (teacher forcing), to record which experts the router picks. |
| Why LiveCodeBench? | The answers can be checked by running the code, and with thinking on they are thousands of tokens long, so they put a lot of pressure on the cache. |
| Why only 65 problems per set? | Compute. Tracing and training ran on Kaggle's free 2× T4 GPUs. |
| Are the demo's numbers real? | Yes. They are the recorded routes of a real answer. The page's simulator gives exactly the same counts as our Python simulator, and the table shows a check mark for each. |
| Why are some layers worse than others? | We did not analyse the cause layer by layer. What we can say is that in this answer the first and the last layers need the most copies. [Speaker 3] shows how much each layer improves. |
| What is FIFO? What is LRU? | FIFO evicts the expert loaded earliest. LRU evicts the expert used least recently. |
