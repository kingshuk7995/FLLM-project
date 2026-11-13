"""Batched sampling with a per-sequence logical cache and an optional routing override.

Runs on the `resident` engine: all experts stay on the GPUs in Q4_0, with the layers split across the two T4s, and a
batch of sequences is decoded token by token. Every sequence has its own LogicalCache that the routing rules read,
so the outputs never depend on transfer timing. Prompt, budget forcing and sampling are the same as in the Ollama
pipeline (moe_offload/kaggle_lcb.py).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from ..common import (
    ANSWER_TOKENS,
    HF_REPO,
    K_SLOTS,
    TEMPERATURE,
    THINK_CLOSE,
    THINK_OPEN,
    THINKING_BUDGET,
    TOP_K,
    TOP_P,
    WRAP_UP,
    sample_seed,
)
from ..model.gemma4_router import mix_weights
from ..predict.dataset import EMA_BETAS
from ..routing import RoutingOverride
from ..sim.policies import LogicalCache

LCB_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will "
    "generate a correct Python program that matches the specification and passes all tests."
)
FMT_STARTER = (
    "### Format: You will use the following starter code to write the solution to the problem and enclose "
    "your code within delimiters.\n```python\n{starter}\n```\n\n"
)
FMT_STDIN = (
    "### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python "
    "program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
    "```python\n# YOUR CODE HERE\n```\n\n"
)


def build_prompt(tok, row):
    """Same prompt as moe_offload/kaggle_lcb.py, character for character."""
    q = f"### Question:\n{row['question_content']}\n\n"
    starter = (row.get("starter_code") or "").strip()
    q += FMT_STARTER.format(starter=starter) if starter else FMT_STDIN
    q += "### Answer: (use the provided format with backticks)\n\n"
    msgs = [{"role": "system", "content": LCB_SYSTEM}, {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=False)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(HF_REPO, local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1")


@dataclass
class GenConfig:
    name: str = "original"
    rule: str = "original"  # routing rule, a key of moecache.routing.RULES
    theta: object = None  # rule parameters: a dict, or a per-layer list (None switches a layer off)
    tau: object = None  # entropy gate on the normalised entropy, None = off
    policy: str = "lru"  # eviction policy of the logical cache: fifo | lru | prob_belady
    capacity: object = K_SLOTS
    router_ckpt: str = ""
    predictor: str = ""
    batch: int = 8
    think_budget: int = THINKING_BUDGET
    answer_tokens: int = ANSWER_TOKENS
    temperature: float = TEMPERATURE
    top_k: int = TOP_K
    top_p: float = TOP_P
    psr_top_n: int = 4
    mm_dtype: str = "fp16"


class PredictorRuntime:
    """Computes the lookahead predictor's features online, with the same definitions as predict/dataset.py."""

    def __init__(self, engine, net, B, phase):
        self.eng, self.net, self.phase = engine, net, phase
        self.ema = np.zeros((B, engine.L, 2 * engine.E), np.float32)  # fast channel, then slow channel
        self.last = np.zeros((B, engine.L, engine.E), np.float32)

    def update(self, layer, active, selected):
        """Update the usage EMA with the current selection (same as predict.dataset.ema_usage)."""
        for b, seq in enumerate(active):
            u = np.zeros(self.eng.E, np.float32)
            u[selected[b]] = 1.0
            for c, beta in enumerate(EMA_BETAS):
                a, b_end = c * self.eng.E, (c + 1) * self.eng.E
                self.ema[seq, layer, a:b_end] = (1 - beta) * self.ema[seq, layer, a:b_end] + beta * u

    @torch.inference_mode()
    def score(self, layer, active, normed, probs):
        """Predictor scores for the active sequences. Also kept in self.last for predictor-steered routing."""
        dev = next(self.net.parameters()).device
        feat = (F.linear(normed.float().to(dev), self.eng.state.feat_proj.to(dev)) * 32.0).round().clamp(
            -127, 127
        ) / 32.0
        v, i = torch.topk(probs.float().to(dev), k=32, dim=-1)
        dense = torch.zeros_like(probs.float().to(dev)).scatter(-1, i, v / v.sum(-1, keepdim=True))
        ema = torch.as_tensor(self.ema[active, layer], device=dev)
        ph = torch.as_tensor(self.phase(active), device=dev)
        sc = self.net.scores(feat, dense, ema, ph, torch.full((len(active),), layer, device=dev)).to("cpu").numpy()
        self.last[active, layer] = sc
        return sc


class Sequence:
    def __init__(self, item, close_id, forced_tail):
        self.item = item
        self.gen = torch.Generator().manual_seed(item["seed"])
        self.tokens = []
        self.phase = "T"
        self.think_used = 0
        self.ans_used = 0
        self.forced = []
        self.done = False
        self.budget_hit = False
        self.truncated = False
        self.close_id, self.forced_tail = close_id, forced_tail


class CacheHooks:
    """The engine's routing `select` hook: apply the rule (if any), then update the logical caches."""

    def __init__(self, engine, seqs_active, caches, override, runtime, cfg, records):
        (self.eng, self.active, self.caches, self.ov, self.rt, self.cfg, self.rec) = (
            engine,
            seqs_active,
            caches,
            override,
            runtime,
            cfg,
            records,
        )

    def __call__(self, layer, scores, probs, pes, ctx):
        if self.ov.rule is None:
            w, idx = torch.topk(probs, k=self.eng.K, dim=-1)
        else:
            idx, _ = self.ov(layer, scores, probs, pes, ctx)
        w = mix_weights(probs, idx, pes)
        active = ctx["active"]
        sel = idx.to("cpu").numpy()
        sc = None
        if self.rt is not None:  # EMA first (it includes token t), then the forecast
            self.rt.update(layer, active, sel)
            sc = self.rt.score(layer, active, self.eng.state.normed, probs)
        for b, seq in enumerate(active):
            miss = self.caches[seq].access(layer, sel[b], score=sc[b] if sc is not None else None)
            self.rec[seq].append((layer, miss, sel[b]))
        return idx, w


@torch.inference_mode()
def generate_batch(engine, tok, items, cfg: GenConfig, predictor=None, log=print):
    """Generate a batch. items: [{qid, sample, seed, prompt_ids}]; returns one result dict per item, in order."""
    L, E, K = engine.L, engine.E, engine.K
    B = len(items)
    close_id = tok.convert_tokens_to_ids(THINK_CLOSE)
    open_id = tok.convert_tokens_to_ids(THINK_OPEN)
    forced_tail = tok(WRAP_UP, add_special_tokens=False)["input_ids"] + [close_id]
    eos = {1, 106}
    seqs = [Sequence(it, close_id, forced_tail) for it in items]

    def phase_of(active):
        return np.array([0 if seqs[s].phase == "T" else 1 for s in active], np.int64)

    max_p = max(len(it["prompt_ids"]) for it in items)
    dev0 = engine.devices[0]
    ids = torch.zeros((B, max_p), dtype=torch.long)
    att = torch.zeros((B, max_p), dtype=torch.long)
    for b, it in enumerate(items):
        p = torch.tensor(it["prompt_ids"], dtype=torch.long)
        ids[b, -len(p) :] = p
        att[b, -len(p) :] = 1
    ids, att = ids.to(dev0), att.to(dev0)
    position = (att.cumsum(-1) - 1).clamp(min=0)

    st = engine.state
    st.reset()
    st.select, st.ctx = None, None
    st.capture_topk = True
    keep_top, st.capture_top_m = st.capture_top_m, 0
    keep_feat, st.feat_proj = st.feat_proj, None
    engine.set_mm(torch.float16 if cfg.mm_dtype == "fp16" else torch.float32)

    cache = engine.new_cache()
    h = engine.forward(ids, cache=cache, attention_mask=att, position_ids=position)
    st.feat_proj = keep_feat
    st.capture_topk = False
    # prefill: stream the distinct experts of each sequence's real (non-pad) prompt tokens into its logical cache
    pre = np.stack([np.concatenate(s, 0) for s in st.topk], 1)  # [B*S, L, K]
    S = ids.shape[1]
    caches = {b: LogicalCache(cfg.capacity, L, E, cfg.policy) for b in range(B)}
    prefill_misses = np.zeros((B, L), np.int64)
    for b, it in enumerate(items):
        n = len(it["prompt_ids"])
        routes = pre[b * S + S - n : b * S + S]
        for l in range(L):
            prefill_misses[b, l] = caches[b].prefill(l, routes[:, l])
    st.reset()

    st.capture_enabled = False  # decode routing is recorded by CacheHooks
    runtime = (
        PredictorRuntime(engine, predictor, B, phase_of)
        if predictor is not None and cfg.policy == "prob_belady"
        else None
    )
    top_fn = None
    if runtime is not None and cfg.rule == "psr":
        top_fn = lambda l, s: np.argsort(-runtime.last[s, l])[: cfg.psr_top_n]
    override = RoutingOverride(cfg.rule, caches, theta=cfg.theta, tau=cfg.tau, K=K, predictor_top=top_fn)
    records = {b: [] for b in range(B)}
    hooks = CacheHooks(engine, None, caches, override, runtime, cfg, records)
    st.select, st.ctx = hooks, dict(active=None, entropy=None)

    active = list(range(B))
    entropy = np.zeros(B, np.float32)
    # first token per sequence, from the last prefill position
    next_tok = _sample(engine, h[:, -1], seqs, active, cfg, entropy)
    miss_rows, sel_rows, pos = {b: [] for b in range(B)}, {b: [] for b in range(B)}, position[:, -1] + 1
    att_mask = att
    budget_steps = cfg.think_budget + cfg.answer_tokens + len(forced_tail) + 8
    for step in range(budget_steps):
        keep = []
        for j, b in enumerate(active):
            s = seqs[b]
            tok_id = next_tok[j]
            s.tokens.append(tok_id)
            if step == 0 and tok_id != open_id:  # model skipped the thinking channel
                s.phase = "A"
            if s.phase == "T" and tok_id in eos:  # EOS while thinking: close the channel, like Ollama
                tok_id = close_id
                s.tokens[-1] = next_tok[j] = close_id
            if s.phase == "T":
                s.think_used += 1
                if tok_id == close_id:
                    s.phase = "A"
                    s.forced = []
                elif s.think_used >= cfg.think_budget and not s.forced:
                    s.budget_hit = True
                    s.forced = list(forced_tail)
            elif tok_id != close_id:
                s.ans_used += 1
            finished = (tok_id in eos and s.phase == "A") or (s.ans_used >= cfg.answer_tokens and s.phase == "A")
            if s.ans_used >= cfg.answer_tokens and tok_id not in eos:
                s.truncated = True
            if finished:
                s.done = True
            else:
                keep.append(j)
        if not keep:
            active = []
            break
        if len(keep) != len(active):
            sel = torch.tensor(keep, device=dev0)
            for lay in cache.layers:  # the layers live on two GPUs
                lay.batch_select_indices(sel.to(lay.keys.device))
            att_mask = att_mask[sel]
            pos = pos[sel]
            active = [active[j] for j in keep]
            next_tok = [next_tok[j] for j in keep]
            entropy = entropy[keep]
        x = torch.tensor(next_tok, dtype=torch.long, device=dev0)[:, None]
        att_mask = torch.cat([att_mask, torch.ones((len(active), 1), dtype=att_mask.dtype, device=dev0)], -1)
        st.ctx["active"], st.ctx["entropy"] = active, entropy
        h = engine.forward(x, cache=cache, attention_mask=att_mask, position_ids=pos[:, None])
        for b in active:
            rec = sorted(records[b])
            records[b].clear()
            miss_rows[b].append([m for _, m, _ in rec])
            sel_rows[b].append([s for _, _, s in rec])
        pos = pos + 1
        next_tok = _sample(engine, h[:, -1], seqs, active, cfg, entropy)
    st.select, st.ctx = None, None
    st.capture_enabled = True
    st.capture_top_m = keep_top
    engine.set_mm(torch.float32)
    del cache

    results = []
    for b, it in enumerate(items):
        s = seqs[b]
        gen_ids = s.tokens
        text = tok.decode(gen_ids, skip_special_tokens=False)
        if THINK_CLOSE in text:
            thinking, answer = text.split(THINK_CLOSE, 1)
            thinking += THINK_CLOSE
        else:
            thinking, answer = "", text
        answer = answer.replace("<turn|>", "").replace("<eos>", "")
        misses = np.array(miss_rows[b], np.uint8).reshape(-1, L) if miss_rows[b] else np.zeros((0, L), np.uint8)
        routes = np.array(sel_rows[b], np.uint8).reshape(-1, L, K) if sel_rows[b] else np.zeros((0, L, K), np.uint8)
        results.append(
            dict(
                problem_id=it["qid"],
                sample=it["sample"],
                seed=it["seed"],
                thinking=thinking,
                answer=answer,
                gen_ids=gen_ids,
                budget_hit=s.budget_hit,
                answer_truncated=s.truncated,
                think_len=s.think_used,
                answer_len=s.ans_used,
                misses=misses,
                routes=routes,
                prefill_misses=prefill_misses[b],
                prefill_routes_len=len(it["prompt_ids"]),
            )
        )
    if engine.devices[0].type == "cuda":
        torch.cuda.empty_cache()
    return results


def _sample(engine, h, seqs, active, cfg, entropy):
    """Sample one token per active sequence (forced tokens come first) and refresh `entropy` for the gate."""
    if all(seqs[b].forced for b in active):
        return [seqs[b].forced.pop(0) for b in active]
    logp = engine.logits(h).log_softmax(-1)
    vals, ids = torch.topk(logp, cfg.top_k, dim=-1)
    vals = vals / max(cfg.temperature, 1e-6)
    p = vals.softmax(-1)
    sorted_p, order = p.sort(-1, descending=True)
    cum = sorted_p.cumsum(-1)
    keep_mask = cum - sorted_p <= cfg.top_p
    filt = (sorted_p * keep_mask).to("cpu")
    order_c, ids_c = order.to("cpu"), ids.to("cpu")
    p_top, tail = logp.exp().gather(-1, ids).to("cpu"), 1.0 - logp.exp().gather(-1, ids).sum(-1).to("cpu")
    out = []
    for j, b in enumerate(active):
        s = seqs[b]
        if s.forced:
            out.append(s.forced.pop(0))
        else:
            q = filt[j] / filt[j].sum()
            idx = torch.multinomial(q, 1, generator=s.gen)[0]
            out.append(int(ids_c[j, order_c[j, idx]]))
        pp = torch.cat([p_top[j], tail[j].clamp(min=1e-12)[None]]).numpy()
        entropy[j] = float(-(pp * np.log(np.clip(pp, 1e-12, 1.0))).sum() / np.log(len(pp)))
    return out


def run_config(
    engine,
    tok,
    problems,
    cfg: GenConfig,
    out_dir,
    samples=4,
    seed_problems=None,
    predictor=None,
    deadline=None,
    log=print,
):
    """Generate every (problem, sample) pair of one configuration and save one file per sample. Resumable."""
    os.makedirs(out_dir, exist_ok=True)
    work = []
    rows = seed_problems or problems.ds
    for r in rows:
        p = build_prompt(tok, r)
        ids = tok(p, add_special_tokens=False)["input_ids"]
        for s in range(samples):
            work.append(dict(qid=r["question_id"], sample=s, seed=sample_seed(r["question_id"], s), prompt_ids=ids))
    todo = [w for w in work if not os.path.exists(_path(out_dir, w))]
    todo.sort(key=lambda w: len(w["prompt_ids"]))  # similar prompt lengths per batch, less padding
    log(f"[{cfg.name}] {len(todo)} of {len(work)} to generate, batch {cfg.batch}")
    t0, toks = time.time(), 0
    for a in range(0, len(todo), cfg.batch):
        if deadline and time.time() > deadline:
            log(f"[{cfg.name}] deadline reached")
            break
        batch = todo[a : a + cfg.batch]
        for r in generate_batch(engine, tok, batch, cfg, predictor=predictor, log=log):
            _save(out_dir, r)
            toks += len(r["gen_ids"])
        log(f"[{cfg.name}] {a + len(batch)}/{len(todo)}  {toks / max(time.time() - t0, 1e-9):.1f} tok/s")


def _path(out_dir, w):
    return os.path.join(out_dir, f"{w['qid']}__s{w['sample']}.json")


def _save(out_dir, r):
    np.savez_compressed(
        os.path.join(out_dir, f"{r['problem_id']}__s{r['sample']}.npz"),
        misses=r["misses"],
        routes=r["routes"],
        prefill=r["prefill_misses"],
    )
    js = {
        k: (v.tolist() if hasattr(v, "tolist") else v)
        for k, v in r.items()
        if k not in ("misses", "routes", "prefill_misses")
    }
    json.dump(js, open(_path(out_dir, dict(qid=r["problem_id"], sample=r["sample"])), "w", encoding="utf-8"))
