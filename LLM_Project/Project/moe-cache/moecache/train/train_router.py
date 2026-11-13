"""Router training: "predictable, not sticky", plus the ReMoE / Joint Router / Temporal MoE baseline losses.

    python -m moecache.train.train_router --config configs/train_router.yaml

One process per GPU, with gradients averaged over a TCP (gloo) group. It fits on a 16 GB T4 because each step only
backpropagates through one window of tokens (1024 by default), with activation checkpointing and the experts
streamed layer by layer:

  prefix  no-grad pass over the prompt and the tokens before the window: KV cache and the student's hard routes
  window  grad pass through FrozenCache(prefix) -> L_KL, backpropagated through the layers
  sim     student's hard routes -> deployed policy -> resident set at each window token (a constant in the loss)
  losses  L_miss, L_pred and L_util, computed outside the checkpoints by running the routers on detached inputs

Checkpoints are written to <out>/router.pt, so training resumes across Kaggle sessions.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..common import find_gguf, make_run, read_json, seed_everything, write_json
from ..model.hooks import collect
from ..model.load import FrozenCache, GemmaEngine
from ..predict.train_predictor import predict_trace
from ..predict.train_predictor import train as train_predictor
from ..sim.cache import prefill_steps, simulate
from ..sim.traces import load_index
from . import losses as LS
from .teacher_cache import rank_mask, token_gate


@dataclass
class Config:
    method: str = "ours"  # ours | remoe | jra | temporal | kl_only
    lam: float = 0.1
    mu: float = 0.1
    nu: float = 0.1
    r0: int = 3
    delta: float = 0.1
    c: int = 8
    gamma: float = 0.8
    lr: float = 1e-4
    steps: int = 400
    accumulate: int = 4  # sequences per optimizer step (across ranks)
    warmup: int = 50
    rounds: int = 3
    window: int = 1024
    deployed_policy: str = "prob_belady"
    capacity: object = 29  # int, or a per-layer list (from sim.allocate)
    layer_weights: str = ""  # optional json file of per-layer weights
    token_gating: bool = True
    rank_gating: bool = True
    anchor: str = "output"  # output | router (ablation)
    refit_traces: int = 40  # traces used to refit the predictor each round
    refit_epochs: int = 2
    dev_traces: int = 10
    seed: int = 0
    train: str = "data/traces/train"
    dev: str = "data/traces/dev"
    predictor: str = "data/predictor.pt"
    out: str = "runs/router"
    deadline_h: float = 11.0
    stop_step: int = 0  # >0: stop at this step, right after its round-boundary dev evaluation (short ablations)


# ------------------------------------------------------------------------------------------- distributed helpers
class Dist:
    def __init__(self):
        self.world = int(os.environ.get("WORLD", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        if self.world > 1:
            torch.distributed.init_process_group(
                "gloo",
                init_method=f"tcp://127.0.0.1:{os.environ.get('PORT', '29500')}",
                rank=self.rank,
                world_size=self.world,
            )

    def reduce_grads(self, params):
        if self.world == 1:
            return
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            g = p.grad.to("cpu")
            torch.distributed.all_reduce(g, op=torch.distributed.ReduceOp.SUM)
            p.grad.copy_(g.to(p.grad.device) / self.world)

    def barrier(self):
        if self.world > 1:
            torch.distributed.barrier()

    def mean(self, x: float):
        if self.world == 1:
            return x
        t = torch.tensor([x], dtype=torch.float64)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
        return float(t.item() / self.world)


# ------------------------------------------------------------------------------------------- one forward window
class WindowOut:
    pass


def forward_window(eng, ids, a, W, top_m=32, mm_dtype=torch.float16):
    """Run the prefix (no grad) and the window (grad, checkpointed). ids is the full token list, a the window start."""
    s = eng.state
    s.reset()
    s.capture_topk, s.capture_top_m = True, top_m
    s.capture_input = False
    s.capture_enabled = True
    eng.set_mm(mm_dtype)
    cache = eng.new_cache()
    with torch.no_grad():
        for i in range(0, a, 3072):
            eng.forward(torch.tensor([ids[i : min(i + 3072, a)]], device=eng.devices[0]), cache=cache)
    pre = collect(s)
    s.reset()
    s.capture_input = True
    frozen = FrozenCache(config=eng.cfg)
    frozen.layers = cache.layers
    eng.enable_checkpointing()
    x = torch.tensor([ids[a : a + W]], device=eng.devices[0])
    h = eng.forward(x, cache=frozen)[0]
    eng.disable_checkpointing()
    win = collect(s)
    out = WindowOut()
    out.h, out.pre, out.win = h, pre, win
    out.inputs = [torch.cat(v, 0) for v in s.inputs]
    s.inputs = [[] for _ in range(eng.L)]
    s.capture_topk, s.capture_top_m, s.capture_input = False, 0, False
    s.capture_enabled = False  # backward recomputes the layers; record nothing
    return out


class ArrayTrace:
    """Minimal Trace-like wrapper around in-memory arrays (the student's routes)."""

    def __init__(self, routes, phases, feat, top_idx, top_logit, prompt_routes):
        self._routes = routes
        self._pr = prompt_routes
        toks = np.arange(routes.shape[0])
        self.z = dict(phases=phases, feat=feat, feat_tokens=toks, top_idx=top_idx, top_logit=top_logit)

    routes = property(lambda s: s._routes)
    prompt_routes = property(lambda s: s._pr)
    T = property(lambda s: s._routes.shape[0])

    def release(self):
        pass


def window_trace(out, P, a, W, phases):
    """ArrayTrace over decode tokens [0, a - P + W), built from the prefix and window captures."""
    n = a - P + W
    topk = np.concatenate([out.pre["topk"], out.win["topk"]], 0)
    top_idx = np.concatenate([out.pre["top_idx"], out.win["top_idx"]], 0)[P : P + n]
    top_logit = np.concatenate([out.pre["top_logit"], out.win["top_logit"]], 0)[P : P + n]
    feat = np.concatenate([out.pre["feat"], out.win["feat"]], 0)[P : P + n]
    return ArrayTrace(topk[P : P + n], phases[:n], feat, top_idx, top_logit, topk[:P])


def head_student(eng, h, ids64):
    """Student log-probs on the teacher's top-64 tokens plus the tail, computed in checkpointed chunks."""
    from torch.utils.checkpoint import checkpoint

    def f(hc, ic):
        lp = eng.logits(hc).log_softmax(-1).gather(-1, ic)
        return lp

    tops = []
    for a in range(0, h.shape[0], 128):
        tops.append(checkpoint(f, h[a : a + 128], ids64[a : a + 128], use_reentrant=False))
    top = torch.cat(tops, 0)
    tail = torch.log1p(-top.exp().sum(-1).clamp(max=1 - 1e-6))
    return top, tail


# ------------------------------------------------------------------------------------------- one training sequence
def train_sequence(eng, tr, cfg: Config, predictor, layer_w, base_entropy, base_ids, rng, device):
    """Forward one window, build the losses and backpropagate. Returns the loss values for logging."""
    z = tr.z
    P, T = tr.P, tr.T
    W = min(cfg.window, T)
    a = P + (int(rng.integers(0, T - W + 1)) if T > W else 0)
    out = forward_window(eng, base_ids, a, W)
    wt = a - P  # window offset within decode tokens
    h = out.h
    ids64 = torch.as_tensor(z["teacher_ids"][wt : wt + W].astype(np.int64), device=device)
    lp_t = torch.as_tensor(z["teacher_lp"][wt : wt + W].astype(np.float32), device=device)
    tail_t = torch.as_tensor(z["teacher_tail"][wt : wt + W].astype(np.float32), device=device)
    top, tail = head_student(eng, h, ids64)
    L_KL = LS.kl_output(top, tail, lp_t, tail_t)

    # run the student's routes through the deployed policy; the resident sets are constants in the loss
    at = window_trace(out, P, a, W, z["phases"].astype(np.uint8))
    pre = prefill_steps(at.prompt_routes)
    pol = cfg.deployed_policy
    if pol == "prob_belady" and predictor is not None:
        scores = predict_trace(predictor, at, device=device)
        res = simulate(at.routes, pol, capacity=_cap(cfg), prefill=pre, scores=scores, record_resident=True)
    else:
        scores = predict_trace(predictor, at, device=device) if predictor is not None else None
        res = simulate(
            at.routes, "lru" if pol == "prob_belady" else pol, capacity=_cap(cfg), prefill=pre, record_resident=True
        )
    resident = torch.as_tensor(np.stack([res.resident[l][wt:] for l in range(eng.L)], 1).astype(bool), device=device)

    # router outputs for the window on detached inputs: these terms don't backprop through the layers
    pi = torch.stack([LS.router_probs(eng.routers[l].logits_of(out.inputs[l])) for l in range(eng.L)], 1)  # [W, L, E]
    del out.inputs
    rg = (
        torch.as_tensor(rank_mask(z["top_idx"][wt : wt + W], cfg.r0), device=device)
        if cfg.rank_gating
        else torch.zeros(pi.shape, dtype=bool, device=device)
    )
    tg_all = token_gate(z["teacher_lp"], z["teacher_tail"])
    tg = torch.as_tensor(tg_all[wt : wt + W] if cfg.token_gating else np.ones(W, np.float32), device=device)
    L_miss = LS.expected_miss(pi, resident, rg, tg, layer_w)
    L_util = LS.util_guard(pi, base_entropy)
    L_pred = pi.sum() * 0.0
    if cfg.mu > 0 and scores is not None:
        P_scores = torch.as_tensor(scores[wt : wt + W], device=device)
        L_pred = LS.predictability(P_scores, pi, rg, tg, cfg.c, cfg.gamma, layer_w)

    if cfg.method == "ours":
        loss = L_KL + cfg.lam * L_miss + cfg.mu * L_pred + cfg.nu * L_util
    elif cfg.method == "kl_only":
        loss = L_KL
    elif cfg.method == "remoe":
        lg = torch.as_tensor(z["top_logit"][wt : wt + W].astype(np.float32), device=device)
        idx = torch.as_tensor(z["top_idx"][wt : wt + W].astype(np.int64), device=device)
        loss = LS.remoe(pi, lg, idx) + cfg.nu * L_util
    elif cfg.method == "jra":
        loss = L_KL + cfg.lam * LS.joint_router(pi, rg, tg) + cfg.nu * L_util
    elif cfg.method == "temporal":  # the caller installs the constraint on engine.state.select
        loss = L_KL
    else:
        raise ValueError(cfg.method)
    logs = dict(
        kl=float(L_KL.detach()), miss=float(L_miss.detach()), pred=float(L_pred.detach()), util=float(L_util.detach())
    )
    (loss / max(cfg.accumulate, 1)).backward()
    del h, out, top, tail, pi, L_KL, L_miss, L_pred, L_util, loss
    eng.state.reset()
    eng.state.capture_enabled = True
    return logs


def _cap(cfg):
    return np.asarray(cfg.capacity) if isinstance(cfg.capacity, (list, tuple)) else cfg.capacity


# -------------------------------------------------------------------------------------------------------- dev metrics
@torch.inference_mode()
def dev_metrics(eng, dev_traces, cfg, predictor, device):
    from ..model.hooks import trace_sequence
    from ..routing.calibrated_sub import output_kl

    tot = dict(tokens=0, belady=0, prob=0, lru=0, entropy=0.0)
    kl_sum = 0.0
    for tr in dev_traces:
        ids = tr.z["input_ids"].tolist()
        P, T = tr.P, tr.T
        out = trace_sequence(eng, ids, top_m=32, decode_from=P, feat_tokens=np.arange(T))
        routes = out["topk"][P:]
        at = ArrayTrace(routes, tr.z["phases"], out["feat"], out["top_idx"], out["top_logit"], out["topk"][:P])
        pre = prefill_steps(out["topk"][:P])
        bel = simulate(routes, "belady", capacity=_cap(cfg), prefill=pre).demand
        lru = simulate(routes, "lru", capacity=_cap(cfg), prefill=pre).demand
        if predictor is not None:
            sc = predict_trace(predictor, at, device=device)
            prob = simulate(routes, "prob_belady", capacity=_cap(cfg), prefill=pre, scores=sc).transfers
        else:
            prob = lru
        tot["tokens"] += T
        tot["belady"] += bel
        tot["prob"] += prob
        tot["lru"] += lru
        # usage entropy, to catch routing collapse
        counts = np.stack([np.bincount(routes[:, l].ravel(), minlength=eng.E) for l in range(eng.L)])
        p = counts / counts.sum(-1, keepdims=True)
        tot["entropy"] += float((-p * np.log(np.clip(p, 1e-12, None))).sum(-1).mean())
        # output KL
        hs, c = [], eng.new_cache()
        for a in range(0, len(ids), 3072):
            hs.append(
                eng.forward(torch.tensor([ids[a : a + 3072]], device=eng.devices[0]), cache=c)[0, max(P - a, 0) :]
            )
        kl_sum += output_kl(eng, torch.cat(hs, 0), tr.z["teacher_ids"], tr.z["teacher_lp"], tr.z["teacher_tail"])
        tr.release()
    n = max(len(dev_traces), 1)
    L, K = eng.L, eng.K
    return dict(
        n=n,
        output_kl=kl_sum / n,
        transfers_prob=tot["prob"] / n,
        belady_misses=tot["belady"] / n,
        lru_misses=tot["lru"] / n,
        gap=(tot["prob"] - tot["belady"]) / n,
        miss_rate_prob=tot["prob"] / (max(tot["tokens"], 1) * L * K),
        usage_entropy=tot["entropy"] / n,
    )


# ------------------------------------------------------------------------------------------- main loop
def save_ckpt(eng, opt, step, round_, path):
    state = dict(
        step=step,
        round=round_,
        routers=[{k: v.detach().cpu() for k, v in r.state_dict().items()} for r in eng.routers],
        opt=opt.state_dict(),
    )
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_routers(eng, path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    for r, sd in zip(eng.routers, ck["routers"]):
        r.load_state_dict(sd)
    return ck


def lr_at(step, total, warmup, lr):
    if step < warmup:
        return lr * (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    return lr * 0.5 * (1 + math.cos(math.pi * p))


def base_usage_entropy(traces, L=30, E=128):
    """Per-layer entropy (nats) of expert usage under the original routing, from the traces' stored top-M logits."""
    acc = np.zeros((L, E))
    for tr in traces:
        if "top_logit" in tr.z:
            lg = tr.z["top_logit"].astype(np.float32)
            p = np.exp(lg - lg.max(-1, keepdims=True))
            p = p / p.sum(-1, keepdims=True)
            for l in range(L):
                np.add.at(acc[l], tr.z["top_idx"][:, l].ravel().astype(np.int64), p[:, l].ravel())
        tr.release()
    u = acc / np.maximum(acc.sum(-1, keepdims=True), 1e-9)
    return torch.as_tensor(-(u * np.log(np.clip(u, 1e-12, None))).sum(-1), dtype=torch.float32)


def run(cfg: Config, engine=None, device=None, log=print):
    t_end = time.time() + cfg.deadline_h * 3600
    dist = Dist()
    seed_everything(cfg.seed + dist.rank)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = cfg.out
    os.makedirs(run_dir, exist_ok=True)
    eng = engine or GemmaEngine(find_gguf(), [device], layout="stream")
    params = []
    for r in eng.routers:
        for p in (r.proj.weight, r.scale, r.per_expert_scale):
            p.requires_grad_(True)
            params.append(p)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    ck_path = os.path.join(run_dir, "router.pt")
    step, round_ = 0, 0
    if os.path.exists(ck_path):
        ck = load_routers(eng, ck_path, device)
        opt.load_state_dict(ck["opt"])
        step, round_ = ck["step"], ck["round"]
        log(f"resumed from {ck_path}: step {step}, round {round_}")

    train_tr = load_index(cfg.train)
    dev_tr = load_index(cfg.dev)[: cfg.dev_traces]
    assert_no_eval_leak(train_tr)
    train_tr = [t for t in train_tr if _has_teacher(t)]
    base_h = base_usage_entropy(train_tr[:32], eng.L, eng.E)
    predictor = load_predictor_or_none(cfg, device)
    layer_w = None
    if cfg.layer_weights:
        layer_w = torch.as_tensor(read_json(cfg.layer_weights), dtype=torch.float32, device=device)
    rng = np.random.default_rng([cfg.seed, dist.rank, step])  # a resumed run must not replay the same windows
    steps_per_round = cfg.steps // max(cfg.rounds, 1)
    metrics_path = os.path.join(run_dir, "metrics.json")
    metrics = read_json(metrics_path) if os.path.exists(metrics_path) else []

    # All ranks must stop together: if one leaves the loop while the other waits in all_reduce, the run hangs.
    while step < cfg.steps and dist.mean(float(time.time() >= t_end)) == 0.0:
        boundary = step % steps_per_round == 0 and step > 0 or (step == 0 and round_ == 0)
        # a run ended by stop_step is saved right after this step's refit and dev evaluation; resuming must not redo them
        done = bool(metrics) and metrics[-1]["step"] == step and not metrics[-1].get("final")
        if boundary and not done:
            if step > 0 and predictor is not None:  # new round: refit the predictor on fresh student routes
                predictor = refit_predictor(eng, train_tr, cfg, predictor, device, dist, run_dir, log)
            if dist.rank == 0:
                dm = dev_metrics(eng, dev_tr, cfg, predictor, device)
                dm.update(step=step, round=round_)
                metrics.append(dm)
                write_json(os.path.join(run_dir, "metrics.json"), metrics)
                log(f"[dev] step {step}: " + " ".join(f"{k}={v:.4g}" for k, v in dm.items() if isinstance(v, float)))
            dist.barrier()
            round_ += 1
        if cfg.stop_step and step >= cfg.stop_step:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg.steps, cfg.warmup, cfg.lr)
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        logs = {}
        for _ in range(max(1, cfg.accumulate // dist.world)):
            tr = train_tr[int(rng.integers(0, len(train_tr)))]
            ids = tr.z["input_ids"].tolist()
            lg = train_sequence(eng, tr, cfg, predictor, layer_w, base_h, ids, rng, device)
            tr.release()
            for k, v in lg.items():
                logs[k] = logs.get(k, 0.0) + v / max(1, cfg.accumulate // dist.world)
        dist.reduce_grads(params)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if torch.cuda.is_available() else 0.0
        if dist.rank == 0:
            log(
                f"[step {step}/{cfg.steps}] "
                + " ".join(f"{k}={v:.4f}" for k, v in logs.items())
                + f" {time.time() - t0:.0f}s peak {peak:.1f}GB"
            )
            if step % 20 == 0 or step == cfg.steps:
                save_ckpt(eng, opt, step, round_, ck_path)
    if dist.rank == 0:
        if not (cfg.stop_step and metrics and metrics[-1]["step"] == step):  # skip a duplicate of the last eval
            dm = dev_metrics(eng, dev_tr, cfg, predictor, device)
            dm.update(step=step, round=round_, final=True)
            metrics.append(dm)
            write_json(os.path.join(run_dir, "metrics.json"), metrics)
        save_ckpt(eng, opt, step, round_, ck_path)
    dist.barrier()
    return metrics


def _has_teacher(t):
    ok = "teacher_ids" in t.z
    t.release()
    return ok


def assert_no_eval_leak(traces):
    import json

    if os.environ.get("MOECACHE_DRYRUN") == "1":  # dry runs train on a few eval traces on purpose
        return
    sp = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "data", "splits.json"), encoding="utf-8"))
    ev = {p["question_id"] for p in sp["problems"] if p["split"] == "eval"}
    bad = {t.problem_id for t in traces} & ev
    assert not bad, f"eval problems in training data: {sorted(bad)[:5]}"


def load_predictor_or_none(cfg, device):
    if not cfg.predictor or not os.path.exists(cfg.predictor):
        return None
    from ..predict.train_predictor import load_predictor

    refit = os.path.join(cfg.out, "predictor_round.pt")  # on resume, continue from the latest round
    net, _ = load_predictor(refit if os.path.exists(refit) else cfg.predictor, device)
    return net


def refit_predictor(eng, traces, cfg, predictor, device, dist, run_dir, log):
    """Start of a round: trace some train sequences with the current routers and refit the predictor on them."""
    from ..model.hooks import trace_sequence

    fresh = []
    if dist.rank == 0:
        rng = np.random.default_rng(cfg.seed + 11 * int(time.time()) % 2**31)
        for i in rng.choice(len(traces), size=min(cfg.refit_traces, len(traces)), replace=False):
            tr = traces[int(i)]
            ids = tr.z["input_ids"].tolist()
            out = trace_sequence(eng, ids, top_m=32, decode_from=tr.P, feat_tokens=np.arange(tr.T))
            fresh.append(
                ArrayTrace(
                    out["topk"][tr.P :],
                    tr.z["phases"],
                    out["feat"],
                    out["top_idx"],
                    out["top_logit"],
                    out["topk"][: tr.P],
                )
            )
            tr.release()
        net = train_predictor(
            fresh,
            epochs=cfg.refit_epochs,
            device=device,
            init=predictor.state_dict(),
            c=cfg.c,
            gamma=cfg.gamma,
            seed=cfg.seed + 1,
            log=log,
        )
        torch.save(dict(state=net.state_dict(), cfg=net.cfg, c=cfg.c), os.path.join(run_dir, "predictor_round.pt"))
    dist.barrier()
    from ..predict.train_predictor import load_predictor

    net, _ = load_predictor(os.path.join(run_dir, "predictor_round.pt"), device)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="yaml file overriding Config fields")
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    a = ap.parse_args()
    cfg = Config()
    if a.config:
        import yaml

        for k, v in (yaml.safe_load(open(a.config, encoding="utf-8")) or {}).items():
            setattr(cfg, k, v)
    for kv in a.set:
        k, v = kv.split("=", 1)
        setattr(cfg, k, type(getattr(cfg, k))(v) if getattr(cfg, k) is not None else v)
    make_run("train-router", asdict(cfg))
    run(cfg)


if __name__ == "__main__":
    main()
