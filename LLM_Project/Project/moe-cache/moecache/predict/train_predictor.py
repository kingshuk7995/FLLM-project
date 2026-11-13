"""Predictor training and inference, and the Gate 2 table.

python -m moecache.predict.train_predictor --train data/traces/train --dev data/traces/dev [--epochs 8]
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..common import make_run, seed_everything, write_json
from ..sim.cache import prefill_steps, simulate
from .dataset import layer_inputs, sample_batches, usage_matrix
from .predictor import Predictor


def loss_fn(logits, y, listnet_weight=0.25):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    py = y / y.sum(-1, keepdim=True).clamp(min=1e-6)
    listnet = -(py * F.log_softmax(logits, dim=-1)).sum(-1).mean()
    return bce + listnet_weight * listnet


def train(
    traces,
    dev=None,
    epochs=8,
    per_trace=128,
    batch=2048,
    lr=1e-3,
    wd=1e-4,
    c=8,
    gamma=0.8,
    device="cpu",
    seed=0,
    feat_dim=64,
    log=print,
    init=None,
    deadline=None,
):
    """Train the predictor. With a deadline (unix time), stop before an epoch that would not finish in time."""
    seed_everything(seed)
    net = Predictor(feat_dim=feat_dim).to(device)
    if init is not None:
        net.load_state_dict(init)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    for ep in range(epochs):
        ep_start = time.time()
        net.train()
        tot, n = 0.0, 0
        for b in sample_batches(traces, c, gamma, per_trace, batch, seed + ep, feat_dim):
            feat = torch.from_numpy(b["feat"]).to(device)
            probs = torch.from_numpy(b["probs"]).to(device)
            ema = torch.from_numpy(b["ema"]).to(device)
            ph = torch.from_numpy(b["phase"]).to(device)
            ly = torch.from_numpy(b["layer"]).to(device)
            y = torch.from_numpy(b["y"]).to(device)
            loss = loss_fn(net(feat, probs, ema, ph, ly), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        msg = f"[predictor] epoch {ep + 1}/{epochs} loss {tot / max(n, 1):.4f} ({n} samples)"
        if dev:
            r = recall(net, dev[: max(8, len(dev) // 10)], device=device, feat_dim=feat_dim)
            msg += f" dev recall@8/11/16 {r[8]:.3f}/{r[11]:.3f}/{r[16]:.3f}"
        log(msg + f" {time.time() - ep_start:.0f}s")
        if deadline and ep + 1 < epochs and time.time() + (time.time() - ep_start) > deadline:
            log(f"[predictor] time limit: stopping after epoch {ep + 1}/{epochs}")
            break
    return net.eval()


@torch.inference_mode()
def predict_trace(net, tr, device="cpu", feat_dim=64, batch=8192, full=True):
    """Predictor scores [T, L, E] (float32) for a whole trace. Tokens without features use route-only inputs."""
    T, L = tr.T, tr.routes.shape[1]
    out = np.zeros((T, L, net.E), np.float32)
    for l in range(L):
        feat, probs, ema, phase, toks, _ = layer_inputs(tr, l, net.E, feat_dim)
        for a in range(0, len(toks), batch):
            ix = range(a, min(a + batch, len(toks)))
            x = [torch.from_numpy(v[ix]).to(device) for v in (feat, probs, ema, phase)]
            s = net.scores(x[0], x[1], x[2], x[3].long(), torch.full((len(x[0]),), l, device=device))
            out[toks[ix], l] = s.to("cpu").numpy()
    return out


def recall(net, traces, ks=(8, 11, 16), device="cpu", feat_dim=64):
    """Mean recall@k of the next token's experts, over layers and traces."""
    hits = {k: 0.0 for k in ks}
    n = 0
    for tr in traces:
        s = predict_trace(net, tr, device, feat_dim)
        routes = tr.routes
        for l in range(routes.shape[1]):
            top = np.argsort(-s[:-1, l], axis=-1)
            nxt = usage_matrix(routes[1:, l], net.E)
            for k in ks:
                hits[k] += np.take_along_axis(nxt, top[:, :k], -1).sum()
            n += nxt.sum()
        tr.release()
    return {k: hits[k] / max(n, 1) for k in ks}


def gate2(net, traces, device="cpu", feat_dim=64, capacity=29, pf_grid=(1, 2, 4), deadline=None, log=print):
    """Gate 2 table: FIFO, LRU, LFRU, Belady and ProbBelady (with and without prefetch), plus the share of the
    LFRU -> Belady gap that ProbBelady closes.

    With a deadline (unix time), rows that would not finish in time are dropped, so every row covers all traces.
    """

    def totals(policy, **kw):
        d, t, S = 0, 0, 0
        for tr in traces:
            sc = predict_trace(net, tr, device, feat_dim) if kw.get("needs") else None
            r = simulate(
                tr.routes,
                policy,
                capacity,
                prefill=prefill_steps(tr.prompt_routes),
                **{k: v for k, v in kw.items() if k != "needs"},
                **({"scores": sc} if sc is not None else {}),
            )
            d += r.demand
            t += r.transfers
            S += tr.routes.shape[0]
            tr.release()
        return dict(miss_rate=d / (S * traces[0].routes.shape[1] * 8), demand=d, transfers=t, n=len(traces))

    rows = [
        ("fifo", "fifo", {}),
        ("lru", "lru", {}),
        ("lfru", "lfru", {}),
        ("belady", "belady", {}),
        ("prob_belady", "prob_belady", dict(needs=True)),
    ]
    rows += [(f"prob_belady_pf{p}", "prob_belady", dict(needs=True, pf_topp=p, pf_margin=0.2)) for p in pf_grid]
    out, longest = {}, 0.0
    for name, policy, kw in rows:
        if deadline and time.time() + longest > deadline:
            log(f"[gate2] time limit: skipping {name}")
            continue
        t0 = time.time()
        out[name] = totals(policy, **kw)
        longest = max(longest, time.time() - t0)
        log(f"[gate2] {name}: miss rate {out[name]['miss_rate']:.4f} ({time.time() - t0:.0f}s)")
    if "lfru" in out and "belady" in out:
        gap = out["lfru"]["transfers"] - out["belady"]["transfers"]
        for v in out.values():
            v["gap_closed"] = (out["lfru"]["transfers"] - v["transfers"]) / max(gap, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--eval", help="directory of eval traces (Gate 2)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--c", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="data/predictor.pt")
    a = ap.parse_args()
    from ..sim.traces import load_index

    tr, dv = load_index(a.train), load_index(a.dev)
    run = make_run("predictor", vars(a))
    net = train(tr, dv, epochs=a.epochs, c=a.c, device=a.device)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(state=net.state_dict(), cfg=net.cfg, c=a.c), a.out)
    res = dict(dev_recall={k: float(v) for k, v in recall(net, dv, device=a.device).items()})
    if a.eval:
        res["gate2"] = gate2(net, load_index(a.eval), a.device)
    write_json(os.path.join(run, "predictor_result.json"), res)
    print(res)


def load_predictor(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = Predictor(**ck["cfg"]).to(device)
    net.load_state_dict(ck["state"])
    return net.eval(), ck


if __name__ == "__main__":
    main()
