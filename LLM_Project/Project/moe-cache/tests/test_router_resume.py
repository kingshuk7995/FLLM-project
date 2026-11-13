"""Router training split across sessions: stop at the time limit, then continue from the checkpoint."""

import time

import numpy as np
import torch
from torch import nn

from moecache.common import read_json
from moecache.train import train_router as TR

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class FakeRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 4, bias=False)
        self.scale = nn.Parameter(torch.ones(1))
        self.per_expert_scale = nn.Parameter(torch.ones(4))


class FakeEngine:
    L, E = 2, 4

    def __init__(self):
        self.routers = [FakeRouter() for _ in range(self.L)]


def stub(monkeypatch, seen, delay):
    def train_sequence(eng, tr, cfg, predictor, layer_w, base_h, ids, rng, device):
        seen.append(int(rng.integers(0, 2**31)))
        time.sleep(delay)
        return dict(kl=0.0)

    class Tr:
        problem_id, z = "x", dict(input_ids=np.arange(3))

        def release(self):
            pass

    monkeypatch.setattr(TR, "train_sequence", train_sequence)
    monkeypatch.setattr(TR, "dev_metrics", lambda *a: dict(n=1, gap=1.0))
    monkeypatch.setattr(TR, "refit_predictor", lambda eng, tr, cfg, pred, *a: pred)
    monkeypatch.setattr(TR, "load_index", lambda d: [Tr()])
    monkeypatch.setattr(TR, "assert_no_eval_leak", lambda t: None)
    monkeypatch.setattr(TR, "_has_teacher", lambda t: True)
    monkeypatch.setattr(TR, "base_usage_entropy", lambda *a: torch.zeros(2))


def config(tmp_path, hours):
    return TR.Config(
        steps=6, rounds=2, accumulate=1, warmup=1, predictor="", out=str(tmp_path / "router"), deadline_h=hours
    )


def test_time_limit_then_resume_reaches_the_end(tmp_path, monkeypatch):
    seen = []
    stub(monkeypatch, seen, delay=0.5)
    TR.run(config(tmp_path, 1.2 / 3600), engine=FakeEngine(), device=DEVICE, log=lambda *a: None)
    ck = torch.load(tmp_path / "router" / "router.pt", weights_only=False)
    first, first_metrics = ck["step"], read_json(str(tmp_path / "router" / "metrics.json"))
    assert 0 < first < 6
    n_first = len(seen)

    logs = []
    stub(monkeypatch, seen, delay=0.0)
    TR.run(config(tmp_path, 1.0), engine=FakeEngine(), device=DEVICE, log=logs.append)
    assert any("resumed" in m and f"step {first}" in m for m in logs)
    assert torch.load(tmp_path / "router" / "router.pt", weights_only=False)["step"] == 6
    assert len(seen) == 6  # no step repeated, none lost
    assert len(read_json(str(tmp_path / "router" / "metrics.json"))) > len(first_metrics)
    assert seen[:n_first] != seen[n_first : 2 * n_first]  # a resumed session draws different windows


def test_resume_prefers_the_refit_predictor(tmp_path, monkeypatch):
    import moecache.predict.train_predictor as TP

    monkeypatch.setattr(TP, "load_predictor", lambda path, device: (path, None))
    orig = tmp_path / "predictor.pt"
    orig.write_bytes(b"x")
    out = tmp_path / "router"
    out.mkdir()
    cfg = TR.Config(predictor=str(orig), out=str(out))
    assert TR.load_predictor_or_none(cfg, "cpu") == str(orig)
    (out / "predictor_round.pt").write_bytes(b"x")
    assert TR.load_predictor_or_none(cfg, "cpu") == str(out / "predictor_round.pt")
