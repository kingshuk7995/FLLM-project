"""Trace I/O: one .npz per (problem, sample). Also reads the traces of the original report.

Fields (arrays cover the whole sequence unless noted):
  prompt_len  P
  gen_ids     [T] int32 generated token ids (T = traced decode tokens)
  phases      [T] uint8 'T' / 'A'
  topk        [P+T, L, 8] uint8 router order
  top_idx     [T, L, M] uint8     top-M experts by router logit (decode only, optional)
  top_logit   [T, L, M] fp16      their logits
  feat        [F, L, D] int8      fixed random projection of the router input, tokens feat_tokens (optional)
  feat_tokens [F] int32           which decode tokens have features
  teacher_ids [T, 64] int32, teacher_lp [T, 64] fp16, teacher_tail [T] fp16  (train/dev, optional)
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import numpy as np

from ..common import N_EXPERTS, read_json


@dataclass
class Trace:
    problem_id: str
    sample: int
    difficulty: str
    verdict: str
    path: str
    _z: object = None

    @property
    def z(self):
        if self._z is None:
            self._z = dict(np.load(self.path))
        return self._z

    def release(self):
        self._z = None

    @property
    def P(self):
        return int(self.z["prompt_len"])

    @property
    def routes(self):
        return self.z["topk"][self.P :]

    @property
    def prompt_routes(self):
        return self.z["topk"][: self.P]

    @property
    def T(self):
        return self.z["topk"].shape[0] - self.P

    @property
    def phases(self):
        return bytes(self.z["phases"]).decode()

    @property
    def think_len(self):
        return int(np.sum(self.z["phases"] == ord("T")))

    @property
    def answer_len(self):
        return self.T - self.think_len

    @property
    def solved(self):
        return self.verdict == "AC"

    def mrs_scores(self, M=16):
        """(idx [T,L,M], softmax of the stored logits) or None."""
        if "top_idx" not in self.z:
            return None
        idx = self.z["top_idx"][:, :, :M].astype(np.int32)
        lg = self.z["top_logit"][:, :, :M].astype(np.float32)
        val = np.exp(lg - lg.max(-1, keepdims=True))  # relative router score; softmax denominator cancels
        return idx, val

    def logits(self):
        """Dense [T, L, 128] float32 logits reconstructed from the top-M (missing entries = min of the row - 1)."""
        idx = self.z["top_idx"].astype(np.int64)
        lg = self.z["top_logit"].astype(np.float32)
        T, L, _ = idx.shape
        out = (
            np.broadcast_to(lg.min(-1, keepdims=True) - 1.0, (T, L, 1)).repeat(N_EXPERTS, -1).astype(np.float32).copy()
        )
        np.put_along_axis(out, idx, lg, -1)
        return out


def load_verdicts_report(results_dir):
    """Verdicts and generation metadata from an lcb_results directory of the original pipeline."""
    grade = {}
    for f in glob.glob(os.path.join(results_dir, "grade", "*.json")):
        grade[os.path.basename(f)[:-5]] = read_json(f)["verdict"]
    meta = {}
    for f in glob.glob(os.path.join(results_dir, "gen", "*.json")):
        g = read_json(f)
        meta[g["question_id"]] = g
    return grade, meta


def report_traces(results_dir):
    """Traces of the original report: one sample per problem, all with sample id 0."""
    grade, meta = load_verdicts_report(results_dir)
    out = []
    for f in sorted(glob.glob(os.path.join(results_dir, "trace", "*.npz"))):
        q = os.path.basename(f)[:-4]
        out.append(Trace(q, 0, meta[q]["difficulty"], grade.get(q, ""), f))
    return out


def load_index(trace_dir):
    """Traces listed in trace_dir/index.jsonl ({problem_id, sample, difficulty, verdict, file, split} per line).

    Several directories can be joined with ';', e.g. a Kaggle input plus the current output.
    """
    if ";" in trace_dir:
        return [t for d in trace_dir.split(";") if d for t in load_index(d)]
    path = os.path.join(trace_dir, "index.jsonl")
    out = []
    if not os.path.exists(path):
        return out
    seen = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                seen[(r["problem_id"], r["sample"])] = r  # last write wins (resume)
    for (q, s), r in seen.items():
        p = os.path.join(trace_dir, r["file"])
        if os.path.exists(p):
            out.append(Trace(q, s, r["difficulty"], r.get("verdict", ""), p))
    out.sort(key=lambda t: (t.problem_id, t.sample))
    return out


def append_index(trace_dir, row: dict):
    with open(os.path.join(trace_dir, "index.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
