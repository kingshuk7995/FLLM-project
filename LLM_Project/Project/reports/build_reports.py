"""Build WRITEUP.md and demo/demo_facts.js from the saved run outputs, with a source for every number.
    python reports/build_reports.py           # write WRITEUP.md and demo/demo_facts.js
    python reports/build_reports.py --check   # exit 1 if either file is out of date with its sources

Every number in the two reports is a *fact*: a value read from a file in this repository (a run's JSON output, a
config, a code constant, a trace index), or a value computed from other facts by a formula stated here. The
markdown template (reports/WRITEUP.md.j2) refers to facts by id; each one is rendered as a link to the file and line
it was read from, or, for computed values, to the appendix entry giving the formula and its inputs. The demo page
reads the same facts from demo/demo_facts.js and lists their sources under each figure.

Before rendering, the build recomputes several saved summaries from the raw per-sample and per-trace files they
were made from (see verify()) and stops if any of them disagree.
"""
from __future__ import annotations

import argparse
import ast
import bisect
import csv
import difflib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import jinja2
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
TEMPLATE = HERE / "WRITEUP.md.j2"
OUT_MD = PROJECT / "WRITEUP.md"
OUT_JS = PROJECT / "demo" / "demo_facts.js"

# source files
# All paths are relative to Project/. The run directories are named explicitly so the report always points at the
# same saved outputs.
COMMON = "moe-cache/moecache/common.py"
MODEL = "moe-cache/runs/20261113-184018-model-stats/model_stats.json"
LOADER = "moe_offload/loader.py"
BUDGET = "moe-cache/tools/budget.py"
SPLITS = "moe-cache/data/splits.json"
TRACES = "moe-cache/kaggle/data/traces/{}/index.jsonl"
BASE = "moe_offload/kaggle/lcb_results/summary.json"
BASE_CSV = "moe_offload/kaggle/lcb_results/results.csv"
SUITE = "moe_offload/kaggle/lcb_results/suite.json"
GATE1 = "moe-cache/runs/20261109-085232-gate1/gate1.json"
GATE2 = "moe-cache/kaggle/data/runs/20261109-095212-gate2/gate2.json"
ROUTER_CFG = "moe-cache/kaggle/data/router_config.yaml"
TRAIN_PY = "moe-cache/moecache/train/train_router.py"
CALIB = "moe-cache/kaggle/data/calibrated_smoe.json"
EVAL_MATRIX = "moe-cache/configs/eval_matrix.yaml"
KAGGLE_NB = "moe-cache/kaggle/moecache_kaggle.ipynb"
MAIN_TABLE = "moe-cache/kaggle/data/eval/main_table.json"
METRICS = "moe-cache/kaggle/data/router/{}/metrics.json"
DEV = "moe-cache/kaggle/data/eval_dev/summary.json"
DEV_JSONL = "moe-cache/kaggle/data/eval_dev/{}.jsonl"
FINAL = "moe-cache/runs/20261110-142744-ours-ollama/results.json"
FINAL_SAMPLES = "moe-cache/runs/20261110-142744-ours-ollama/per_sample.json"
STATS = "moe-cache/moecache/eval/stats.py"
COPY = "moe-cache/runs/20261112-102050-expert-copy/results.json"
COPY_PY = "moe-cache/tools/time_expert_copy.py"
REPORT_TPL = "moe-cache/tools/report_template.html"
DEMO = "demo/demo_data.js"
DECISIONS = "moe-cache/docs/decisions.md"

ROUTERS = ("original", "ours")
POLICIES = ("fifo", "lru", "lfru", "prob_belady", "belady")
DEV_RUNS = (
    "original",
    "mu0_133",
    "mu0_266",
    "mu0_lam03_133",
    "mu0_lam03_s1_133",
    "mu01_s1_133",
    "ours_400",
    "mu03_133",
)

# reading sources
_TEXT: dict[str, str] = {}

def text(rel: str) -> str:
    if rel not in _TEXT:
        path = PROJECT / rel
        if not path.exists():
            sys.exit(f"missing source file: {rel}")
        _TEXT[rel] = path.read_text(encoding="utf-8")
    return _TEXT[rel]


@dataclass
class Ref:
    # A value and where it was read: file (relative to Project/), 1-based line, and a key path or description.
    value: object
    file: str
    line: int | None
    key: str

class JsonDoc:
    # json.load that also remembers the line every value starts on (for links like results.json#L57).
    _STR = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"')
    _NUM = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|NaN|-?Infinity")
    _WS = re.compile(r"\s*")
    def __init__(self, rel: str):
        s = text(rel)
        self.s, self.lines = s, {}
        self.nl = [m.start() for m in re.finditer("\n", s)]
        start = s.index("=") + 1 if rel.endswith(".js") else 0  # demo_data.js: window.DEMO_DATA = {...};
        self.value, _ = self._val(start, ())

    def _line(self, pos):
        return bisect.bisect_right(self.nl, pos - 1) + 1

    def _val(self, pos, path):
        s = self.s
        pos = self._WS.match(s, pos).end()
        self.lines.setdefault(path, self._line(pos))
        c = s[pos]
        if c == "{":
            out, pos = {}, pos + 1
            while True:
                pos = self._WS.match(s, pos).end()
                if s[pos] == "}":
                    return out, pos + 1
                m = self._STR.match(s, pos)
                key = json.loads(m.group())
                self.lines.setdefault(path + (key,), self._line(pos))
                pos = self._WS.match(s, m.end()).end() + 1  # ':'
                out[key], pos = self._val(pos, path + (key,))
                pos = self._WS.match(s, pos).end()
                if s[pos] == ",":
                    pos += 1
        if c == "[":
            out, pos = [], pos + 1
            while True:
                pos = self._WS.match(s, pos).end()
                if s[pos] == "]":
                    return out, pos + 1
                v, pos = self._val(pos, path + (len(out),))
                out.append(v)
                pos = self._WS.match(s, pos).end()
                if s[pos] == ",":
                    pos += 1
        if c == '"':
            m = self._STR.match(s, pos)
            return json.loads(m.group()), m.end()
        for word, v in (("true", True), ("false", False), ("null", None)):
            if s.startswith(word, pos):
                return v, pos + len(word)
        m = self._NUM.match(s, pos)
        return json.loads(m.group()) if m.group()[-1].isdigit() else float(m.group()), m.end()

_JSON: dict[str, JsonDoc] = {}

def J(rel: str, *path) -> Ref:
    """A value in a JSON file. Path items are keys, list indices, or {field: value} to pick a list element
    """
    if rel not in _JSON:
        _JSON[rel] = JsonDoc(rel)
    doc = _JSON[rel]
    node, real, key = doc.value, [], ""
    for p in path:
        if isinstance(p, dict):
            idx = [i for i, x in enumerate(node) if all(x.get(k) == v for k, v in p.items())]
            if not idx:
                sys.exit(f"{rel}: no element matching {p} under {key}")
            key += "[" + ", ".join(f"{k}={v}" for k, v in p.items()) + "]"
            p = idx[0]
        elif isinstance(p, int):
            key += f"[{p}]"
        else:
            key += ("." if key else "") + p
        node = node[p]
        real.append(p)
    return Ref(node, rel, doc.lines.get(tuple(real)), key)

def Y(rel: str, key: str) -> Ref:
    # A top-level key of a YAML file.
    return Ref(yaml.safe_load(text(rel))[key], rel, line_of(rel, rf"^{re.escape(key)}\s*:"), key)

def P(rel: str, name: str) -> Ref:
    # A module-level constant of a Python file (also from tuple assignments like `A, B = 1, 2`).
    for node in ast.parse(text(rel)).body:
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            pairs = [(tgt, node.value)]
            if isinstance(tgt, ast.Tuple) and isinstance(node.value, ast.Tuple):
                pairs = list(zip(tgt.elts, node.value.elts))
            for t, v in pairs:
                if isinstance(t, ast.Name) and t.id == name:
                    value = eval(compile(ast.Expression(v), rel, "eval"), {"__builtins__": {}})  # literals only
                    return Ref(value, rel, node.lineno, name)
    sys.exit(f"{rel}: no constant {name}")

def R(rel: str, pattern: str, conv=str) -> Ref:
    # The first match of a regex with one group, anywhere in a text file (code defaults, docs, notebooks).
    for i, line in enumerate(text(rel).splitlines(), 1):
        m = re.search(pattern, line)
        if m:
            return Ref(conv(m.group(1)), rel, i, m.group(0).strip())
    sys.exit(f"{rel}: nothing matches /{pattern}/")

def line_of(rel: str, pattern: str) -> int:
    return R(rel, f"({pattern})").line

def csv_rows(rel: str) -> list[dict]:
    return list(csv.DictReader(text(rel).splitlines()))

def jsonl(rel: str) -> list[dict]:
    return [json.loads(line) for line in text(rel).splitlines() if line.strip()]

# formatting
def pct(d):
    return lambda v: f"{v * 100:.{d}f}%"

def pts(d):
    # Signed percentage points with a real minus sign, and no '-0.0'
    def f(v):
        x = round(v * 100, d)
        return ("−" if x < 0 else "") + f"{abs(x):.{d}f}"
    return f

def times(d):
    return lambda v: f"{v:.{d}f}×"

def billions(d):
    return lambda v: f"{v / 1e9:.{d}f}B"

def thousands(v):
    return f"{v / 1000:.0f}k"

FORMATS = {
    "int": "{:,.0f}",
    "k": thousands,
    "pct0": pct(0),
    "pct1": pct(1),
    "pct2": pct(2),
    "x1": times(1),
    "x2": times(2),
    "f2": "{:.2f}",
    "f3": "{:.3f}",
    "f4": "{:.4f}",
    "b2": billions(2),
}

def apply(fmt, v) -> str:
    fmt = FORMATS.get(fmt, fmt) if isinstance(fmt, str) else fmt
    if fmt is None:
        return str(v)
    return fmt(v) if callable(fmt) else fmt.format(v)

# ledger
@dataclass
class Fact:
    id: str
    value: object
    text: str
    file: str | None = None
    line: int | None = None
    key: str | None = None
    formula: str | None = None
    inputs: list = field(default_factory=list)

class Ledger:
    def __init__(self):
        self.facts: dict[str, Fact] = {}
        self.used: list[str] = []

    def add(self, fid, ref: Ref, fmt=None):
        assert fid not in self.facts, fid
        self.facts[fid] = Fact(fid, ref.value, apply(fmt, ref.value), ref.file, ref.line, ref.key)

    def derive(self, fid, formula, value, fmt, inputs):
        assert fid not in self.facts, fid
        for i in inputs:
            assert i in self.facts, f"{fid}: unknown input {i}"
        self.facts[fid] = Fact(fid, value, apply(fmt, value), formula=formula, inputs=list(inputs))

    def __getitem__(self, fid):
        return self.facts[fid].value

    def use(self, fid) -> Fact:
        if fid not in self.facts:
            raise KeyError(f"template uses unknown fact {fid!r}")
        if fid not in self.used:
            self.used.append(fid)
            for i in self.facts[fid].inputs:  # inputs of a computed value are listed in the appendix too
                self.use(i)
        return self.facts[fid]

def anchor(fid):
    return "f-" + re.sub(r"[^a-z0-9]+", "-", fid.lower())

def href(f: Fact, prefix=""):
    if f.formula is not None:
        return "#" + anchor(f.id)
    return prefix + f.file + (f"#L{f.line}" if f.line else "")

# the facts
def build_ledger() -> Ledger:
    L = Ledger()
    add, der = L.add, L.derive
    # model: GGUF header (tools/model_stats.py), code constants, and how the 8 GB loader sizes the cache
    for k, meta in (("layers", "block_count"), ("experts", "expert_count"), ("topk", "expert_used_count")):
        add(f"model.{k}", J(MODEL, "meta", f"gemma4.{meta}"), "int")
    add("model.hidden", J(MODEL, "meta", "gemma4.embedding_length"), "{}")
    add("model.expert_ff", J(MODEL, "meta", "gemma4.expert_feed_forward_length"), "{}")
    add("model.gguf_repo", J(MODEL, "gguf", "repo"))
    add("model.gguf_rev", J(MODEL, "gguf", "revision"), lambda v: v[:8])
    add("model.params_total", J(MODEL, "params", "total"), billions(1))
    add("model.params_routed", J(MODEL, "params", "routed_experts"), billions(2))
    add("model.params_per_expert", J(MODEL, "params", "per_expert"), "int")
    add("model.params_shared", J(MODEL, "params", "shared"), billions(2))
    add("model.params_active", J(MODEL, "params", "active_per_token"), billions(2))
    add("model.bytes_per_expert", J(MODEL, "bytes", "per_expert_q4"), "int")
    add("model.bytes_per_param", J(MODEL, "bytes", "per_param_q4"), "{:.4f}")
    der(
        "model.n_experts",
        "layers × experts",
        L["model.layers"] * L["model.experts"],
        "int",
        ["model.layers", "model.experts"],
    )
    der(
        "model.active_routed",
        "top-k × layers × parameters per expert",
        L["model.topk"] * L["model.layers"] * L["model.params_per_expert"],
        billions(2),
        ["model.topk", "model.layers", "model.params_per_expert"],
    )
    der(
        "model.expert_mib",
        "bytes per expert / 2^20",
        L["model.bytes_per_expert"] / 2**20,
        "{:.2f} MiB",
        ["model.bytes_per_expert"],
    )
    der(
        "model.row_mib",
        "layers × bytes per expert / 2^20",
        L["model.layers"] * L["model.bytes_per_expert"] / 2**20,
        "{:.1f} MiB",
        ["model.layers", "model.bytes_per_expert"],
    )
    add("model.slots", P(COMMON, "K_SLOTS"), "int")
    add("model.thinking_budget", P(COMMON, "THINKING_BUDGET"), "int")
    add("model.dataset", P(COMMON, "LCB_DATASET"))
    add("model.const_bytes", P(COMMON, "BYTES_PER_EXPERT_Q4"), "int")
    der(
        "model.total_slots",
        "slots per layer × layers",
        L["model.slots"] * L["model.layers"],
        "int",
        ["model.slots", "model.layers"],
    )
    der(
        "model.cache_share",
        "slots per layer / experts per layer",
        L["model.slots"] / L["model.experts"],
        "pct1",
        ["model.slots", "model.experts"],
    )
    der(
        "model.cache_gib",
        "slots × layers × bytes per expert / 2^30",
        L["model.slots"] * L["model.layers"] * L["model.bytes_per_expert"] / 2**30,
        "{:.2f} GiB",
        ["model.slots", "model.layers", "model.bytes_per_expert"],
    )
    der("model.per_token", "layers × top-k", L["model.layers"] * L["model.topk"], "int", ["model.layers", "model.topk"])
    add("loader.vram", R(LOADER, r"vram_budget_gb=([\d.]+)", float), "{:.0f} GB")
    add("loader.reserve", R(LOADER, r"reserve_gb=([\d.]+)", float), "{:.1f} GB")

    # data and hardware
    for s in ("eval", "dev", "train"):
        add(f"splits.{s}", J(SPLITS, f"n_{s}"), "int")
        rel = TRACES.format(s)
        add(f"traced.{s}", Ref(len({r["problem_id"] for r in jsonl(rel)}), rel, None, "distinct problem_id"), "int")
    add("hw.kaggle", J(SUITE, "engine"), lambda v: "Kaggle 2× T4")
    add("hw.gen_gpu", R(REPORT_TPL, r"Ollama on the local (RTX 5050 Laptop) \(8 GB\)"), lambda v: v + " GPU")
    add("copy.gpu", J(COPY, "gpu"))
    gpu = [x.strip() for x in L["copy.gpu"].split(",")]  # name, pcie gen current/max, width current/max, driver
    der("copy.gpu_name", "field 1 of the nvidia-smi query in tools/time_expert_copy.py", gpu[0], None, ["copy.gpu"])
    der(
        "copy.pcie",
        "PCIe gen (field 2) and link width (field 4) of the same query",
        f"PCIe {gpu[1]}.0 ×{gpu[3]}",
        None,
        ["copy.gpu"],
    )

    # method settings: the config the main router run was launched with on Kaggle
    for k, fmt in (
        ("c", "{}"),
        ("gamma", "{}"),
        ("r0", "{}"),
        ("lam", "{}"),
        ("mu", "{}"),
        ("nu", "{}"),
        ("steps", "{}"),
        ("warmup", "{}"),
        ("accumulate", "{}"),
        ("window", "int"),
        ("rounds", "{}"),
    ):
        add(f"cfg.{k}", Y(ROUTER_CFG, k), fmt)
    add("cfg.lr", Y(ROUTER_CFG, "lr"), lambda v: f"{v:.0e}".replace("e-0", "e-"))
    add("cfg.optimizer", R(TRAIN_PY, r"torch\.optim\.(AdamW)\("))
    add("cfg.schedule", R(TRAIN_PY, r"0\.5 \* \(1 \+ math\.(cos)\("), lambda v: "cosine")

    # 4.1 baseline (moe_offload, 150 problems)
    add("base.n", J(BASE, "questions"), "int")
    add("base.pass", J(BASE, "pass_at_1"), "pct1")
    add("base.fifo", J(BASE, "fifo_miss_rate"), "pct1")
    rows = csv_rows(BASE_CSV)
    add(
        "base.misses_per_token",
        Ref(
            sum(float(r["fifo_misses_per_token"]) for r in rows) / len(rows),
            BASE_CSV,
            None,
            "mean of column fifo_misses_per_token",
        ),
        "{:.0f}",
    )
    add(
        "base.budget_hit",
        Ref(
            sum(r["budget_hit"] == "True" for r in rows) / len(rows),
            BASE_CSV,
            None,
            "share of rows with budget_hit = True",
        ),
        "pct0",
    )

    # 4.2 gate 1: eviction rules on the original routes, 29 slots in every layer
    for row in ("FIFO", "LRU", "LFRU", "Belady", "FIFO+phase", "LRU+phase"):
        k = row.lower().replace("+", "_")
        add(f"g1.{k}.miss", J(GATE1, {"row": row, "mode": "per_layer"}, "miss_rate"), "pct1")
        add(f"g1.{k}.tr", J(GATE1, {"row": row, "mode": "per_layer"}, "transfers_per_problem"), "int")
    for k in ("lru", "lfru", "belady"):
        der(
            f"g1.{k}.vs_fifo",
            f"{k} transfers / FIFO transfers",
            L[f"g1.{k}.tr"] / L["g1.fifo.tr"],
            "f2",
            [f"g1.{k}.tr", "g1.fifo.tr"],
        )
    der(
        "g1.fifo_over_belady",
        "FIFO transfers / Belady transfers",
        L["g1.fifo.tr"] / L["g1.belady.tr"],
        "x1",
        ["g1.fifo.tr", "g1.belady.tr"],
    )
    der(
        "g1.lfru_share",
        "(FIFO − LFRU) / (FIFO − Belady) transfers",
        (L["g1.fifo.tr"] - L["g1.lfru.tr"]) / (L["g1.fifo.tr"] - L["g1.belady.tr"]),
        "pct0",
        ["g1.fifo.tr", "g1.lfru.tr", "g1.belady.tr"],
    )

    # 4.3 gate 2: the predictor and ProbBelady
    add("g2.recall8", J(GATE2, "recall", "8"), "f2")
    add("g2.pb.miss", J(GATE2, "gate2", "prob_belady", "miss_rate"), "pct1")
    add("g2.pb.gap", J(GATE2, "gate2", "prob_belady", "gap_closed"), "pct1")
    add("g2.pf1.gap", J(GATE2, "gate2", "prob_belady_pf1", "gap_closed"), "pct1")
    add("target.gate2", R(DECISIONS, r"Gate 2's ≥ (\d+)% target", int), "{}%")

    # 4.4 phase 3: SMoE substitution
    add("smoe.eps", J(CALIB, "eps"), "{}")
    add("smoe.alpha", R(EVAL_MATRIX, r"name: smoe_a020.*alpha: ([\d.]+)", float), "{}")
    add("smoke.limit", R(KAGGLE_NB, r"LIMIT = (\d+)\s+#", int), "{}")
    add("smoke.samples", Y(EVAL_MATRIX, "samples"), "{}")
    for name, k in (("original", "original"), ("smoe_a020", "smoe")):
        add(f"smoke.{k}.tr", J(MAIN_TABLE, {"name": name}, "transfers_per_problem"), "k")
        add(f"smoke.{k}.pass", J(MAIN_TABLE, {"name": name}, "pass_at_1"), "pct1")

    # 4.5 phase 4: main router run, evaluated on 10 dev traces during training
    m = METRICS.format("ours")
    for step in (0, 133, 400):
        for k in ("transfers_prob", "output_kl", "usage_entropy"):
            add(f"train.{step}.{k}", J(m, {"step": step}, k), "f2" if k == "usage_entropy" else None)
    for step in (0, 133, 400):
        L.facts[f"train.{step}.transfers_prob"].text = thousands(L[f"train.{step}.transfers_prob"])
    L.facts["train.0.output_kl"].text = f"{L['train.0.output_kl']:.4f}"
    L.facts["train.400.output_kl"].text = f"{L['train.400.output_kl']:.3f}"
    der(
        "train.reduction",
        "step-0 / step-400 ProbBelady transfers",
        L["train.0.transfers_prob"] / L["train.400.transfers_prob"],
        "x2",
        ["train.0.transfers_prob", "train.400.transfers_prob"],
    )
    der(
        "train.first_round",
        "(step 0 − step 133) / (step 0 − step 400) ProbBelady transfers",
        (L["train.0.transfers_prob"] - L["train.133.transfers_prob"])
        / (L["train.0.transfers_prob"] - L["train.400.transfers_prob"]),
        "pct0",
        ["train.0.transfers_prob", "train.133.transfers_prob", "train.400.transfers_prob"],
    )

    # 4.6 final evaluation (local Ollama, 65 eval problems)
    add("final.n_problems", J(FINAL, "n_problems"), "int")
    for r in ROUTERS:
        add(f"final.samples.{r}", J(FINAL, "samples", r), "int")
        add(f"final.pass.{r}", J(FINAL, "pass_at_1", r), "pct1")
        for d in ("easy", "medium", "hard"):
            add(f"final.pass.{d}.{r}", J(FINAL, "pass_at_1_by_difficulty", d, r), "pct1")
        for p in POLICIES:
            add(f"final.tr.{r}.{p}", J(FINAL, "transfers", {"routers": r, "policy": p}, "transfers_per_sample"), "int")
            add(f"final.miss.{r}.{p}", J(FINAL, "transfers", {"routers": r, "policy": p}, "miss_rate"), "pct1")
        for k, fmt in (("tokens", "int"), ("answer_truncated", "pct1"), ("distinct", "{:.0f}")):
            add(f"final.{k}.{r}", J(FINAL, "lengths_and_usage", k, r), fmt)
    for d in ("easy", "medium", "hard"):
        add(f"final.problems.{d}", J(FINAL, "pass_at_1_by_difficulty", d, "problems"), "int")
    for k in ("diff", "lo", "hi"):
        add(f"final.pass.{k}", J(FINAL, "pass_at_1", "diff_ci", k), pts(1))
    add("final.equivalent", J(FINAL, "pass_at_1", "equivalent_3pp"), lambda v: "yes" if v else "no")
    add("stats.margin", R(STATS, r"def equivalent\(ci, margin=([\d.]+)\)", float), lambda v: f"{v * 100:.0f}")
    add("final.reduction", J(FINAL, "headline", "reduction"), "x1")
    for k in ("ratio", "lo", "hi"):
        add(f"final.ratio.{k}", J(FINAL, "headline", "ratio_ci", k), "f3")
    der(
        "final.vs_belady",
        "original Belady transfers / trained ProbBelady transfers",
        L["final.tr.original.belady"] / L["final.tr.ours.prob_belady"],
        "x1",
        ["final.tr.original.belady", "final.tr.ours.prob_belady"],
    )

    # 4.7 ablation: all saved routers rescored on the 130 dev traces
    for run in DEV_RUNS:
        add(f"dev.{run}.output_kl", J(DEV, run, "output_kl"), "f4")
        add(f"dev.{run}.transfers_prob", J(DEV, run, "transfers_prob"), "int")
        add(f"dev.{run}.gap_share", J(DEV, run, "gap_share"), "f3")
    add("dev.n_traces", J(DEV, "original", "n_traces"), "int")
    add("dev.n_problems", J(DEV, "original", "n_problems"), "int")
    add("dev.pair.ratio", J(DEV, "matched_pair", "transfers_prob", "ratio"), "x2")
    add("dev.pair.lo", J(DEV, "matched_pair", "transfers_prob", "ci95", 0), "f3")
    add("dev.pair.hi", J(DEV, "matched_pair", "transfers_prob", "ci95", 1), "f3")
    add("dev.pair.wins", J(DEV, "matched_pair", "wins"), "int")
    add("dev.pair.n", J(DEV, "matched_pair", "n_problems"), "int")
    add("dev.pair.kl_ratio", J(DEV, "matched_pair", "output_kl", "ratio"), "f3")
    der("dev.pair.kl_more", "output-KL ratio − 1", L["dev.pair.kl_ratio"] - 1, "pct0", ["dev.pair.kl_ratio"])
    x0, y0 = L["dev.mu0_133.output_kl"], L["dev.mu0_133.transfers_prob"]
    x1, y1 = L["dev.mu0_lam03_s1_133.output_kl"], L["dev.mu0_lam03_s1_133.transfers_prob"]
    x, y = L["dev.mu01_s1_133.output_kl"], L["dev.mu01_s1_133.transfers_prob"]
    der(
        "dev.equal_kl",
        "μ=0.1 transfers / μ=0 transfers at μ=0.1's KL, on the line through the two μ=0 points (λ=0.1, λ=0.3 seed 1)",
        y / (y0 + (y1 - y0) * (x - x0) / (x1 - x0)),
        "x2",
        [
            "dev.mu01_s1_133.transfers_prob",
            "dev.mu01_s1_133.output_kl",
            "dev.mu0_133.transfers_prob",
            "dev.mu0_133.output_kl",
            "dev.mu0_lam03_s1_133.transfers_prob",
            "dev.mu0_lam03_s1_133.output_kl",
        ],
    )
    der("dev.saving_lo", "1 − equal-KL transfer ratio", 1 - L["dev.equal_kl"], "pct0", ["dev.equal_kl"])
    der("dev.saving_hi", "1 − matched-pair transfer ratio", 1 - L["dev.pair.ratio"], "pct0", ["dev.pair.ratio"])
    for fam, runs in (
        ("mu0", ("mu0_133", "mu0_266", "mu0_lam03_133", "mu0_lam03_s1_133")),
        ("mu01", ("mu01_s1_133", "ours_400")),
    ):
        ids = [f"dev.{r}.gap_share" for r in runs]
        der(f"dev.gap.{fam}.lo", "min gap / Belady over " + ", ".join(runs), min(L[i] for i in ids), "f2", ids)
        der(f"dev.gap.{fam}.hi", "max gap / Belady over " + ", ".join(runs), max(L[i] for i in ids), "f2", ids)
    # the same comparison on the 10 dev traces the runs scored themselves on (their own metrics.json, step 133)
    for run in ("ours", "mu0_lam03", "mu01_s1", "mu0_lam03_s1"):
        for k in ("output_kl", "transfers_prob"):
            add(f"self.{run}.{k}", J(METRICS.format(run), {"step": 133}, k), "f4" if k == "output_kl" else "int")
    for seed, a, b in ((0, "ours", "mu0_lam03"), (1, "mu01_s1", "mu0_lam03_s1")):
        der(
            f"self.ratio.s{seed}",
            f"{a} / {b} ProbBelady transfers, step 133",
            L[f"self.{a}.transfers_prob"] / L[f"self.{b}.transfers_prob"],
            "f2",
            [f"self.{a}.transfers_prob", f"self.{b}.transfers_prob"],
        )
    pairs = [("mu01_s1", "ours"), ("mu0_lam03_s1", "mu0_lam03")]
    ids = [f"self.{r}.{k}" for p in pairs for r in p for k in ("output_kl", "transfers_prob")]
    der(
        "self.seed_spread",
        "max |seed 1 / seed 0 − 1| over output KL and transfers, both runs",
        max(
            abs(L[f"self.{a}.{k}"] / L[f"self.{b}.{k}"] - 1) for a, b in pairs for k in ("output_kl", "transfers_prob")
        ),
        "pct1",
        ids,
    )

    # 4.8 copy timing on the local GPU
    add("copy.expert_bytes", J(COPY, "expert_bytes"), "int")
    add("copy.us", J(COPY, "us_per_expert", "batch"), "{:.0f} µs")
    add("copy.gbps", J(COPY, "gb_per_s", "batch"), "{:.1f} GB/s")
    add("copy.group", R(COPY_PY, r"a\.repeats // 4, (\d+)\)", int), "{}")
    for r in ROUTERS:
        for p in POLICIES:
            sel = {"routers": r, "policy": p}
            add(f"copy.gb.{r}.{p}", J(COPY, "per_sample", sel, "gb_per_sample"), "{:,.0f} GB")
            add(f"copy.s.{r}.{p}", J(COPY, "per_sample", sel, "s_batch"), "{:.1f} s")
            add(f"copy.ms.{r}.{p}", J(COPY, "per_sample", sel, "ms_per_token_batch"), "{:.1f} ms")

    # 7. demo
    add("demo.problem", J(DEMO, "problem", "id"))
    for r in ROUTERS:
        add(f"demo.lru.{r}", J(DEMO, "traces", r, "reference", "lru"), "int")
    der(
        "demo.lru.ratio",
        "original / trained LRU copies for this answer",
        L["demo.lru.original"] / L["demo.lru.ours"],
        "x1",
        ["demo.lru.original", "demo.lru.ours"],
    )
    return L

# cross-checks
def verify(L: Ledger) -> list[str]:
    """Recompute saved summaries from the raw files they were made from, and check that numbers which must agree
    across independent files do. Returns the list of checks (rendered into the appendix); exits on any mismatch."""
    done = []

    def check(desc, a, b, tol=1e-9):
        ok = a == b if not isinstance(a, float) and not isinstance(b, float) else math.isclose(a, b, rel_tol=tol)
        if not ok:
            sys.exit(f"cross-check failed: {desc}: {a!r} != {b!r}")
        done.append(desc)

    # final comparison: results.json from per_sample.json (mean over each problem's samples, then over problems)
    ps = json.loads(text(FINAL_SAMPLES))
    probs = sorted({r["problem"] for r in ps["original"]} & {r["problem"] for r in ps["ours"]})

    def per_problem(side, key):
        by = {}
        for r in ps[side]:
            by.setdefault(r["problem"], []).append(float(r[key]))
        return sum(sum(by[p]) / len(by[p]) for p in probs) / len(probs)

    check(f"`{FINAL}` covers the problems both sides of `{FINAL_SAMPLES}` have", L["final.n_problems"], len(probs))
    for r in ROUTERS:
        check(
            f"pass@1 ({r}) in `{FINAL}` = mean of `ac` in `{FINAL_SAMPLES}`", L[f"final.pass.{r}"], per_problem(r, "ac")
        )
        check(f"answers ({r}) in `{FINAL}` = rows in `{FINAL_SAMPLES}`", L[f"final.samples.{r}"], len(ps[r]))
        for p in POLICIES:
            check(
                f"{r}/{p} transfers in `{FINAL}` = mean of `{p}` in `{FINAL_SAMPLES}`",
                L[f"final.tr.{r}.{p}"],
                per_problem(r, p),
            )
    # the original routes are the same traces in gate 1, gate 2 and the final comparison
    check(f"original FIFO transfers: `{GATE1}` = `{FINAL}`", L["g1.fifo.tr"], L["final.tr.original.fifo"])
    check(f"original Belady transfers: `{GATE1}` = `{FINAL}`", L["g1.belady.tr"], L["final.tr.original.belady"])
    check(
        f"original ProbBelady miss rate: `{GATE2}` = `{FINAL}`", L["g2.pb.miss"], L["final.miss.original.prob_belady"]
    )
    # dev rescoring: summary.json from the per-trace jsonl files
    for run in DEV_RUNS:
        rows = jsonl(DEV_JSONL.format(run))
        for k in ("output_kl", "transfers_prob"):
            check(
                f"dev {run} {k} in `{DEV}` = mean over `{DEV_JSONL.format(run)}`",
                L[f"dev.{run}.{k}"],
                sum(r[k] for r in rows) / len(rows),
            )
    # baseline: pass@1 from the per-problem verdicts
    rows = csv_rows(BASE_CSV)
    check(
        f"baseline pass@1 in `{BASE}` = share of AC verdicts in `{BASE_CSV}`",
        round(L["base.pass"], 4),
        round(sum(r["verdict"] == "AC" for r in rows) / len(rows), 4),
    )
    # the expert size is the same in the GGUF, the code constant and the copy-timing run
    check(f"bytes per expert: GGUF (`{MODEL}`) = `{COMMON}`", L["model.bytes_per_expert"], L["model.const_bytes"])
    check(f"bytes per expert: GGUF = copy-timing run `{COPY}`", L["model.bytes_per_expert"], L["copy.expert_bytes"])
    check(
        f"copy time = transfers × µs per expert (`{COPY}`)",
        L["copy.s.ours.prob_belady"],
        L["final.tr.ours.prob_belady"] * L["copy.us"] / 1e6,
    )
    # the demo's bundled data is the same as the saved results
    D = J(DEMO).value
    for r in ROUTERS:
        for p in POLICIES:
            x = next(t for t in D["final"]["transfers"] if t["routers"] == r and t["policy"] == p)
            check(f"`{DEMO}` final {r}/{p} transfers = `{FINAL}`", x["transfers_per_sample"], L[f"final.tr.{r}.{p}"])
    check(f"`{DEMO}` slots per layer = `{COMMON}` K_SLOTS", D["slots"], L["model.slots"])
    check(
        f"`{DEMO}` layers / experts / top-k = GGUF",
        (D["layers"], D["experts"], D["k"]),
        (L["model.layers"], L["model.experts"], L["model.topk"]),
    )
    return done

# render
def render_md(L: Ledger, checks: list[str]) -> str:
    def f(fid, fmt=None, bold=False):
        fa = L.use(fid)
        t = fa.text if fmt is None else apply(fmt, fa.value)
        title = (fa.formula if fa.formula is not None else fa.key).replace('"', "'")
        s = f'[{t}]({href(fa)} "{title}")'
        return f"**{s}**" if bold else s

    def v(fid, fmt=None):
        fa = L.use(fid)
        return fa.text if fmt is None else apply(fmt, fa.value)

    def at(rel, pattern, label=None):
        """A link to the line of a file that matches a regex (fails the build if the line is gone)."""
        return f"[{label or rel}]({rel}#L{line_of(rel, pattern)})"

    env = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True, autoescape=False)
    tpl = env.from_string(TEMPLATE.read_text(encoding="utf-8"))
    body = tpl.render(f=f, v=v, at=at)
    return body + appendix(L, checks)

def appendix(L: Ledger, checks: list[str]) -> str:
    out = [
        "",
        "## Appendix: where every number comes from",
        "",
        (
            "Generated by [`reports/build_reports.py`](reports/build_reports.py) from "
            "[`reports/WRITEUP.md.j2`](reports/WRITEUP.md.j2). Each number in the text links to the line of the file "
            "it was read from; computed numbers link to their formula below. "
            "`python reports/build_reports.py --check` exits with an error if this file no longer matches its sources."
        ),
        "",
    ]
    direct = [L.facts[i] for i in L.used if L.facts[i].formula is None]
    derived = [L.facts[i] for i in L.used if L.facts[i].formula is not None]
    files = list(dict.fromkeys(fa.file for fa in direct))
    out += [f"### Read from files ({len(direct)} values, {len(files)} files)", ""]
    for rel in files:
        out += [f"**[`{rel}`]({rel})**", "", "| Value | Line | Key |", "|---|---|---|"]
        for fa in sorted((x for x in direct if x.file == rel), key=lambda x: (x.line or 0, x.key)):
            line = f"[{fa.line}]({rel}#L{fa.line})" if fa.line else "–"
            out.append(f'| <a id="{anchor(fa.id)}"></a>{fa.text} | {line} | `{fa.key}` |')
        out.append("")
    out += [f"### Computed ({len(derived)} values)", "", "| Value | Formula | Inputs |", "|---|---|---|"]
    for fa in derived:
        ins = ", ".join(f"[{L.facts[i].text}]({href(L.facts[i])})" for i in fa.inputs)
        out.append(f'| <a id="{anchor(fa.id)}"></a>{fa.text} | {fa.formula} | {ins} |')
    out += ["", f"### Cross-checks run by the build ({len(checks)}, all passed)", ""]
    out += [f"- {c}" for c in checks]
    return "\n".join(out) + "\n"

def render_js(L: Ledger) -> str:
    rows = []
    for fid, fa in L.facts.items():
        d = {k: v for k, v in asdict(fa).items() if k != "id" and v not in (None, [])}
        rows.append(f"  {json.dumps(fid)}: {json.dumps(d, ensure_ascii=False)}")
    return (
        "// generated by reports/build_reports.py: every value the demo shows, with the file (relative to Project/)\n"
        "// and line it was read from, or the formula and inputs it was computed from.\n"
        "window.DEMO_FACTS = {\n" + ",\n".join(rows) + "\n};\n"
    )

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only compare; exit 1 if a file is out of date")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # the diff has non-ASCII text; don't crash on a legacy Windows console
        sys.stdout.reconfigure(errors="replace")
    L = build_ledger()
    checks = verify(L)
    outputs = {OUT_MD: render_md(L, checks), OUT_JS: render_js(L)}
    stale = []
    for path, new in outputs.items():
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        if old == new:
            continue
        if a.check:
            stale.append(path)
            diff = difflib.unified_diff(old.splitlines(), new.splitlines(), str(path), "rebuilt", lineterm="", n=1)
            print("\n".join(list(diff)[:60]))
        else:
            path.write_text(new, encoding="utf-8", newline="\n")
            print(f"wrote {path.relative_to(PROJECT)}")
    print(f"{len(L.facts)} facts, {len(L.used)} used in WRITEUP.md, {len(checks)} cross-checks passed")
    if stale:
        sys.exit("out of date: " + ", ".join(str(p.relative_to(PROJECT)) for p in stale))

if __name__ == "__main__":
    main()