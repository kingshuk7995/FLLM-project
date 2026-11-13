"""Build the Kaggle notebook for the mu = 0 ablation (Gate 4: does L_pred shrink the gap?).

    python build_mu0_notebook.py     -> kaggle/mu0_ablation.ipynb

It trains the routers exactly like the main run (configs/train_router.yaml) except mu = 0, and stops right after
the dev evaluation at STOP_STEP. The main run (mu = 0.1) has dev evaluations at the round boundaries, steps 133 and
266, with the same learning-rate schedule, so the two can be compared there directly.

The first run (kaggle/mu0_ablation_run.ipynb) stopped at step 133. This notebook continues it to step 266 from the
step-133 checkpoint.

    python build_mu0_notebook.py --mu 0.3     -> kaggle/mu03_ablation.ipynb

builds the same job for another mu (from step 0, to step 133 by default), for a third point next to mu = 0 and 0.1.

    python build_mu0_notebook.py --lam 0.3    -> kaggle/mu0_lam03_ablation.ipynb

mu = 0 with a stronger miss term: mu = 0 with lambda = 0.1 stalls at a much lower output KL than the mu = 0.1 run,
so this is the way to get a mu = 0 point at a comparable KL.

    python build_mu0_notebook.py --mu 0.1 --seed 1           -> kaggle/mu01_s1_ablation.ipynb
    python build_mu0_notebook.py --lam 0.3 --seed 1          -> kaggle/mu0_lam03_s1_ablation.ipynb

repeat a run with another seed (other training windows and initial randomness), to see how much of a difference
between runs is noise.
"""

import argparse
import json
import os

from build_kaggle_notebook import FILES, HERE, code, md

INTRO = r"""
# Ablation: router training with μ = 0

The main router (`router/ours`) was trained with `L_KL + λ·L_miss + μ·L_pred + ν·L_util` and λ = μ = ν = 0.1.
This notebook trains the same routers with **μ = 0** (no predictability term) and everything else unchanged:
same train/dev traces, starting predictor, layer weights and learning-rate schedule.

The claim under test is that μ > 0 gives a **smaller gap** (ProbBelady transfers minus Belady transfers) **at similar
output KL**. The first run stopped at step 133 (`mu0_ablation_run.ipynb`); there μ = 0 had a much lower KL than
μ = 0.1 (0.0086 vs 0.0139), so the two were not comparable at equal KL. This run continues μ = 0 to **step 266**
(end of round 2), where the μ = 0.1 run was also evaluated, and its KL should get close to μ = 0.1's step-133 KL.
The last cell compares both at the same step and at the closest output KL.

**Setup** (works from any Kaggle account)
1. Inputs (*Add Input*):
   * the dataset made from `moecache_mu0_data.zip` (see `tools/pack_mu0_dataset.py`), as in the first run;
   * **the output of the first run** (*Your Work → Notebooks →* the μ = 0 notebook, the version that reached
     step 133). Training then resumes from its step-133 checkpoint; the log says `resumed from ...: step 133`.
     Without it, training starts from step 0 and takes about twice as long.
2. Settings: **GPU T4 x2**, **Internet on** (the 13 GB GGUF is downloaded from Hugging Face).
3. *Save & Run All (Commit)*.

**Time**: from the step-133 checkpoint about 3 h (setup ~10 min, 133 steps at ~1 min, a predictor refit and a dev
evaluation); from scratch about 5.5 h. If the session ends early, attach *this* notebook's latest output as well and
run again: training resumes from the last checkpoint (saved every 20 steps).

**Output**: `data/router/mu0/metrics.json` (dev evaluations at steps 0, 133, 266) and `router.pt`, plus the
comparison at the end of this notebook.
"""

OTHER_MU_INTRO = r"""
# Ablation: router training with μ = {mu}

The main router (`router/ours`) was trained with `L_KL + λ·L_miss + μ·L_pred + ν·L_util` and λ = μ = ν = 0.1;
`mu0_ablation.ipynb` trains it with μ = 0. This notebook trains the same routers with **μ = {mu}** and everything
else unchanged (same traces, starting predictor, layer weights and learning-rate schedule), to see how the results
move with the weight of the predictability term: μ = 0, 0.1, {mu}.

It starts from step 0 and stops right after the dev evaluation at **step {stop}**, where the μ = 0.1 run was also
evaluated, then compares the two at the same step and at the closest output KL.

**Setup** (works from any Kaggle account)
1. *Add Input →* the dataset made from `moecache_mu0_data.zip` (`tools/pack_mu0_dataset.py`). From another
   account, either upload the zip again as a new dataset or have the owner share theirs (*Dataset → Settings →
   Sharing*).
2. Settings: **GPU T4 x2**, **Internet on** (the 13 GB GGUF is downloaded from Hugging Face).
3. *Save Version → Save & Run All (Commit)*. Only committed versions keep their output files.

**Time**: about 2.5 h for 133 steps (setup ~10 min, ~1 min per step, a predictor refit and two dev evaluations).
If the session ends early, attach *this* notebook's latest output as well and run again: training resumes from the
last checkpoint (saved every 20 steps).

**Output**: `data/router/{name}/metrics.json` and `router.pt`, plus the comparison at the end of this notebook.
"""

LAM_INTRO = r"""
# Ablation: router training with μ = {mu}, λ = {lam}

The main router (`router/ours`) was trained with `L_KL + λ·L_miss + μ·L_pred + ν·L_util` and λ = μ = ν = 0.1.
Trained with μ = 0 (no predictability term) and λ = 0.1, the routers stop improving after round 1, at about half
the output KL of the μ = 0.1 run (0.0088 against 0.0139 at step 133), so the two cannot be compared at equal KL.

This notebook trains with **μ = {mu}** and a stronger miss term, **λ = {lam}**, everything else unchanged, to get a μ = 0
point at an output KL closer to μ = 0.1's. Even if the KL does not match, it gives a second μ = 0 point, so the
transfers of μ = 0 and μ = 0.1 can be compared at equal KL by interpolation. It starts from step 0 and stops right
after the dev evaluation at **step {stop}**, where the μ = 0.1 run was also evaluated.

**Setup** (works from any Kaggle account)
1. *Add Input →* the dataset made from `moecache_mu0_data.zip` (`tools/pack_mu0_dataset.py`). Nothing else: this
   run starts from step 0 and writes to its own folder, `data/router/{name}/`.
2. Settings: **GPU T4 x2**, **Internet on** (the 13 GB GGUF is downloaded from Hugging Face).
3. *Save Version → Save & Run All (Commit)*. Only committed versions keep their output files.

**Time**: about 2.5 h for 133 steps. If the session ends early, attach *this* notebook's latest output as well and
run again: training resumes from the last checkpoint (saved every 20 steps).

**Output**: `data/router/{name}/metrics.json` and `router.pt`, plus the comparison at the end of this notebook.
"""

SEED_INTRO = r"""
# Seed repeat: router training with μ = {mu}, λ = {lam}, seed {seed}

The ablations compare runs that differ in their loss weights, each run once (seed 0). In particular, at the same
output KL (step 133), μ = 0.1 needed 30% fewer transfers than μ = 0 with λ = 0.3. This notebook repeats one of those
runs, **μ = {mu}, λ = {lam}**, with **seed {seed}**: other random training windows and initial randomness, everything
else unchanged. The difference between this run and its seed-0 twin shows how much of the ablation's differences
could be noise.

It starts from step 0 and stops right after the dev evaluation at **step {stop}**, then compares with the μ = 0.1
run (seed 0) at the same step and at the closest output KL.

**Setup** (works from any Kaggle account)
1. *Add Input →* the dataset made from `moecache_mu0_data.zip` (`tools/pack_mu0_dataset.py`). Nothing else: this
   run starts from step 0 and writes to its own folder, `data/router/{name}/`.
2. Settings: **GPU T4 x2**, **Internet on** (the 13 GB GGUF is downloaded from Hugging Face).
3. *Save Version → Save & Run All (Commit)*. Only committed versions keep their output files.

**Time**: about 2.5 h for 133 steps. If the session ends early, attach *this* notebook's latest output as well and
run again: training resumes from the last checkpoint (saved every 20 steps).

**Output**: `data/router/{name}/metrics.json` and `router.pt`, plus the comparison at the end of this notebook.
"""

CONFIG = r"""
import time

T0 = time.time()
BUDGET_H = 11.0      # stop launching work after this many hours; the run normally ends at STOP_STEP well before
STOP_STEP = 266      # end of round 2 of the main run's schedule (400 steps, 3 rounds); the first run used 133
MU = 0.0
LAM = 0.1            # weight of L_miss; 0.1 in the main run
SEED = 0             # 0 in all the other runs
NAME = "mu0"
"""

INSTALL = r"""
import subprocess
import sys


def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True, check=False)
    print((r.stdout + r.stderr)[-1500:], flush=True)
    return r.returncode


if sh(f"{sys.executable} -m pip install -q 'transformers==5.20.2'") != 0:
    sh(f"{sys.executable} -m pip install -q -U transformers")
sh(f"{sys.executable} -m pip install -q numba pyyaml")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /kaggle/working | tail -1; free -g | head -2")
"""

WRITE_CONFIG = r"""
# same settings as configs/train_router.yaml (the mu = 0.1 run), except name, mu, lam, seed and stop_step
import yaml

base = yaml.safe_load(open("/kaggle/working/code/configs/train_router.yaml"))
cfg = dict(base, name=NAME, mu=MU, lam=LAM, seed=SEED, stop_step=STOP_STEP)
yaml.safe_dump(cfg, open("/kaggle/working/code/configs/train_router_mu0.yaml", "w"))
print(yaml.safe_dump(cfg))
"""

RUN = r"""
import os

env = dict(os.environ, MOECACHE_DATA="/kaggle/working/data", TOKENIZERS_PARALLELISM="false")
cmd = [sys.executable, "-m", "moecache.pipeline", "phase4", "--config", "configs/train_router_mu0.yaml",
       "--budget-h", str(BUDGET_H - (time.time() - T0) / 3600)]
print(" ".join(cmd), flush=True)
subprocess.check_call(cmd, cwd="/kaggle/working/code", env=env)
"""

COMPARE = r"""
import json
import math

data = "/kaggle/working/data/router"
ours = json.load(open(f"{data}/ours/metrics.json"))  # the mu = 0.1 run, from the dataset
mu0 = json.load(open(f"{data}/{NAME}/metrics.json"))
this = f"mu={MU:g}" + ("" if LAM == 0.1 else f",lam={LAM:g}") + ("" if SEED == 0 else f",s{SEED}")
cols = ["output_kl", "lru_misses", "transfers_prob", "belady_misses", "gap", "miss_rate_prob", "usage_entropy"]


def at(metrics, step):
    rows = [m for m in metrics if m["step"] == step]
    return rows[0] if rows else None


def rel_gap(m):  # the gap as a share of the inherent (Belady) misses
    return m["gap"] / m["belady_misses"]


print(f"{'':22s}" + "".join(f"{c:>16s}" for c in cols + ["gap/belady"]))
for step in sorted({m["step"] for m in mu0}):
    for name, metrics in (("mu=0.1", ours), (this, mu0)):
        m = at(metrics, step)
        if m is not None:
            print(f"{name:>16s} @{step:<4d}" + "".join(f"{v:16.5g}" for v in [m[c] for c in cols] + [rel_gap(m)]))

print(f"\nsame step (mu=0.1 / {this}):")
for step in sorted({m["step"] for m in mu0} & {m["step"] for m in ours} - {0}):
    a, b = at(ours, step), at(mu0, step)
    print(f"  step {step}: " + "  ".join(f"{k} {a[k] / b[k]:.3f}" for k in ("transfers_prob", "gap", "output_kl"))
          + f"  | gap/Belady {rel_gap(a):.3f} vs {rel_gap(b):.3f}")

# The claim is about the gap at similar output KL: pair each evaluation of this run with the mu = 0.1 one closest in KL.
print(f"\nclosest output KL (mu=0.1 / {this}):")
pairs = []
for b in (m for m in mu0 if m["step"] > 0):  # mu0: this run, whatever its mu
    a = min((m for m in ours if m["step"] > 0), key=lambda m: abs(math.log(m["output_kl"] / b["output_kl"])))
    pairs.append((a, b))
    print(f"  mu=0.1 @{a['step']} vs {this} @{b['step']}: output_kl {a['output_kl'] / b['output_kl']:.3f}  "
          f"transfers_prob {a['transfers_prob'] / b['transfers_prob']:.3f}  "
          f"| gap/Belady {rel_gap(a):.3f} vs {rel_gap(b):.3f}")

if pairs:
    a, b = min(pairs, key=lambda p: abs(math.log(p[0]["output_kl"] / p[1]["output_kl"])))
    kl = a["output_kl"] / b["output_kl"]
    lower = "mu=0.1" if rel_gap(a) < rel_gap(b) else this
    print("\nverdict: gap/Belady lower at", lower, f"(mu=0.1 @{a['step']} vs {this} @{b['step']})",
          "| KL matched within 20%" if abs(kl - 1) < 0.2 else f"| KL not matched (ratio {kl:.2f}): compare with care",
          "| 10 dev traces, one seed")
else:
    print("no dev evaluation after step 0 yet: attach this notebook's output and run again")
"""


def code_cells():
    """The project's code as %%writefile cells, written to /kaggle/working/code (shared with build_dev_eval_notebook)."""
    cells = [md("## Code (written to `/kaggle/working/code`)")]
    cells.append(code("import os; os.makedirs('/kaggle/working/code', exist_ok=True)"))
    for f in FILES:
        rel = os.path.relpath(f, HERE).replace(os.sep, "/")
        with open(f, encoding="utf-8") as fh:
            src = fh.read()
        d = os.path.dirname(rel)
        path = f"/kaggle/working/code/{rel}"
        mk = f"import os; os.makedirs('/kaggle/working/code/{d}', exist_ok=True)\n" if d else ""
        if not src.strip():  # IPython rejects %%writefile with an empty body
            cells.append(code(mk + f"open('{path}', 'w').close()"))
            continue
        if mk:
            cells.append(code(mk))
        cells.append(code(f"%%writefile {path}\n" + src))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=0.1, help="weight of L_miss (0.1 in the main run)")
    ap.add_argument("--seed", type=int, default=0, help="0 in all the earlier runs")
    ap.add_argument("--stop-step", type=int, default=None, help="default: 266 for mu = 0 (continues run 1), else 133")
    a = ap.parse_args()
    tag = f"{a.mu:g}".replace(".", "")
    name = f"mu{tag}" + ("" if a.lam == 0.1 else "_lam" + f"{a.lam:g}".replace(".", ""))
    name += f"_s{a.seed}" if a.seed else ""
    if a.mu == 0 and a.lam == 0.1 and a.seed == 0 and a.stop_step in (None, 266):
        intro, config = INTRO, CONFIG
    else:
        stop = a.stop_step or 133
        if a.seed:
            intro = SEED_INTRO.format(mu=f"{a.mu:g}", lam=f"{a.lam:g}", seed=a.seed, stop=stop, name=name)
        elif a.lam == 0.1:
            intro = OTHER_MU_INTRO.format(mu=f"{a.mu:g}", stop=stop, name=name)
        else:
            intro = LAM_INTRO.format(mu=f"{a.mu:g}", lam=f"{a.lam:g}", stop=stop, name=name)
        config = (
            CONFIG.replace("STOP_STEP = 266 ", f"STOP_STEP = {stop} ")
            .replace("; the first run used 133", "")
            .replace("end of round 2", f"end of round {stop // 133}")
            .replace("MU = 0.0", f"MU = {a.mu!r}")
            .replace("LAM = 0.1 ", f"LAM = {a.lam!r} ")
            .replace("SEED = 0 ", f"SEED = {a.seed} ")
            .replace('NAME = "mu0"', f'NAME = "{name}"')
        )
    cells = [md(intro), code(config), code(INSTALL)] + code_cells()
    label = f"μ = {a.mu:g}" + ("" if a.lam == 0.1 else f", λ = {a.lam:g}") + (f", seed {a.seed}" if a.seed else "")
    cells += [
        md(f"## Train with {label}"),
        code(WRITE_CONFIG),
        code(RUN),
        md(f"## {label} vs μ = 0.1 on dev"),
        code(COMPARE),
    ]
    nb = dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python"),
            kaggle=dict(accelerator="nvidiaTeslaT4", isInternetEnabled=True, isGpuEnabled=True),
        ),
    )
    dst = os.path.join(HERE, "kaggle", f"{name}_ablation.ipynb")
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        json.dump(nb, f, indent=1)
    print("wrote", dst, f"({os.path.getsize(dst) / 1024:.0f} KB, {len(cells)} cells, {len(FILES)} files)")
    if os.path.getsize(dst) >= 1_000_000:
        raise SystemExit("notebook is over Kaggle's 1 MB source limit")

if __name__ == "__main__":
    main()