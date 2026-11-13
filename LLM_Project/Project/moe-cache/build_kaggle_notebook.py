"""Bundle moecache into one self-contained Kaggle notebook, the same way moe_offload does it.

    python build_kaggle_notebook.py     -> kaggle/moecache_kaggle.ipynb

Every source file becomes a %%writefile cell, so the notebook needs no dataset for the code.
"""

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# tools that only run on the local PC after the Kaggle phases (Ollama on Windows, report building)
LOCAL_ONLY = {
    "eval_ours_ollama.py",
    "report_data.py",
    "build_report.py",
    "pack_mu0_dataset.py",
    "fetch_kaggle_outputs.py",
    "pack_dev_eval_dataset.py",
    "time_expert_copy.py",
    "export_demo_data.py",
}
FILES = sorted(
    glob.glob(os.path.join(HERE, "moecache", "**", "*.py"), recursive=True)
    + [f for f in glob.glob(os.path.join(HERE, "tools", "*.py")) if os.path.basename(f) not in LOCAL_ONLY]
    + glob.glob(os.path.join(HERE, "configs", "*.yaml"))
    + [os.path.join(HERE, "data", "splits.json")]
)


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(keepends=True))


def code(s):
    return dict(
        cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(keepends=True)
    )


INTRO = r"""
# Cache-aware routing for offloaded MoE (Gemma 4 26B-A4B)

Run this notebook once **per phase**: choose `PHASE` below, then *Save & Run All (Commit)*.

| Phase | Time on 2×T4 | Input from earlier versions | Output |
|---|---|---|---|
| `phase1` | one session per split group; ≈4 h eval + dev, ≈8 h train | none | `data/gen`, `data/grade`, `data/traces` |
| `gates` | minutes | phase 1 | Gate 1 table |
| `phase2` | ≈1 h | phase 1 | `data/predictor.pt`, Gate 2 table |
| `phase3` | ≈2 h | phase 1, 2 | `data/calibrated_smoe.json`, layer weights |
| `phase4` | ≈10 h (one 12 h session) | phase 1, 2, 3 | `data/router/ours/router.pt`, dev metrics |
| `phase5` | ≈10 h per config at 4 samples, resumable | phase 1–4 | `data/eval`, `report.html` |

**Between runs**: *Add Input → Notebook Output* → this notebook's latest version (only that one), then run.
Its output is copied into `/kaggle/working/data` first, so finished work is skipped and each version's output
holds everything so far. Check the `[resume]` line and the `generation: N samples to do` line in the log.

`LIMIT` is the total number of problems per split, not how many to add: going from `LIMIT = 2` to
`LIMIT = 30` adds 28 per split.

**Settings**: GPU T4 x2, Internet on. All jobs stay under 32 GB VRAM; see `docs/decisions.md`.
"""

CONFIG = r"""
import time; T0 = time.time()
PHASE = "phase1"                # phase1 | gates | phase2 | phase3 | phase4 | phase5
BUDGET_H = 11.0                 # stop launching work after this many hours; leaves time for the commit
LIMIT = 0                       # >0: only the first N problems of each split, for a quick test
ONLY = ""                       # phase1 only: 'eval,dev' or 'train' (one session is not enough for all splits)
REPORT = ""                     # phase1: path of the attached original lcb_results to reuse as eval sample 0, else ""
CONFIG_FILE = {"phase4": "configs/train_router.yaml", "phase5": "configs/eval_matrix.yaml"}.get(PHASE)
"""

INSTALL = r"""
import subprocess, sys
def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print((r.stdout + r.stderr)[-1500:], flush=True)
    return r.returncode
if sh(f"{sys.executable} -m pip install -q 'transformers==5.20.2'") != 0:
    sh(f"{sys.executable} -m pip install -q -U transformers")
sh(f"{sys.executable} -m pip install -q numba datasets pyyaml matplotlib")
if PHASE == "phase1":
    sh("apt-get -qq update && apt-get -qq install -y zstd pciutils > /dev/null")
    sh("curl -fsSL https://ollama.com/install.sh | sh")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /tmp /kaggle/working | tail -2; free -g | head -2")
"""

RUN = r"""
import os, subprocess, sys
env = dict(os.environ, MOECACHE_DATA="/kaggle/working/data", TOKENIZERS_PARALLELISM="false")
cmd = [sys.executable, "-m", "moecache.pipeline", PHASE, "--budget-h", str(BUDGET_H - (time.time() - T0) / 3600)]
if LIMIT: cmd += ["--limit", str(LIMIT)]
if ONLY: cmd += ["--only", ONLY]
if REPORT: cmd += ["--report", REPORT]
if CONFIG_FILE: cmd += ["--config", CONFIG_FILE]
print(" ".join(cmd), flush=True)
subprocess.check_call(cmd, cwd="/kaggle/working/code", env=env)
"""


def main():
    cells = [md(INTRO), code(CONFIG), code(INSTALL), md("## Code (written to `/kaggle/working/code`)")]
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
    cells += [md("## Run"), code(RUN)]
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
    os.makedirs(os.path.join(HERE, "kaggle"), exist_ok=True)
    dst = os.path.join(HERE, "kaggle", "moecache_kaggle.ipynb")
    json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1)
    print("wrote", dst, f"({os.path.getsize(dst) / 1024:.0f} KB, {len(cells)} cells, {len(FILES)} files)")
    if os.path.getsize(dst) >= 1_000_000:
        raise SystemExit("notebook is over Kaggle's 1 MB source limit")

if __name__ == "__main__":
    main()