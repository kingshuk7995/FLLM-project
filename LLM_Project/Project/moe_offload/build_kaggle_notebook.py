"""Bundle the experiment into one self-contained Kaggle notebook (code cells are written with %%writefile).

python build_kaggle_notebook.py      -> kaggle/lcb_gemma4_fifo_kaggle.ipynb
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MODULES = [
    "gguf_reader.py",
    "quant.py",
    "expert_cache.py",
    "simulate.py",
    "grade.py",
    "t4_trace.py",
    "kg_trace_worker.py",
    "suite_report.py",
    "suite_template.html",
    "kaggle_lcb.py",
]

def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(keepends=True))

def code(s):
    return dict(
        cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(keepends=True)
    )


INTRO = r"""
# Gemma 4 26B-A4B (QAT Q4_0) on LiveCodeBench: pass@1 + FIFO expert-slot misses

For every LiveCodeBench v6 question (1055) this notebook:

1. **generates** an answer with thinking on (Ollama / llama.cpp, the official `gemma-4-26B-A4B-it-qat-q4_0` GGUF,
   both T4s). Thinking is capped at `THINKING_BUDGET` tokens: when the cap is hit, a wrap-up line and the
   end-of-thought token are inserted so the model always writes its final answer (≤ `ANSWER_TOKENS`).
2. **grades** the last ```` ```python ```` block of the answer on the question's **private** test cases
   (base64 → zlib → JSON, decoded without unpickling; every test runs in its own Python process, 6 s limit).
3. **traces** the routing: one teacher-forced pass over prompt + answer records every token's top-8 experts in
   all 30 MoE layers, and a **FIFO** cache with `K_SLOTS` = 29 GPU slots per layer (what fits in an 8 GB card next
   to the rest of the model) counts the misses per token and layer.
4. **reports**: `lcb_results/report.html` (scoreboard, aggregate layer × position heatmap, per-layer miss rates,
   every question with its own layer × token heatmap), `results.csv`, `summary.json`, and a full-resolution
   `heatmaps/<question_id>.png` per question.

### Before you press *Save Version*
* **Settings → Accelerator: GPU T4 x2**, **Settings → Internet: On** (needs a phone-verified account).
* *Save Version* → **Save & Run All (Commit)**. It keeps running in the background with the browser closed.
* A commit can run at most 12 h. The budgets below stop generation at `GEN_UNTIL_H`, trace until
  `TRACE_UNTIL_H` and always write the report before the limit.
* **If it does not finish all questions in one run** (the last log line says so): open the notebook,
  *Add Input → Notebook Output →* this notebook's last version, and *Save Version* again. Results from
  the attached output are copied in and the run continues where it stopped.
* For a quick test first, set `LIMIT = 12` (12 questions, ~30 min).
"""

CONFIG = r"""
import time
T0 = time.time()          # the run's clock starts here; all deadlines below are hours from this moment

CONFIG = dict(
    LIMIT=0,               # 0 = all 1055 questions; e.g. 12 for a quick test
    K_SLOTS=29,            # FIFO slots per layer (8 GB card: 29 of 128 experts per layer)
    THINKING_BUDGET=3072,  # max thinking tokens before the wrap-up line + end-of-thought are inserted
    ANSWER_TOKENS=1536,    # max tokens for the final answer
    PARALLEL=8,            # questions generated at the same time
    TEMPERATURE=1.0, TOP_K=64, TOP_P=0.95, SEED=0,   # Gemma's recommended sampling; SEED fixes question order
    GEN_UNTIL_H=8.5,       # stop starting new questions after this many hours
    TRACE_UNTIL_H=11.2,    # stop tracing after this many hours
    FINISH_BY_H=11.6,      # stop waiting for grading; write the report
    GRADE_WORKERS=2,
    TRACE_MM="fp16",       # tracer matmuls on T4 tensor cores (fp32 residual; falls back to fp32 on overflow)
    RUN_DIR="/kaggle/working/lcb_results",
)
"""

INSTALL = r"""
import subprocess, sys
def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print((r.stdout + r.stderr)[-1500:], flush=True)
    return r.returncode

if sh(f"{sys.executable} -m pip install -q 'transformers==5.20.2'") != 0:     # version the code was tested with
    sh(f"{sys.executable} -m pip install -q -U transformers")
sh(f"{sys.executable} -m pip install -q datasets matplotlib")             # no-op when already installed
sh("apt-get -qq update && apt-get -qq install -y zstd pciutils > /dev/null")
sh("curl -fsSL https://ollama.com/install.sh | sh")
sh("ollama --version; nvidia-smi --query-gpu=name,memory.total --format=csv; df -h /tmp /kaggle/working | tail -2; free -g | head -2")
"""

RUN = r"""
import sys, os
sys.path.insert(0, "/kaggle/working/code")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import kaggle_lcb
kaggle_lcb.main(CONFIG, T0)
"""

SHOW = r"""
import json, os, glob
from IPython.display import display, Image, Markdown
out = CONFIG["RUN_DIR"]
s = json.load(open(os.path.join(out, "summary.json")))
display(Markdown(f"**{s['graded']} graded / {s['traced']} traced of {s['questions']} questions** · "
                 f"pass@1 (private) **{100*s['pass_at_1']:.1f}%** · FIFO miss rate **{100*s['fifo_miss_rate']:.1f}%** "
                 f"(k = {CONFIG['K_SLOTS']}) · {s['hours']} h"))
print(json.dumps(s["by_difficulty"], indent=1))
import pandas as pd
df = pd.read_csv(os.path.join(out, "results.csv"))
display(df.head(20))
for p in sorted(glob.glob(os.path.join(out, "heatmaps", "*.png")))[:3]:
    display(Image(p))
print("Open lcb_results/report.html from the Output tab for the interactive report.")
"""

def main():
    cells = [md(INTRO), code(CONFIG), code(INSTALL), md("## Code (written to `/kaggle/working/code`)")]
    first = True
    for m in MODULES:
        src = open(os.path.join(HERE, m), encoding="utf-8").read()
        mk = "import os; os.makedirs('/kaggle/working/code', exist_ok=True)\n" if first else ""
        first = False
        if mk:
            cells.append(code(mk))
        cells.append(code(f"%%writefile /kaggle/working/code/{m}\n" + src))
    cells += [md("## Run (generate → grade → trace → report)"), code(RUN), md("## Results"), code(SHOW)]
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
    dst = os.path.join(HERE, "kaggle", "lcb_gemma4_fifo_kaggle.ipynb")
    json.dump(nb, open(dst, "w", encoding="utf-8"), indent=1)
    print("wrote", dst, f"({os.path.getsize(dst) / 1024:.0f} KB, {len(cells)} cells)")

if __name__ == "__main__":
    main()