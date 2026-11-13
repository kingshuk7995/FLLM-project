"""Add `prefill_experts` ([layers, experts] bool) to result files written before it was recorded.
Runs only the prefill of each item's stored prompt (routing is deterministic), then rewrites the npz.

  python backfill_prefill.py results/<run>
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import DynamicCache

from loader import OffloadedGemma4

d = sys.argv[1]
todo = [
    f
    for f in sorted(os.listdir(d))
    if f.startswith("item_") and f.endswith(".npz") and "prefill_experts" not in np.load(os.path.join(d, f)).files
]
if not todo:
    print("nothing to do")
    sys.exit()
om = OffloadedGemma4(k="auto")
for f in todo:
    z = dict(np.load(os.path.join(d, f)))
    om.reset_caches()
    with torch.inference_mode():
        om.model(
            input_ids=torch.tensor([z["prompt"].tolist()], device=om.device),
            past_key_values=DynamicCache(config=om.cfg),
            use_cache=True,
            logits_to_keep=1,
        )
    mask = np.zeros((om.n_layers, om.n_experts), dtype=bool)
    for l in range(om.n_layers):
        for s in om.recorder.steps[l]:
            mask[l, s[0]] = True
    assert list(mask.sum(1)) == list(z["prefill_steps"]), "prefill routing differs from the recorded run"
    z["prefill_experts"] = mask
    np.savez_compressed(os.path.join(d, f), **z)
    print("backfilled", f)