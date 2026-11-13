# Gemma 4 26B-A4B router

Sources: `transformers` 5.20.2 `models/gemma4/modeling_gemma4.py` (`Gemma4TextRouter`, `Gemma4TextDecoderLayer`, `Gemma4TextExperts`), the model's `config.json`, and the QAT Q4_0 GGUF tensor table.

## Model facts

| Item | Value | Source |
|---|---|---|
| MoE layers | 30 (`num_hidden_layers`); all are MoE (`enable_moe_block: true`) | config, GGUF |
| Routed experts per layer | 128 (`num_experts`) | config, GGUF |
| Experts selected per token | 8 (`top_k_experts`) | config |
| Shared expert | a dense MLP per layer (`layer.mlp`, 2112 wide) that always runs; not in the routed pool | code |
| Hidden size / expert width | 2816 / 704 | config |
| Attention | 25 sliding layers (window 1024, 8 heads × 256), 5 full layers (indices 5, 11, 17, 23, 29; 2 KV heads × 512, `attention_k_eq_v`) | config, code |

The 34-layer figure from secondary sources is wrong for this checkpoint: `config.json` and the GGUF tensor names agree on 30, as do the 150 report traces.

## What the router computes

Layer forward, for residual `r` before the MLP block (`hidden_states_flat = residual`):

```
n     = RMSNorm(r)                 # no learned scale in this norm
s     = proj( n * scale * H^-0.5 ) # proj: 128 x 2816 no-bias matrix; scale: 2816 per-dim params; H = 2816
p     = softmax(s, dtype=float32)  # over all 128 experts
w, ix = topk(p, k=8)
w     = w / w.sum()                # renormalised over the selected 8
w     = w * per_expert_scale[ix]   # per-expert scale AFTER normalisation: final weights do not sum to 1
```

Experts receive `pre_feedforward_layernorm_2(r)`. Their output, weighted by `w`, is normalised and added to the shared MLP output:

```
out = post_ffw_norm( post_ffw_norm_1(mlp(pre_ffw_norm(r))) + post_ffw_norm_2(Σ_k w_k Expert_{ix_k}(n2)) )
```

Router parameters (`proj.weight`, `scale`, `per_expert_scale`) map to the GGUF tensors `blk.N.ffn_gate_inp.weight`, `blk.N.ffn_gate_inp.scale` and `blk.N.ffn_down_exps.scale`. All three are trainable in Phase 4 (90 tensors total).

## Consequences for this project

- A routing override changes `ix`, and then the weights must be `mix_weights` (`softmax` restricted to the new index set, renormalised, then `per_expert_scale`). That is `moecache/model/gemma4_router.py::mix_weights`, the same arithmetic as the module above.
- Router logits are `s` above, not `log p`. `top_logit` in traces stores `s` (fp16); `softmax(top-M of s)` is the sparse probability input of the predictor.
- With the override disabled, `HookedRouter` matches the original module bit for bit (`tests/test_hooks.py`, tiny random Gemma 4). On the real Q4_0 model, `tools/dryrun_engine.py` re-traces a report problem: 94.6% of events had the identical top-8 set and 99.2% expert overlap, consistent with the README's 96% (the differences are numerical near-ties at rank 8 between fp16 runs on different GPUs).