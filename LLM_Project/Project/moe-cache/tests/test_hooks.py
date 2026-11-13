"""Gate 0 identity test on a tiny random Gemma 4: hooks and an identity override change nothing, bit for bit."""

import pytest
import torch
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

from moecache.model.gemma4_router import RouterState, install_router_hooks, mix_weights
from moecache.model.hooks import IdentitySelect, collect


def tiny():
    torch.manual_seed(0)
    cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=48,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=24,
        global_head_dim=24,
        num_global_key_value_heads=2,
        num_experts=8,
        top_k_experts=3,
        moe_intermediate_size=16,
        enable_moe_block=True,
        layer_types=["sliding_attention", "full_attention"] * 2,
        sliding_window=32,
        attention_k_eq_v=True,
        attn_implementation="sdpa",
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=1,
    )
    return Gemma4ForCausalLM(cfg).eval()


PROMPTS = [torch.tensor([[2, 5, 9, 11, 13]]), torch.tensor([[2] + list(range(3, 40))]), torch.tensor([[2, 60, 61, 62]])]


def outputs(m):
    with torch.no_grad():
        return [m(input_ids=p).logits.clone() for p in PROMPTS]


def test_hooks_without_override_are_exact():
    m = tiny()
    base = outputs(m)
    state = RouterState(4, 8, 3)
    install_router_hooks(m.model, state)
    hooked = outputs(m)
    for a, b in zip(base, hooked):
        assert torch.equal(a, b)


def test_identity_override_is_exact():
    m = tiny()
    base = outputs(m)
    state = RouterState(4, 8, 3)
    install_router_hooks(m.model, state)
    state.select, state.ctx = IdentitySelect(), dict(k=3)
    for a, b in zip(base, outputs(m)):
        assert torch.equal(a, b)


def test_capture_shapes_and_values():
    m = tiny()
    state = RouterState(4, 8, 3)
    install_router_hooks(m.model, state)
    state.capture_topk, state.capture_top_m = True, 5
    state.set_feat_proj(6, 48, "cpu")
    with torch.no_grad():
        m(input_ids=PROMPTS[1])
    out = collect(state)
    n = PROMPTS[1].shape[1]
    assert out["topk"].shape == (n, 4, 3)
    assert out["top_idx"].shape == (n, 4, 5)
    assert out["top_logit"].shape == (n, 4, 5)
    assert out["feat"].shape == (n, 4, 6)
    # the first top_m index is the same expert as the first topk index (largest logit == largest softmax)
    assert (out["topk"][:, :, 0] == out["top_idx"][:, :, 0]).all()


def test_override_changes_routing():
    m = tiny()
    state = RouterState(4, 8, 3)
    install_router_hooks(m.model, state)
    base = outputs(m)

    def worst(layer, scores, probs, pes, ctx):
        idx = torch.topk(-probs, k=3, dim=-1)[1]  # lowest-scoring experts
        return idx, mix_weights(probs, idx, pes)

    state.select = worst
    changed = outputs(m)
    assert not all(torch.equal(a, b) for a, b in zip(base, changed))


def test_mix_weights_matches_router_normalisation():
    probs = torch.tensor([[0.5, 0.2, 0.2, 0.1]])
    idx = torch.tensor([[0, 3]])
    w = mix_weights(probs, idx, torch.tensor([1.0, 1.0, 1.0, 2.0]))
    assert w.tolist()[0] == pytest.approx([0.5 / 0.6, 0.1 / 0.6 * 2.0], rel=1e-6)
