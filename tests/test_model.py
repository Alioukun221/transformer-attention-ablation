"""End-to-end unit tests for TransformerLM, generation equivalence, and FLOPs accounting."""

from __future__ import annotations

import pytest
import torch

from transformer_from_scratch.config import AttentionType, ModelConfig
from transformer_from_scratch.model import (
    TransformerLM,
    decode_attention_arithmetic_intensity,
    estimate_decode_step_flops,
    estimate_prefill_flops,
)


def _tiny_lm_config(
    attention_type: AttentionType,
    tie_embeddings: bool = True,
) -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        head_dim=16,
        attention_type=attention_type,
        n_kv_heads=2 if attention_type == "gqa" else None,
        d_kv_comp=16,
        d_q_comp=32,
        d_rope=8,
        max_seq_len=64,
        dropout=0.0,
        tie_embeddings=tie_embeddings,
    )


def test_weight_tying_parameter_accounting() -> None:
    tied_cfg = _tiny_lm_config("mha", tie_embeddings=True)
    untied_cfg = _tiny_lm_config("mha", tie_embeddings=False)

    tied_model = TransformerLM(tied_cfg)
    untied_model = TransformerLM(untied_cfg)

    tied_breakdown = tied_model.parameter_breakdown()
    untied_breakdown = untied_model.parameter_breakdown()

    assert tied_breakdown["lm_head"] == 0
    assert untied_breakdown["lm_head"] == untied_cfg.vocab_size * untied_cfg.d_model
    assert (
        untied_model.num_parameters() - tied_model.num_parameters()
        == untied_cfg.vocab_size * untied_cfg.d_model
    )


@pytest.mark.parametrize("attention_type", ["mha", "mqa", "gqa", "mla"])
def test_greedy_generation_kv_cache_matches_uncached(
    attention_type: AttentionType,
) -> None:
    """Greedy generation with KVCache (including MLA absorbed cache) must match full recompute."""
    torch.manual_seed(100)
    cfg = _tiny_lm_config(attention_type)
    model = TransformerLM(cfg).eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 9))
    out_cached = model.generate(
        prompt, max_new_tokens=10, temperature=0.0, use_kv_cache=True
    )
    out_uncached = model.generate(
        prompt, max_new_tokens=10, temperature=0.0, use_kv_cache=False
    )

    assert out_cached.shape == (2, 19)
    assert torch.equal(out_cached, out_uncached)


@pytest.mark.parametrize("attention_type", ["mha", "mqa", "gqa", "mla"])
def test_single_batch_memorization_loss_decreases(
    attention_type: AttentionType,
) -> None:
    """Verify end-to-end gradient flow by overfitting a single synthetic sequence."""
    torch.manual_seed(200)
    cfg = _tiny_lm_config(attention_type)
    model = TransformerLM(cfg).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    seq = torch.randint(0, cfg.vocab_size, (4, 17))
    x, y = seq[:, :-1], seq[:, 1:]

    _, initial_loss = model(x, targets=y)
    assert initial_loss is not None

    final_loss_val = float(initial_loss.item())
    for _ in range(15):
        optimizer.zero_grad()
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()
        optimizer.step()
        final_loss_val = float(loss.item())

    assert final_loss_val < float(initial_loss.item()) * 0.5


def test_flops_and_roofline_arithmetic_intensity_ordering() -> None:
    mha = ModelConfig(d_model=512, n_layers=8, n_heads=8, attention_type="mha")
    gqa = ModelConfig(
        d_model=512, n_layers=8, n_heads=8, attention_type="gqa", n_kv_heads=2
    )
    mqa = ModelConfig(d_model=512, n_layers=8, n_heads=8, attention_type="mqa")
    mla = ModelConfig(
        d_model=512,
        n_layers=8,
        n_heads=8,
        attention_type="mla",
        d_kv_comp=128,
        d_q_comp=256,
        d_rope=32,
    )

    f_mha = estimate_prefill_flops(mha, seq_len=1024, batch_size=2)
    f_gqa = estimate_prefill_flops(gqa, seq_len=1024, batch_size=2)
    f_mqa = estimate_prefill_flops(mqa, seq_len=1024, batch_size=2)

    assert f_mha.attention_proj_flops > f_gqa.attention_proj_flops > f_mqa.attention_proj_flops
    assert f_mha.total_train_step_flops == 3 * f_mha.total_forward_flops

    d_mla = estimate_decode_step_flops(mla, cache_len=2048, batch_size=1)
    assert d_mla.total_forward_flops > 0

    # Under Roofline model, MLA achieves significantly higher FLOPs/Byte intensity than MHA
    ai_mha = decode_attention_arithmetic_intensity(mha, cache_len=2048)
    ai_mla = decode_attention_arithmetic_intensity(mla, cache_len=2048)
    assert ai_mla > ai_mha
