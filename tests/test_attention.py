"""Unit and mathematical equivalence tests for MHA, MQA, GQA, and DeepSeek-V2 MLA."""

from __future__ import annotations

import pytest
import torch

from transformer_from_scratch.attention import (
    KVCache,
    MultiHeadLatentAttention,
    build_attention,
    build_layer_cache,
)
from transformer_from_scratch.config import AttentionType, ModelConfig


def _make_config(attention_type: AttentionType, d_q_comp: int | None = 128) -> ModelConfig:
    return ModelConfig(
        d_model=128,
        n_layers=4,
        n_heads=8,
        head_dim=16,
        attention_type=attention_type,
        n_kv_heads=2 if attention_type == "gqa" else None,
        d_kv_comp=32,
        d_q_comp=d_q_comp,
        d_rope=8,
        max_seq_len=128,
        dropout=0.0,
    )


@pytest.mark.parametrize("attention_type", ["mha", "mqa", "gqa", "mla"])
def test_strict_causal_masking_invariance(attention_type: AttentionType) -> None:
    """Perturbing future tokens t > k must leave outputs at positions <= k invariant."""
    torch.manual_seed(10)
    cfg = _make_config(attention_type)
    attn = build_attention(cfg).eval()

    x = torch.randn(2, 16, cfg.d_model)
    x_perturbed = x.clone()
    x_perturbed[:, 8:, :] = torch.randn_like(x_perturbed[:, 8:, :]) * 10.0

    with torch.no_grad():
        out_orig = attn(x)
        out_pert = attn(x_perturbed)

    assert out_orig.shape == (2, 16, cfg.d_model)
    assert torch.allclose(out_orig[:, :8, :], out_pert[:, :8, :], atol=1e-6)


@pytest.mark.parametrize("attention_type", ["mha", "mqa", "gqa", "mla"])
def test_prefill_and_decode_kv_cache_matches_full_forward(
    attention_type: AttentionType,
) -> None:
    """Prefill + autoregressive 1-token KV-cache decoding must match uncached full forward."""
    torch.manual_seed(20)
    cfg = _make_config(attention_type)
    attn = build_attention(cfg).eval()

    x = torch.randn(2, 20, cfg.d_model)
    cache = build_layer_cache(cfg)

    with torch.no_grad():
        full_out = attn(x, cache=None)

        # Prefill first 11 tokens, chunked prefill next 4 tokens, then 1-by-1 decode last 5 tokens
        pieces = [
            attn(x[:, :11, :], cache=cache),
            attn(x[:, 11:15, :], cache=cache),
        ]
        for step in range(15, 20):
            pieces.append(attn(x[:, step : step + 1, :], cache=cache))

        cached_out = torch.cat(pieces, dim=1)

    assert cache.seq_len == 20
    assert torch.allclose(full_out, cached_out, atol=1e-5)


@pytest.mark.parametrize("d_q_comp", [128, None])
def test_mla_matrix_absorption_theorem_equivalence(d_q_comp: int | None) -> None:
    """Prove numerical equivalence between materialized MLA and matrix-absorbed latent MLA."""
    torch.manual_seed(30)
    cfg = _make_config("mla", d_q_comp=d_q_comp)
    mla = MultiHeadLatentAttention(cfg).eval()

    x = torch.randn(3, 24, cfg.d_model)
    with torch.no_grad():
        out_materialized = mla(x, use_absorbed=False)
        out_absorbed = mla(x, use_absorbed=True)

    max_diff = (out_materialized - out_absorbed).abs().max().item()
    assert max_diff < 1e-5, f"Absorption mismatch: max_diff={max_diff}"

    # Verify gradient flow consistency
    x_grad = x.clone().requires_grad_(True)
    loss = mla(x_grad, use_absorbed=False).pow(2).mean()
    loss.backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()


@pytest.mark.parametrize("attention_type", ["mha", "mqa", "gqa", "mla"])
def test_exact_byte_level_kv_cache_memory_accounting(
    attention_type: AttentionType,
) -> None:
    """Empirical tensor cache footprint in bytes must equal analytical formula exactly."""
    torch.manual_seed(40)
    cfg = _make_config(attention_type)
    layers = [build_attention(cfg).to(dtype=torch.float16).eval() for _ in range(cfg.n_layers)]
    kv_cache = KVCache.from_config(cfg)

    bsz, seq_len = 2, 32
    x = torch.randn(bsz, seq_len, cfg.d_model, dtype=torch.float16)

    with torch.no_grad():
        h = x
        for idx, layer in enumerate(layers):
            h = layer(h, cache=kv_cache[idx])

    empirical_bytes = kv_cache.total_memory_bytes()
    theoretical_bytes = cfg.kv_cache_bytes(
        batch_size=bsz, seq_len=seq_len, bytes_per_elem=2
    )
    assert empirical_bytes == theoretical_bytes
