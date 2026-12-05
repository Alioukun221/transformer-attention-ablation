r"""Analytical Parameter, FLOPs, and Roofline Arithmetic Intensity accounting.

Follows standard matrix-multiplication FLOP conventions ($2mnk$ FLOPs for an
$(m \times k) \times (k \times n)$ GEMM) from Kaplan et al. (2020), Hoffmann et al. (2022,
Chinchilla), and DeepSeek-AI (2024, DeepSeek-V2).
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from transformer_from_scratch.config import ModelConfig


@dataclass(frozen=True)
class FlopsBreakdown:
    """Detailed FLOPs breakdown for a forward pass (prefill or single decode step)."""

    attention_proj_flops: int
    attention_context_flops: int
    ffn_flops: int
    lm_head_flops: int

    @property
    def total_forward_flops(self) -> int:
        """Total forward-pass FLOPs across all layers and LM head."""
        return (
            self.attention_proj_flops
            + self.attention_context_flops
            + self.ffn_flops
            + self.lm_head_flops
        )

    @property
    def total_train_step_flops(self) -> int:
        """Standard 3x forward approximation (1x forward + 2x backward) for training FLOPs."""
        return 3 * self.total_forward_flops


def count_parameters_breakdown(model: nn.Module) -> dict[str, int]:
    """Count unique trainable parameters grouped by functional submodule."""
    seen: set[int] = set()
    counts = {
        "embeddings": 0,
        "attention": 0,
        "ffn": 0,
        "norms": 0,
        "lm_head": 0,
        "total": 0,
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        n = param.numel()
        counts["total"] += n
        if "tok_emb" in name:
            counts["embeddings"] += n
        elif "lm_head" in name:
            counts["lm_head"] += n
        elif "norm" in name:
            counts["norms"] += n
        elif "attn" in name:
            counts["attention"] += n
        elif "ffn" in name:
            counts["ffn"] += n
    return counts


def estimate_prefill_flops(
    config: ModelConfig,
    seq_len: int,
    batch_size: int = 1,
) -> FlopsBreakdown:
    """Analytical forward FLOPs for a full-sequence prefill/training pass of length `seq_len`."""
    if seq_len <= 0 or batch_size <= 0:
        raise ValueError("seq_len and batch_size must be > 0.")
    assert config.head_dim is not None
    assert config.d_ff is not None

    d = config.d_model
    nh = config.n_heads
    dh = config.head_dim
    dff = config.d_ff
    n_layers = config.n_layers
    tokens = batch_size * seq_len

    if config.attention_type == "mla":
        dc = config.d_kv_comp
        dr = config.d_rope
        if config.d_q_comp is not None:
            dq = config.d_q_comp
            q_proj = 2 * tokens * (d * dq + dq * nh * dh + dq * nh * dr)
        else:
            q_proj = 2 * tokens * (d * nh * dh + d * nh * dr)
        # Materialized prefill: W_dkv, W_kr, W_uk, W_uv, W_o
        kv_proj = 2 * tokens * (d * dc + d * dr + 2 * dc * nh * dh)
        o_proj = 2 * tokens * (nh * dh * d)
        attn_proj_layer = q_proj + kv_proj + o_proj
        # Q_full K_full^T (dim dh + dr) + P V^C (dim dh)
        attn_ctx_layer = 2 * batch_size * nh * (seq_len**2) * ((dh + dr) + dh)
    else:
        assert config.n_kv_heads is not None
        nkv = config.n_kv_heads
        # W_q, W_k, W_v, W_o
        attn_proj_layer = 2 * tokens * (
            d * nh * dh + 2 * d * nkv * dh + nh * dh * d
        )
        # Q K^T + P V
        attn_ctx_layer = 4 * batch_size * nh * (seq_len**2) * dh

    # SwiGLU has 3 matrices: W_gate (d -> dff), W_up (d -> dff), W_down (dff -> d)
    ffn_layer = 6 * tokens * d * dff
    lm_head = 2 * tokens * d * config.vocab_size

    return FlopsBreakdown(
        attention_proj_flops=n_layers * attn_proj_layer,
        attention_context_flops=n_layers * attn_ctx_layer,
        ffn_flops=n_layers * ffn_layer,
        lm_head_flops=lm_head,
    )


def estimate_decode_step_flops(
    config: ModelConfig,
    cache_len: int,
    batch_size: int = 1,
) -> FlopsBreakdown:
    """Analytical forward FLOPs to decode 1 new token attending to `cache_len` total tokens.

    For MLA, accounts for **Matrix-Absorbed Latent Decoding**, where $W^{UK}$ is absorbed
    into the single-token query and $W^{UV}$ is applied after latent value aggregation.
    """
    if cache_len <= 0 or batch_size <= 0:
        raise ValueError("cache_len and batch_size must be > 0.")
    assert config.head_dim is not None
    assert config.d_ff is not None

    d = config.d_model
    nh = config.n_heads
    dh = config.head_dim
    dff = config.d_ff
    n_layers = config.n_layers
    tokens = batch_size  # L_q = 1 token per sequence

    if config.attention_type == "mla":
        dc = config.d_kv_comp
        dr = config.d_rope
        if config.d_q_comp is not None:
            dq = config.d_q_comp
            q_proj = 2 * tokens * (d * dq + dq * nh * dh + dq * nh * dr)
        else:
            q_proj = 2 * tokens * (d * nh * dh + d * nh * dr)
        # New token compression (W_dkv, W_kr) + 1-token matrix absorptions (W_uk, W_uv) + W_o
        kv_and_absorb = 2 * tokens * (d * dc + d * dr + 2 * nh * dh * dc)
        o_proj = 2 * tokens * (nh * dh * d)
        attn_proj_layer = q_proj + kv_and_absorb + o_proj
        # Latent dot products over cache_len: q_absorbed @ c_kv^T (dc) + q_r @ k_r^T (dr) + probs @ c_kv (dc)
        attn_ctx_layer = 2 * batch_size * nh * cache_len * (2 * dc + dr)
    else:
        assert config.n_kv_heads is not None
        nkv = config.n_kv_heads
        attn_proj_layer = 2 * tokens * (
            d * nh * dh + 2 * d * nkv * dh + nh * dh * d
        )
        attn_ctx_layer = 4 * batch_size * nh * cache_len * dh

    ffn_layer = 6 * tokens * d * dff
    lm_head = 2 * tokens * d * config.vocab_size

    return FlopsBreakdown(
        attention_proj_flops=n_layers * attn_proj_layer,
        attention_context_flops=n_layers * attn_ctx_layer,
        ffn_flops=n_layers * ffn_layer,
        lm_head_flops=lm_head,
    )


def decode_attention_arithmetic_intensity(
    config: ModelConfig,
    cache_len: int,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> float:
    """Compute attention context Arithmetic Intensity (FLOPs / KV-Cache Byte read) at decode.

    Higher arithmetic intensity indicates reduced memory-bandwidth bottleneck on modern GPUs
    under the Roofline performance model.
    """
    decode_flops = estimate_decode_step_flops(
        config, cache_len=cache_len, batch_size=batch_size
    )
    kv_bytes = config.kv_cache_bytes(
        batch_size=batch_size, seq_len=cache_len, bytes_per_elem=bytes_per_elem
    )
    return decode_flops.attention_context_flops / max(kv_bytes, 1)
