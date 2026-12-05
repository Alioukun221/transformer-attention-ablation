"""Attention mechanisms (MHA, MQA, GQA, DeepSeek-V2 MLA) and KV-Cache abstractions."""

from __future__ import annotations

from torch import nn

from transformer_from_scratch.attention.gqa import (
    CausalSelfAttention,
    causal_attention_scores_to_probs,
    repeat_kv,
)
from transformer_from_scratch.attention.kv_cache import (
    KVCache,
    LatentLayerCache,
    LayerKVCache,
    StandardLayerCache,
    build_layer_cache,
)
from transformer_from_scratch.attention.mla import MultiHeadLatentAttention
from transformer_from_scratch.config import ModelConfig


def build_attention(config: ModelConfig) -> nn.Module:
    """Instantiate the configured causal attention module (`mha`, `mqa`, `gqa`, or `mla`)."""
    if config.attention_type == "mla":
        return MultiHeadLatentAttention(config)
    return CausalSelfAttention(config)


__all__ = [
    "CausalSelfAttention",
    "KVCache",
    "LatentLayerCache",
    "LayerKVCache",
    "MultiHeadLatentAttention",
    "StandardLayerCache",
    "build_attention",
    "build_layer_cache",
    "causal_attention_scores_to_probs",
    "repeat_kv",
]
