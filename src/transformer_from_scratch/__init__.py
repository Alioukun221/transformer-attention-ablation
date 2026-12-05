"""From-scratch Causal Transformer LM & Attention Ablation (MHA, MQA, GQA, MLA)."""

from transformer_from_scratch.attention import (
    CausalSelfAttention,
    KVCache,
    LatentLayerCache,
    LayerKVCache,
    MultiHeadLatentAttention,
    StandardLayerCache,
    build_attention,
    build_layer_cache,
)
from transformer_from_scratch.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    compute_swiglu_hidden_dim,
)
from transformer_from_scratch.layers import (
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    apply_rotary_emb,
)

__version__ = "0.1.0"

__all__ = [
    "CausalSelfAttention",
    "DataConfig",
    "ExperimentConfig",
    "KVCache",
    "LatentLayerCache",
    "LayerKVCache",
    "ModelConfig",
    "MultiHeadLatentAttention",
    "RMSNorm",
    "RotaryEmbedding",
    "StandardLayerCache",
    "SwiGLU",
    "TrainConfig",
    "apply_rotary_emb",
    "build_attention",
    "build_layer_cache",
    "compute_swiglu_hidden_dim",
]
