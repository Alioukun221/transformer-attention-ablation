"""From-scratch Causal Transformer LM & Attention Ablation (MHA, MQA, GQA, MLA)."""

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
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLU",
    "TrainConfig",
    "apply_rotary_emb",
    "compute_swiglu_hidden_dim",
]
