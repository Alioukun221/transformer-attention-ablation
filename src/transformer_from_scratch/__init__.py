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
from transformer_from_scratch.data import (
    GPT2Tokenizer,
    MemmapTokenDataset,
    create_dataloader,
)
from transformer_from_scratch.layers import (
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    apply_rotary_emb,
)
from transformer_from_scratch.model import (
    FlopsBreakdown,
    TransformerBlock,
    TransformerLM,
    count_parameters_breakdown,
    decode_attention_arithmetic_intensity,
    estimate_decode_step_flops,
    estimate_prefill_flops,
)

__version__ = "0.1.0"

__all__ = [
    "CausalSelfAttention",
    "DataConfig",
    "ExperimentConfig",
    "FlopsBreakdown",
    "GPT2Tokenizer",
    "KVCache",
    "LatentLayerCache",
    "LayerKVCache",
    "MemmapTokenDataset",
    "ModelConfig",
    "MultiHeadLatentAttention",
    "RMSNorm",
    "RotaryEmbedding",
    "StandardLayerCache",
    "SwiGLU",
    "TrainConfig",
    "TransformerBlock",
    "TransformerLM",
    "apply_rotary_emb",
    "build_attention",
    "build_layer_cache",
    "compute_swiglu_hidden_dim",
    "count_parameters_breakdown",
    "create_dataloader",
    "decode_attention_arithmetic_intensity",
    "estimate_decode_step_flops",
    "estimate_prefill_flops",
]
