"""Pre-Norm Causal Transformer Decoder Block."""

from __future__ import annotations

from torch import Tensor, nn

from transformer_from_scratch.attention import LayerKVCache, build_attention
from transformer_from_scratch.config import ModelConfig
from transformer_from_scratch.layers import RMSNorm, SwiGLU


class TransformerBlock(nn.Module):
    r"""Pre-Norm Transformer Decoder Block.

    Applies pre-normalization with residual connections:
    $$h = x + \text{Attention}(\text{RMSNorm}_1(x), \text{cache})$$
    $$y = h + \text{SwiGLU}(\text{RMSNorm}_2(h))$$
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.d_ff is not None
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = build_attention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(
            d_model=config.d_model,
            d_ff=config.d_ff,
            dropout=config.dropout,
            bias=config.bias,
        )

    def forward(
        self,
        x: Tensor,
        cache: LayerKVCache | None = None,
    ) -> Tensor:
        """Run one decoder block with optional layer KV-cache."""
        h = x + self.attn(self.attn_norm(x), cache=cache)
        return h + self.ffn(self.ffn_norm(h))
