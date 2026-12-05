"""Unified from-scratch Causal Self-Attention supporting MHA, MQA, and GQA.

References:
    - Vaswani et al. (2017), "Attention Is All You Need" (MHA: n_kv_heads = n_heads)
    - Shazeer (2019), "Fast Transformer Decoding: One Write-Head is All You Need" (MQA: n_kv_heads = 1)
    - Ainslie et al. (2023), "GQA: Training Generalized Multi-Query Transformer Models" (1 < n_kv_heads < n_heads)
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from transformer_from_scratch.attention.kv_cache import LayerKVCache, StandardLayerCache
from transformer_from_scratch.config import ModelConfig
from transformer_from_scratch.layers.rope import RotaryEmbedding


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Broadcast `n_kv_heads` key/value heads across `n_heads = n_kv_heads * n_rep` query groups.

    Args:
        x: Key or value tensor of shape `(B, n_kv_heads, S, head_dim)`.
        n_rep: Group replication factor `n_heads // n_kv_heads`.

    Returns:
        Broadcast view reshaped to `(B, n_heads, S, head_dim)`.
    """
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x.unsqueeze(2)
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


def causal_attention_scores_to_probs(
    scores: Tensor,
    q_len: int,
    k_len: int,
    start_pos: int = 0,
) -> Tensor:
    r"""Apply exact autoregressive causal mask $j \le \text{start\_pos} + i$ and FP32 softmax.

    Args:
        scores: Scaled pre-softmax logits of shape `(B, H, L_q, L_k)`.
        q_len: Query sequence length `L_q`.
        k_len: Total key sequence length `L_k = start_pos + L_q`.
        start_pos: Absolute index of the first query token.

    Returns:
        Attention probability matrix of shape `(B, H, L_q, L_k)` in `scores.dtype`.
    """
    scores_fp32 = scores.float()
    if q_len > 1 or k_len > start_pos + 1:
        q_positions = torch.arange(
            start_pos, start_pos + q_len, device=scores.device
        ).unsqueeze(1)
        k_positions = torch.arange(0, k_len, device=scores.device).unsqueeze(0)
        future_mask = k_positions > q_positions  # (L_q, L_k)
        scores_fp32 = scores_fp32.masked_fill(future_mask, float("-inf"))
    return torch.softmax(scores_fp32, dim=-1).to(dtype=scores.dtype)


class CausalSelfAttention(nn.Module):
    r"""From-scratch Causal Self-Attention covering MHA, MQA, and GQA.

    Given $X \in \mathbb{R}^{B \times L \times d_{\text{model}}}$, projects:
    $$Q = X W_Q \in \mathbb{R}^{B \times L \times n_h d_h}, \quad
      K = X W_K \in \mathbb{R}^{B \times L \times n_{kv} d_h}, \quad
      V = X W_V \in \mathbb{R}^{B \times L \times n_{kv} d_h}$$
    Applies RoPE to $Q$ and $K$, shares each KV head across $g = n_h / n_{kv}$ query heads,
    and computes:
    $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + M_{\text{causal}}\right) V$$
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.attention_type not in ("mha", "mqa", "gqa"):
            raise ValueError(
                f"CausalSelfAttention supports mha/mqa/gqa, got {config.attention_type!r}."
            )
        assert config.head_dim is not None
        assert config.n_kv_heads is not None

        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.w_q = nn.Linear(
            self.d_model, self.n_heads * self.head_dim, bias=config.bias
        )
        self.w_k = nn.Linear(
            self.d_model, self.n_kv_heads * self.head_dim, bias=config.bias
        )
        self.w_v = nn.Linear(
            self.d_model, self.n_kv_heads * self.head_dim, bias=config.bias
        )
        self.w_o = nn.Linear(
            self.n_heads * self.head_dim, self.d_model, bias=config.bias
        )

        self.rope = RotaryEmbedding(
            dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.attn_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )
        self.resid_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )

    def forward(
        self,
        x: Tensor,
        cache: LayerKVCache | None = None,
    ) -> Tensor:
        """Compute causal MHA / MQA / GQA output.

        Args:
            x: Input hidden states of shape `(B, L, d_model)`.
            cache: Optional `StandardLayerCache` for incremental prefill/decoding.

        Returns:
            Contextualized representations of shape `(B, L, d_model)`.
        """
        bsz, q_len, _ = x.shape
        start_pos = cache.seq_len if cache is not None else 0

        q = (
            self.w_q(x)
            .view(bsz, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.w_k(x)
            .view(bsz, q_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.w_v(x)
            .view(bsz, q_len, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        q = self.rope(q, start_pos=start_pos)
        k = self.rope(k, start_pos=start_pos)

        if cache is not None:
            if not isinstance(cache, StandardLayerCache):
                raise TypeError(
                    f"Expected StandardLayerCache, got {type(cache).__name__}."
                )
            k, v = cache.update(k, v)

        k_len = k.shape[2]
        k_exp = repeat_kv(k, self.n_rep)  # (B, n_heads, k_len, head_dim)
        v_exp = repeat_kv(v, self.n_rep)  # (B, n_heads, k_len, head_dim)

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale
        probs = causal_attention_scores_to_probs(
            scores, q_len=q_len, k_len=k_len, start_pos=start_pos
        )
        probs = self.attn_dropout(probs)

        attn_out = torch.matmul(probs, v_exp)  # (B, n_heads, q_len, head_dim)
        merged = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(bsz, q_len, self.n_heads * self.head_dim)
        )
        return self.resid_dropout(self.w_o(merged))
