"""DeepSeek-V2 Multi-Head Latent Attention (MLA) with Decoupled RoPE & Matrix Absorption.

Reference:
    DeepSeek-AI (2024), "DeepSeek-V2: A Strong, Economical, and Efficient
    Mixture-of-Experts Language Model", Section 2.1.2 (arXiv:2405.04434).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from transformer_from_scratch.attention.gqa import causal_attention_scores_to_probs
from transformer_from_scratch.attention.kv_cache import LatentLayerCache, LayerKVCache
from transformer_from_scratch.config import ModelConfig
from transformer_from_scratch.layers.norm import RMSNorm
from transformer_from_scratch.layers.rope import RotaryEmbedding


class MultiHeadLatentAttention(nn.Module):
    r"""Multi-Head Latent Attention (MLA) from scratch.

    Compresses joint Key-Value states into a low-rank latent bottleneck $c_t^{KV} \in \mathbb{R}^{d_c}$
    ($d_c \ll 2 n_h d_h$) while decoupling Rotary Positional Embeddings into a single shared
    positional key $k_t^R \in \mathbb{R}^{d_h^R}$ and per-head positional queries $q_{t,i}^R \in \mathbb{R}^{d_h^R}$.

    Supports two algebraically identical execution paths sharing the exact same parameters:
    1. **Materialized Mode** (Training / Standard Forward):
       Explicitly up-projects $k_{s,i}^C = c_s^{KV} W_i^{UK} \in \mathbb{R}^{d_h}$ and
       $v_{s,i}^C = c_s^{KV} W_i^{UV} \in \mathbb{R}^{d_h}$.
    2. **Matrix-Absorbed Latent Mode** (Autoregressive Decoding with `LatentLayerCache`):
       Exploits bilinear associativity to absorb $W_i^{UK}$ into the query and $W_i^{UV}$ into
       the output aggregation, never materializing full $(K, V)$ across cached history:
       $$\langle q_{t,i}^C, c_s^{KV} W_i^{UK} \rangle = \langle q_{t,i}^C (W_i^{UK})^\top, c_s^{KV} \rangle,
         \qquad \sum_{s \le t} \alpha_{t,s}^{(i)} (c_s^{KV} W_i^{UV})
         = \left(\sum_{s \le t} \alpha_{t,s}^{(i)} c_s^{KV}\right) W_i^{UV}$$
       Consequently, the KV-cache stores only $(c_s^{KV}, k_s^R) \in \mathbb{R}^{d_c + d_h^R}$ per token.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.attention_type != "mla":
            raise ValueError(
                f"MultiHeadLatentAttention requires attention_type='mla', got {config.attention_type!r}."
            )
        assert config.head_dim is not None

        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim  # Content head dimension d_h
        self.d_kv_comp = config.d_kv_comp  # Latent KV bottleneck d_c
        self.d_q_comp = config.d_q_comp  # Optional query bottleneck d_c^Q
        self.d_rope = config.d_rope  # Decoupled RoPE dimension d_h^R
        self.scale = 1.0 / math.sqrt(self.head_dim + self.d_rope)

        # 1. Query pathway (low-rank compressed if d_q_comp is specified, else direct)
        if self.d_q_comp is not None:
            self.w_dq = nn.Linear(self.d_model, self.d_q_comp, bias=False)
            self.q_norm = RMSNorm(self.d_q_comp, eps=config.norm_eps)
            self.w_uq = nn.Linear(
                self.d_q_comp, self.n_heads * self.head_dim, bias=False
            )
            self.w_qr = nn.Linear(
                self.d_q_comp, self.n_heads * self.d_rope, bias=False
            )
        else:
            self.w_dq = None
            self.q_norm = None
            self.w_uq = nn.Linear(
                self.d_model, self.n_heads * self.head_dim, bias=False
            )
            self.w_qr = nn.Linear(
                self.d_model, self.n_heads * self.d_rope, bias=False
            )

        # 2. Joint KV latent compression & up-projections (bias=False required for matrix absorption)
        self.w_dkv = nn.Linear(self.d_model, self.d_kv_comp, bias=False)
        self.kv_norm = RMSNorm(self.d_kv_comp, eps=config.norm_eps)
        self.w_uk = nn.Linear(
            self.d_kv_comp, self.n_heads * self.head_dim, bias=False
        )
        self.w_uv = nn.Linear(
            self.d_kv_comp, self.n_heads * self.head_dim, bias=False
        )

        # 3. Shared decoupled RoPE key projection (1 head shared across all n_heads)
        self.w_kr = nn.Linear(self.d_model, self.d_rope, bias=False)

        # 4. Output projection & decoupled RoPE table
        self.w_o = nn.Linear(
            self.n_heads * self.head_dim, self.d_model, bias=config.bias
        )
        self.rope = RotaryEmbedding(
            dim=self.d_rope,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )
        self.attn_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )
        self.resid_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )

    def _compute_queries(
        self, x: Tensor, start_pos: int
    ) -> tuple[Tensor, Tensor]:
        """Compute per-head content queries `q_c` and RoPE-rotated positional queries `q_r`."""
        bsz, q_len, _ = x.shape
        if self.w_dq is not None and self.q_norm is not None:
            q_source = self.q_norm(self.w_dq(x))
        else:
            q_source = x

        q_c = (
            self.w_uq(q_source)
            .view(bsz, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )  # (B, n_heads, L_q, d_h)
        q_r = (
            self.w_qr(q_source)
            .view(bsz, q_len, self.n_heads, self.d_rope)
            .transpose(1, 2)
        )  # (B, n_heads, L_q, d_rope)
        q_r = self.rope(q_r, start_pos=start_pos)
        return q_c, q_r

    def _forward_materialized(
        self,
        q_c: Tensor,
        q_r: Tensor,
        c_kv: Tensor,
        k_r: Tensor,
        start_pos: int,
    ) -> Tensor:
        """Standard materialized attention (explicitly up-projecting K^C and V^C)."""
        bsz, _, q_len, _ = q_c.shape
        k_len = c_kv.shape[1]

        k_c = (
            self.w_uk(c_kv)
            .view(bsz, k_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )  # (B, n_heads, L_k, d_h)
        v_c = (
            self.w_uv(c_kv)
            .view(bsz, k_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )  # (B, n_heads, L_k, d_h)

        k_r_shared = k_r.unsqueeze(1).expand(
            bsz, self.n_heads, k_len, self.d_rope
        )

        q_full = torch.cat((q_c, q_r), dim=-1)  # (B, n_heads, L_q, d_h + d_rope)
        k_full = torch.cat((k_c, k_r_shared), dim=-1)  # (B, n_heads, L_k, d_h + d_rope)

        scores = torch.matmul(q_full, k_full.transpose(-2, -1)) * self.scale
        probs = causal_attention_scores_to_probs(
            scores, q_len=q_len, k_len=k_len, start_pos=start_pos
        )
        probs = self.attn_dropout(probs)

        attn_out = torch.matmul(probs, v_c)  # (B, n_heads, L_q, d_h)
        return (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(bsz, q_len, self.n_heads * self.head_dim)
        )

    def _forward_absorbed(
        self,
        q_c: Tensor,
        q_r: Tensor,
        c_kv: Tensor,
        k_r: Tensor,
        start_pos: int,
    ) -> Tensor:
        """Matrix-absorbed attention operating directly on compressed latent `c_kv`."""
        bsz, _, q_len, _ = q_c.shape
        k_len = c_kv.shape[1]

        # self.w_uk.weight has shape (n_heads * d_h, d_c) -> reshape to (n_heads, d_h, d_c)
        w_uk_heads = self.w_uk.weight.view(
            self.n_heads, self.head_dim, self.d_kv_comp
        )
        # Absorb W_i^{UK} into content queries: (B, H, L_q, d_h) x (H, d_h, d_c) -> (B, H, L_q, d_c)
        q_absorbed = torch.einsum("bhqd,hdc->bhqc", q_c, w_uk_heads)

        # Latent content logits: (B, H, L_q, d_c) x (B, L_k, d_c) -> (B, H, L_q, L_k)
        content_scores = torch.einsum("bhqc,bkc->bhqk", q_absorbed, c_kv)
        # Shared decoupled RoPE logits: (B, H, L_q, d_rope) x (B, L_k, d_rope) -> (B, H, L_q, L_k)
        rope_scores = torch.einsum("bhqr,bkr->bhqk", q_r, k_r)

        scores = (content_scores + rope_scores) * self.scale
        probs = causal_attention_scores_to_probs(
            scores, q_len=q_len, k_len=k_len, start_pos=start_pos
        )
        probs = self.attn_dropout(probs)

        # Aggregate values in latent space R^{d_c} first: (B, H, L_q, L_k) x (B, L_k, d_c) -> (B, H, L_q, d_c)
        latent_context = torch.einsum("bhqk,bkc->bhqc", probs, c_kv)

        # Project only the L_q output tokens via W_i^{UV}: (H, d_h, d_c)
        w_uv_heads = self.w_uv.weight.view(
            self.n_heads, self.head_dim, self.d_kv_comp
        )
        attn_out = torch.einsum("bhqc,hdc->bhqd", latent_context, w_uv_heads)

        return (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(bsz, q_len, self.n_heads * self.head_dim)
        )

    def forward(
        self,
        x: Tensor,
        cache: LayerKVCache | None = None,
        use_absorbed: bool | None = None,
    ) -> Tensor:
        """Compute causal Multi-Head Latent Attention.

        Args:
            x: Input hidden states of shape `(B, L, d_model)`.
            cache: Optional `LatentLayerCache` storing `(c_kv, k_rope)`.
            use_absorbed: Force matrix-absorbed execution (`True`) or materialized execution
                (`False`). Defaults to `True` whenever `cache` is provided, and `False`
                during full-sequence uncached training.

        Returns:
            Output tensor of shape `(B, L, d_model)`.
        """
        start_pos = cache.seq_len if cache is not None else 0
        q_c, q_r = self._compute_queries(x, start_pos=start_pos)

        c_kv_new = self.kv_norm(self.w_dkv(x))  # (B, L, d_kv_comp)
        k_r_new = self.rope(self.w_kr(x), start_pos=start_pos)  # (B, L, d_rope)

        if cache is not None:
            if not isinstance(cache, LatentLayerCache):
                raise TypeError(
                    f"Expected LatentLayerCache, got {type(cache).__name__}."
                )
            c_kv, k_r = cache.update(c_kv_new, k_r_new)
        else:
            c_kv, k_r = c_kv_new, k_r_new

        absorbed_mode = (cache is not None) if use_absorbed is None else use_absorbed
        if absorbed_mode:
            merged = self._forward_absorbed(
                q_c=q_c, q_r=q_r, c_kv=c_kv, k_r=k_r, start_pos=start_pos
            )
        else:
            merged = self._forward_materialized(
                q_c=q_c, q_r=q_r, c_kv=c_kv, k_r=k_r, start_pos=start_pos
            )

        return self.resid_dropout(self.w_o(merged))
