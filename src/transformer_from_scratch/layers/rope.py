"""Rotary Positional Embeddings (RoPE) from scratch.

Reference:
    Su et al. (2021), "RoFormer: Enhanced Transformer with Rotary Position Embedding",
    arXiv:2104.09864.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    r"""Apply 2D block-diagonal planar rotations $R_{\Theta, m}^d \in SO(d)$ to `x`.

    Splits the last dimension $d$ into consecutive pairs $(x_{2i}, x_{2i+1})$ and computes:
    $$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix}
      = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}
        \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$
    Real-valued arithmetic in FP32 guarantees full kernel support across CUDA, Apple MPS,
    and CPU under `float32`, `float16`, and `bfloat16`.

    Args:
        x: Input tensor of shape `(B, H, L, D)` or `(B, L, D)` with even `D`.
        cos: Cosine frequencies of shape `(L, D // 2)`.
        sin: Sine frequencies of shape `(L, D // 2)`.

    Returns:
        Rotated tensor of the same shape and dtype as `x`.
    """
    if x.ndim not in (3, 4):
        raise ValueError(f"Expected 3D (B, L, D) or 4D (B, H, L, D) tensor, got shape {tuple(x.shape)}.")

    x_fp32 = x.float()
    x_even = x_fp32[..., 0::2]
    x_odd = x_fp32[..., 1::2]

    # Broadcast cos/sin across batch (and optional head) axes
    if x.ndim == 4:
        cos_b = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, L, D // 2)
        sin_b = sin.unsqueeze(0).unsqueeze(0)
    else:
        cos_b = cos.unsqueeze(0)  # (1, L, D // 2)
        sin_b = sin.unsqueeze(0)

    rot_even = x_even * cos_b - x_odd * sin_b
    rot_odd = x_even * sin_b + x_odd * cos_b

    out = torch.stack((rot_even, rot_odd), dim=-1).flatten(start_dim=-2)
    return out.to(dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    r"""Precomputed Rotary Positional Embedding cache with offset support for KV-caching.

    Frequencies are defined by $\theta_i = \Theta^{-2i / d}$ for $i \in \{0, \dots, d/2 - 1\}$.
    Because $(R_{\Theta, m}^d)^\top R_{\Theta, n}^d = R_{\Theta, n - m}^d$, the inner product
    $\langle R_{\Theta, m}^d q, R_{\Theta, n}^d k \rangle$ depends solely on the relative
    displacement $n - m$.
    """

    cos_cached: Tensor
    sin_cached: Tensor
    inv_freq: Tensor

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"RoPE dimension must be a positive even integer, got {dim}.")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}.")
        if theta <= 0.0:
            raise ValueError(f"RoPE theta must be > 0, got {theta}.")

        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (
            theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        positions = torch.arange(
            seq_len, device=self.inv_freq.device, dtype=torch.float32
        )
        freqs = torch.outer(positions, self.inv_freq)  # (seq_len, dim // 2)
        self.register_buffer("cos_cached", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs), persistent=False)
        self.max_seq_len = seq_len

    def get_cos_sin(self, seq_len: int, start_pos: int = 0) -> tuple[Tensor, Tensor]:
        """Slice precomputed `(cos, sin)` tables for positions `[start_pos, start_pos + seq_len)`."""
        if start_pos < 0 or seq_len < 0:
            raise ValueError(
                f"start_pos ({start_pos}) and seq_len ({seq_len}) must be non-negative."
            )
        end_pos = start_pos + seq_len
        if end_pos > self.max_seq_len:
            self._build_cache(end_pos)
        return (
            self.cos_cached[start_pos:end_pos],
            self.sin_cached[start_pos:end_pos],
        )

    def forward(self, x: Tensor, start_pos: int = 0) -> Tensor:
        """Rotate query or key tensor `x` starting at absolute token index `start_pos`.

        Args:
            x: Tensor of shape `(B, H, L, D)` or `(B, L, D)` where `D == self.dim`.
            start_pos: Absolute sequence offset (0 during prefill/training, `cache_len` during decode).

        Returns:
            Rotated tensor of identical shape and dtype.
        """
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"Expected last dimension {self.dim}, got {x.shape[-1]}."
            )
        seq_len = x.shape[-2]
        cos, sin = self.get_cos_sin(seq_len=seq_len, start_pos=start_pos)
        return apply_rotary_emb(x, cos, sin)
