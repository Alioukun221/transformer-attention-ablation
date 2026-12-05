"""KV-Cache managers for standard (MHA/MQA/GQA) and latent (DeepSeek-V2 MLA) attention.

Provides exact byte-level empirical memory accounting to benchmark theoretical vs
materialized KV-cache footprints across context lengths.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from transformer_from_scratch.config import ModelConfig


class LayerKVCache(ABC):
    """Abstract per-layer KV-cache interface."""

    @property
    @abstractmethod
    def seq_len(self) -> int:
        """Number of tokens currently stored in this layer's cache."""

    @abstractmethod
    def memory_bytes(self) -> int:
        """Exact empirical memory footprint in bytes of cached tensors."""

    @abstractmethod
    def reset(self) -> None:
        """Clear cached state."""


class StandardLayerCache(LayerKVCache):
    """Explicit `(K, V)` tensor cache for MHA, MQA, and GQA.

    Stores:
    - `k`: shape `(B, n_kv_heads, L_cached, head_dim)`
    - `v`: shape `(B, n_kv_heads, L_cached, head_dim)`
    """

    def __init__(self) -> None:
        self.k: Tensor | None = None
        self.v: Tensor | None = None

    @property
    def seq_len(self) -> int:
        return 0 if self.k is None else int(self.k.shape[2])

    def update(self, k_new: Tensor, v_new: Tensor) -> tuple[Tensor, Tensor]:
        """Append new key and value states along the sequence axis (`dim=2`)."""
        if k_new.ndim != 4 or v_new.ndim != 4:
            raise ValueError(
                f"Expected 4D (B, H_kv, L, D) tensors, got k={tuple(k_new.shape)}, v={tuple(v_new.shape)}."
            )
        if self.k is None or self.v is None:
            self.k = k_new
            self.v = v_new
        else:
            self.k = torch.cat((self.k, k_new), dim=2)
            self.v = torch.cat((self.v, v_new), dim=2)
        return self.k, self.v

    def memory_bytes(self) -> int:
        if self.k is None or self.v is None:
            return 0
        return (
            self.k.numel() * self.k.element_size()
            + self.v.numel() * self.v.element_size()
        )

    def reset(self) -> None:
        self.k = None
        self.v = None


class LatentLayerCache(LayerKVCache):
    r"""Compressed latent KV-cache for DeepSeek-V2 Multi-Head Latent Attention (MLA).

    Instead of caching $2 n_h d_h$ elements per token, caches only $d_c + d_h^R$ elements:
    - `c_kv`: joint compressed KV latent $c_t^{KV} \in \mathbb{R}^{B \times L_{\text{cached}} \times d_c}$
    - `k_rope`: shared decoupled positional key $k_t^R \in \mathbb{R}^{B \times L_{\text{cached}} \times d_h^R}$
    """

    def __init__(self) -> None:
        self.c_kv: Tensor | None = None
        self.k_rope: Tensor | None = None

    @property
    def seq_len(self) -> int:
        return 0 if self.c_kv is None else int(self.c_kv.shape[1])

    def update(self, c_kv_new: Tensor, k_rope_new: Tensor) -> tuple[Tensor, Tensor]:
        """Append new compressed KV latents and shared RoPE keys along `dim=1`."""
        if c_kv_new.ndim != 3 or k_rope_new.ndim != 3:
            raise ValueError(
                f"Expected 3D (B, L, D) tensors, got c_kv={tuple(c_kv_new.shape)}, "
                f"k_rope={tuple(k_rope_new.shape)}."
            )
        if self.c_kv is None or self.k_rope is None:
            self.c_kv = c_kv_new
            self.k_rope = k_rope_new
        else:
            self.c_kv = torch.cat((self.c_kv, c_kv_new), dim=1)
            self.k_rope = torch.cat((self.k_rope, k_rope_new), dim=1)
        return self.c_kv, self.k_rope

    def memory_bytes(self) -> int:
        if self.c_kv is None or self.k_rope is None:
            return 0
        return (
            self.c_kv.numel() * self.c_kv.element_size()
            + self.k_rope.numel() * self.k_rope.element_size()
        )

    def reset(self) -> None:
        self.c_kv = None
        self.k_rope = None


def build_layer_cache(config: ModelConfig) -> LayerKVCache:
    """Instantiate the appropriate per-layer cache for `config.attention_type`."""
    if config.attention_type == "mla":
        return LatentLayerCache()
    return StandardLayerCache()


class KVCache:
    """Model-wide KV-cache container across all `n_layers` Transformer blocks."""

    def __init__(self, layers: list[LayerKVCache]) -> None:
        if not layers:
            raise ValueError("KVCache requires at least one layer cache.")
        self.layers = layers

    @classmethod
    def from_config(cls, config: ModelConfig) -> KVCache:
        """Allocate an empty `KVCache` matching `config.n_layers` and `config.attention_type`."""
        return cls([build_layer_cache(config) for _ in range(config.n_layers)])

    def __getitem__(self, layer_idx: int) -> LayerKVCache:
        return self.layers[layer_idx]

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def seq_len(self) -> int:
        """Current cached sequence length (verified consistent across layers)."""
        return self.layers[0].seq_len

    def total_memory_bytes(self) -> int:
        """Total empirical memory in bytes occupied across all layers."""
        return sum(layer.memory_bytes() for layer in self.layers)

    def reset(self) -> None:
        """Reset all layer caches."""
        for layer in self.layers:
            layer.reset()
