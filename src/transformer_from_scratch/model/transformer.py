"""Complete Pre-Norm Causal Transformer Language Model from scratch."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from transformer_from_scratch.attention import KVCache
from transformer_from_scratch.config import ModelConfig
from transformer_from_scratch.layers import RMSNorm
from transformer_from_scratch.model.block import TransformerBlock
from transformer_from_scratch.model.flops import count_parameters_breakdown


class TransformerLM(nn.Module):
    r"""Autoregressive Causal Transformer Language Model.

    Supports interchangeable MHA, MQA, GQA, and DeepSeek-V2 MLA attention backbones
    with Pre-RMSNorm, RoPE, SwiGLU, optional embedding-softmax weight tying,
    residual depth-scaled initialization ($\sigma / \sqrt{2 N_{\text{layers}}}$),
    and KV-cached autoregressive generation.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Apply GPT-2 / DeepSeek residual projection scaling: 0.02 / sqrt(2 * n_layers)
        residual_std = 0.02 / math.sqrt(2.0 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("w_o.weight", "w_down.weight")):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def allocate_kv_cache(self) -> KVCache:
        """Create an empty `KVCache` matching this model's layer count and attention type."""
        return KVCache.from_config(self.config)

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Return total unique trainable parameters (optionally excluding token embeddings)."""
        breakdown = count_parameters_breakdown(self)
        if non_embedding:
            return breakdown["total"] - breakdown["embeddings"]
        return breakdown["total"]

    def parameter_breakdown(self) -> dict[str, int]:
        """Return parameter count dictionary grouped by submodule category."""
        return count_parameters_breakdown(self)

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Compute next-token logits and optional cross-entropy loss.

        Args:
            idx: Token indices of shape `(B, L)` (`torch.long`).
            targets: Optional shifted target indices of shape `(B, L)`.
            kv_cache: Optional `KVCache` for incremental prefill and 1-token decoding.

        Returns:
            Tuple `(logits, loss)` where `logits` has shape `(B, L, vocab_size)` and
            `loss` is a scalar tensor if `targets` is provided, else `None`.
        """
        if idx.ndim != 2:
            raise ValueError(f"Expected 2D token index tensor (B, L), got shape {tuple(idx.shape)}.")

        h = self.emb_dropout(self.tok_emb(idx))
        for layer_idx, block in enumerate(self.blocks):
            layer_cache = kv_cache[layer_idx] if kv_cache is not None else None
            h = block(h, cache=layer_cache)

        h = self.norm_f(h)
        logits = self.lm_head(h)

        loss: Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        use_kv_cache: bool = True,
    ) -> Tensor:
        """Autoregressively sample `max_new_tokens` tokens from `prompt_tokens`.

        Args:
            prompt_tokens: Initial prompt tensor of shape `(B, L_prompt)`.
            max_new_tokens: Number of tokens to generate.
            temperature: Sampling temperature (`0.0` selects greedy `argmax`).
            top_k: Optional top-k logit filtering before softmax.
            eos_token_id: Optional end-of-sequence token ID (halts when all batch rows emit EOS).
            use_kv_cache: Use incremental `KVCache` (`StandardLayerCache` or matrix-absorbed
                `LatentLayerCache`) when `True`, or recompute full context when `False`.

        Returns:
            Completed token tensor of shape `(B, L_prompt + generated_len)`.
        """
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}.")
        if max_new_tokens == 0:
            return prompt_tokens

        was_training = self.training
        self.eval()

        tokens = prompt_tokens.clone()
        kv_cache = self.allocate_kv_cache() if use_kv_cache else None
        finished = torch.zeros(tokens.size(0), dtype=torch.bool, device=tokens.device)

        for step in range(max_new_tokens):
            if kv_cache is not None:
                model_input = tokens if step == 0 else tokens[:, -1:]
                logits, _ = self(model_input, kv_cache=kv_cache)
            else:
                context = tokens[:, -self.config.max_seq_len :]
                logits, _ = self(context, kv_cache=None)

            next_logits = logits[:, -1, :]  # (B, vocab_size)

            if temperature == 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_logits / temperature
                if top_k is not None and top_k > 0:
                    k_val = min(top_k, scaled_logits.size(-1))
                    threshold = torch.topk(scaled_logits, k_val)[0][..., -1, None]
                    scaled_logits = scaled_logits.masked_fill(
                        scaled_logits < threshold, float("-inf")
                    )
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            tokens = torch.cat((tokens, next_token), dim=1)

            if eos_token_id is not None:
                finished |= next_token.squeeze(-1) == eos_token_id
                if bool(finished.all()):
                    break

        if was_training:
            self.train()
        return tokens
