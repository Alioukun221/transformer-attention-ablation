"""AdamW parameter grouping, Cosine Learning Rate scheduler, and device/AMP resolution."""

from __future__ import annotations

import math

import torch
from torch import nn

from transformer_from_scratch.config import DTypeName, TrainConfig


def resolve_device_and_dtype(
    device_spec: str = "auto",
    dtype_spec: DTypeName = "auto",
) -> tuple[torch.device, torch.dtype]:
    """Resolve target `torch.device` and mixed-precision `torch.dtype`."""
    if device_spec == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_spec)

    if dtype_spec == "auto":
        if device.type == "cuda":
            dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        elif device.type == "mps":
            dtype = torch.bfloat16
        else:
            dtype = torch.float32
    else:
        mapping = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if dtype_spec not in mapping:
            raise ValueError(f"Unsupported dtype: {dtype_spec!r}.")
        dtype = mapping[dtype_spec]

    return device, dtype


def build_adamw_optimizer(
    model: nn.Module,
    train_cfg: TrainConfig,
    device_type: str = "cpu",
) -> torch.optim.AdamW:
    """Create AdamW with weight decay applied strictly to >=2D matrices (excluding norms/biases)."""
    seen: set[int] = set()
    decay_params: list[nn.Parameter] = []
    nodecay_params: list[nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    optim_groups = [
        {"params": decay_params, "weight_decay": train_cfg.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device_type == "cuda" and torch.cuda.is_available()
    return torch.optim.AdamW(
        optim_groups,
        lr=train_cfg.learning_rate,
        betas=(train_cfg.beta1, train_cfg.beta2),
        fused=use_fused,
    )


def cosine_lr_schedule(
    step: int,
    max_steps: int,
    warmup_steps: int,
    learning_rate: float,
    min_lr: float,
) -> float:
    r"""Compute learning rate at 0-indexed `step` under linear warmup + cosine annealing.

    - For $0 \le t < T_{\text{warmup}}$:
      $$\eta_t = \eta_{\max} \cdot \frac{t + 1}{T_{\text{warmup}}}$$
    - For $T_{\text{warmup}} \le t \le T_{\max}$:
      $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - T_{\text{warmup}}}{T_{\max} - T_{\text{warmup}}}\right)\right)$$
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}.")
    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * float(step + 1) / float(warmup_steps)
    if step >= max_steps or max_steps == warmup_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (learning_rate - min_lr)
