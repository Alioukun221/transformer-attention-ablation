"""Typed configuration schemas and mathematical validation for Transformer experiments.

Supports four causal attention architectures:
- MHA (Multi-Head Attention): n_kv_heads = n_heads
- MQA (Multi-Query Attention): n_kv_heads = 1
- GQA (Grouped-Query Attention): 1 < n_kv_heads < n_heads, dividing n_heads
- MLA (Multi-Head Latent Attention, DeepSeek-V2): Low-rank joint KV compression
  with decoupled Rotary Positional Embeddings (RoPE).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

AttentionType = Literal["mha", "mqa", "gqa", "mla"]
DatasetName = Literal["tinystories", "fineweb-edu"]
DTypeName = Literal["float32", "float16", "bfloat16", "auto"]

VALID_ATTENTION_TYPES: tuple[str, ...] = ("mha", "mqa", "gqa", "mla")


def compute_swiglu_hidden_dim(d_model: int, multiple_of: int = 64) -> int:
    """Compute parameter-matched SwiGLU intermediate dimension.

    Standard 2-matrix FFN uses hidden dimension 4 * d_model (8 * d_model^2 params).
    SwiGLU uses 3 matrices (W_gate, W_up, W_down), so setting
    d_ff = (2/3) * (4 * d_model) = (8/3) * d_model preserves parameter & FLOP parity,
    rounded up to the nearest `multiple_of` for hardware GEMM alignment.
    """
    if multiple_of <= 0:
        raise ValueError(f"multiple_of must be positive, got {multiple_of}.")
    raw_dim = int((8 * d_model) / 3)
    return multiple_of * ((raw_dim + multiple_of - 1) // multiple_of)


@dataclass
class ModelConfig:
    """Architectural hyperparameters for the causal Transformer Language Model."""

    # Vocabulary: GPT-2 tiktoken has 50,257 tokens; padded to 50,304 (786 * 64)
    # for optimal Tensor Core / SIMD alignment.
    vocab_size: int = 50304
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    head_dim: int | None = None

    # Attention variant & KV sharing
    attention_type: AttentionType = "mha"
    n_kv_heads: int | None = None

    # DeepSeek-V2 MLA specific hyperparameters
    d_kv_comp: int = 128
    d_q_comp: int | None = 256
    d_rope: int = 32

    # Feed-forward (SwiGLU), RoPE, and RMSNorm
    d_ff: int | None = None
    multiple_of: int = 64
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    bias: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {self.vocab_size}.")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be > 0, got {self.d_model}.")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be > 0, got {self.n_layers}.")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be > 0, got {self.n_heads}.")

        if self.attention_type not in VALID_ATTENTION_TYPES:
            raise ValueError(
                f"attention_type must be one of {VALID_ATTENTION_TYPES}, "
                f"got {self.attention_type!r}."
            )

        if self.head_dim is None:
            if self.d_model % self.n_heads != 0:
                raise ValueError(
                    f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}) "
                    "when head_dim is not explicitly specified."
                )
            self.head_dim = self.d_model // self.n_heads
        elif self.head_dim <= 0:
            raise ValueError(f"head_dim must be > 0, got {self.head_dim}.")

        if self.d_ff is None:
            self.d_ff = compute_swiglu_hidden_dim(self.d_model, self.multiple_of)
        elif self.d_ff <= 0:
            raise ValueError(f"d_ff must be > 0, got {self.d_ff}.")

        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {self.max_seq_len}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")

        # Resolve and validate attention-variant invariants
        if self.attention_type == "mha":
            if self.n_kv_heads is None:
                self.n_kv_heads = self.n_heads
            elif self.n_kv_heads != self.n_heads:
                raise ValueError(
                    f"MHA requires n_kv_heads == n_heads ({self.n_heads}), "
                    f"got {self.n_kv_heads}."
                )
            if self.head_dim % 2 != 0:
                raise ValueError(
                    f"RoPE requires an even head_dim, got {self.head_dim}."
                )

        elif self.attention_type == "mqa":
            if self.n_kv_heads is None:
                self.n_kv_heads = 1
            elif self.n_kv_heads != 1:
                raise ValueError(
                    f"MQA requires n_kv_heads == 1, got {self.n_kv_heads}."
                )
            if self.head_dim % 2 != 0:
                raise ValueError(
                    f"RoPE requires an even head_dim, got {self.head_dim}."
                )

        elif self.attention_type == "gqa":
            if self.n_kv_heads is None:
                raise ValueError(
                    "GQA requires an explicit n_kv_heads with 1 < n_kv_heads < n_heads."
                )
            if not (1 < self.n_kv_heads < self.n_heads):
                raise ValueError(
                    f"GQA requires 1 < n_kv_heads < n_heads ({self.n_heads}), "
                    f"got n_kv_heads={self.n_kv_heads}. Use 'mqa' for 1 or 'mha' for {self.n_heads}."
                )
            if self.n_heads % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
                )
            if self.head_dim % 2 != 0:
                raise ValueError(
                    f"RoPE requires an even head_dim, got {self.head_dim}."
                )

        elif self.attention_type == "mla":
            if self.d_kv_comp <= 0:
                raise ValueError(f"MLA d_kv_comp must be > 0, got {self.d_kv_comp}.")
            if self.d_q_comp is not None and self.d_q_comp <= 0:
                raise ValueError(
                    f"MLA d_q_comp must be > 0 or None, got {self.d_q_comp}."
                )
            if self.d_rope <= 0 or self.d_rope % 2 != 0:
                raise ValueError(
                    f"MLA d_rope must be a positive even integer, got {self.d_rope}."
                )

    def kv_cache_elements_per_token_per_layer(self) -> int:
        """Theoretical number of scalar elements cached per token in one layer.

        - MHA: 2 * n_heads * head_dim
        - MQA: 2 * head_dim
        - GQA: 2 * n_kv_heads * head_dim
        - MLA: d_kv_comp + d_rope  (joint latent c_t^{KV} and shared decoupled k_t^R)
        """
        assert self.head_dim is not None
        if self.attention_type == "mla":
            return self.d_kv_comp + self.d_rope
        assert self.n_kv_heads is not None
        return 2 * self.n_kv_heads * self.head_dim

    def kv_cache_bytes(
        self,
        batch_size: int,
        seq_len: int,
        bytes_per_elem: int = 2,
    ) -> int:
        """Total theoretical KV-cache memory in bytes across all Transformer layers."""
        if batch_size <= 0 or seq_len < 0 or bytes_per_elem <= 0:
            raise ValueError("Invalid batch_size, seq_len, or bytes_per_elem.")
        elems_per_tok = self.kv_cache_elements_per_token_per_layer()
        return batch_size * seq_len * self.n_layers * elems_per_tok * bytes_per_elem


@dataclass
class DataConfig:
    """Dataset and tokenization configuration."""

    dataset_name: DatasetName = "tinystories"
    data_dir: str = "data/tinystories"
    tokenizer_name: str = "gpt2"
    seq_len: int = 512
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {self.seq_len}.")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}.")


@dataclass
class TrainConfig:
    """Optimization, hardware, and MLflow logging configuration."""

    batch_size: int = 16
    grad_accum_steps: int = 4
    max_steps: int = 2000
    warmup_steps: int = 200
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    eval_interval: int = 100
    eval_steps: int = 25
    log_interval: int = 10
    save_interval: int = 500
    checkpoint_dir: str = "checkpoints"

    device: str = "auto"
    dtype: DTypeName = "auto"
    compile_model: bool = False
    seed: int = 42

    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment_name: str = "transformer-attention-ablation"
    run_name: str | None = None

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}.")
        if self.grad_accum_steps <= 0:
            raise ValueError(
                f"grad_accum_steps must be > 0, got {self.grad_accum_steps}."
            )
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {self.max_steps}.")
        if self.warmup_steps < 0 or self.warmup_steps > self.max_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) must be in [0, max_steps ({self.max_steps})]."
            )
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if self.min_lr < 0 or self.min_lr > self.learning_rate:
            raise ValueError(
                f"min_lr ({self.min_lr}) must be in [0, learning_rate ({self.learning_rate})]."
            )


@dataclass
class ExperimentConfig:
    """Top-level reproducible experiment configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        if self.data.seq_len > self.model.max_seq_len:
            raise ValueError(
                f"data.seq_len ({self.data.seq_len}) cannot exceed "
                f"model.max_seq_len ({self.model.max_seq_len})."
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        """Instantiate and validate an ExperimentConfig from a nested dictionary."""
        model_cfg = ModelConfig(**raw.get("model", {}))
        data_cfg = DataConfig(**raw.get("data", {}))
        train_cfg = TrainConfig(**raw.get("train", {}))
        return cls(model=model_cfg, data=data_cfg, train=train_cfg)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Load and validate an ExperimentConfig from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
        with yaml_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise TypeError(f"Expected top-level YAML mapping in {yaml_path}.")
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a nested Python dictionary."""
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        """Write configuration to a YAML file."""
        yaml_path = Path(path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        with yaml_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)

    def to_flat_dict(self) -> dict[str, Any]:
        """Flatten nested configuration keys (`model.d_model`, etc.) for MLflow logging."""
        flat: dict[str, Any] = {}
        for section_name, section_dict in self.to_dict().items():
            for key, value in section_dict.items():
                flat[f"{section_name}.{key}"] = value
        return flat
