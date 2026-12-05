"""Unit tests for configuration validation, KV-cache accounting, and YAML serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from transformer_from_scratch.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
    compute_swiglu_hidden_dim,
)


def test_swiglu_hidden_dim_alignment() -> None:
    # For d_model=512: floor(8*512/3) = 1365 -> next multiple of 64 is 1408 (22 * 64)
    assert compute_swiglu_hidden_dim(512, multiple_of=64) == 1408
    # For d_model=768: floor(8*768/3) = 2048 -> already divisible by 64
    assert compute_swiglu_hidden_dim(768, multiple_of=64) == 2048


def test_attention_variants_resolution_and_kv_cache_math() -> None:
    mha = ModelConfig(d_model=512, n_layers=8, n_heads=8, attention_type="mha")
    assert mha.head_dim == 64
    assert mha.n_kv_heads == 8
    # 2 * 8 * 64 = 1024 elements/token/layer
    assert mha.kv_cache_elements_per_token_per_layer() == 1024

    mqa = ModelConfig(d_model=512, n_layers=8, n_heads=8, attention_type="mqa")
    assert mqa.n_kv_heads == 1
    # 2 * 1 * 64 = 128 elements/token/layer (8x compression vs MHA)
    assert mqa.kv_cache_elements_per_token_per_layer() == 128

    gqa = ModelConfig(
        d_model=512, n_layers=8, n_heads=8, attention_type="gqa", n_kv_heads=2
    )
    assert gqa.n_kv_heads == 2
    # 2 * 2 * 64 = 256 elements/token/layer (4x compression vs MHA)
    assert gqa.kv_cache_elements_per_token_per_layer() == 256

    mla = ModelConfig(
        d_model=512,
        n_layers=8,
        n_heads=8,
        attention_type="mla",
        d_kv_comp=128,
        d_q_comp=256,
        d_rope=32,
    )
    # d_kv_comp + d_rope = 128 + 32 = 160 elements/token/layer (6.4x compression vs MHA)
    assert mla.kv_cache_elements_per_token_per_layer() == 160

    # Verify total byte calculation at L=2048, B=4, fp16/bf16 (2 bytes)
    expected_mla_bytes = 4 * 2048 * 8 * 160 * 2
    assert mla.kv_cache_bytes(batch_size=4, seq_len=2048, bytes_per_elem=2) == expected_mla_bytes


def test_invalid_attention_configurations_raise() -> None:
    # GQA requires explicit n_kv_heads dividing n_heads and strictly between 1 and n_heads
    with pytest.raises(ValueError, match="GQA requires an explicit n_kv_heads"):
        ModelConfig(d_model=512, n_heads=8, attention_type="gqa")

    with pytest.raises(ValueError, match="divisible by n_kv_heads"):
        ModelConfig(d_model=512, n_heads=8, attention_type="gqa", n_kv_heads=3)

    with pytest.raises(ValueError, match="1 < n_kv_heads < n_heads"):
        ModelConfig(d_model=512, n_heads=8, attention_type="gqa", n_kv_heads=8)

    # MLA d_rope must be even
    with pytest.raises(ValueError, match="positive even integer"):
        ModelConfig(d_model=512, n_heads=8, attention_type="mla", d_rope=33)

    # Odd head_dim must fail for RoPE
    with pytest.raises(ValueError, match="even head_dim"):
        ModelConfig(d_model=500, n_heads=10, head_dim=25, attention_type="mha")


def test_experiment_config_seq_len_validation_and_yaml_roundtrip(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot exceed model.max_seq_len"):
        ExperimentConfig(
            model=ModelConfig(max_seq_len=1024),
            data=DataConfig(seq_len=2048),
        )

    cfg = ExperimentConfig(
        model=ModelConfig(
            d_model=512,
            n_layers=6,
            n_heads=8,
            attention_type="mla",
            d_kv_comp=128,
            d_rope=32,
            max_seq_len=2048,
        ),
        data=DataConfig(dataset_name="fineweb-edu", seq_len=2048),
        train=TrainConfig(batch_size=8, max_steps=1000, warmup_steps=100),
    )

    yaml_file = tmp_path / "mla_2048.yaml"
    cfg.to_yaml(yaml_file)

    reloaded = ExperimentConfig.from_yaml(yaml_file)
    assert reloaded == cfg

    flat = reloaded.to_flat_dict()
    assert flat["model.attention_type"] == "mla"
    assert flat["data.seq_len"] == 2048
    assert flat["train.max_steps"] == 1000
