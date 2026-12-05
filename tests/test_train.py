"""Unit tests for AdamW parameter decay grouping, Cosine LR schedule, YAML suite, and Trainer+MLflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from transformer_from_scratch.config import (
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    TrainConfig,
)
from transformer_from_scratch.model import TransformerLM
from transformer_from_scratch.train import (
    Trainer,
    build_adamw_optimizer,
    cosine_lr_schedule,
)


def test_cosine_lr_schedule_boundaries_and_monotonicity() -> None:
    max_lr, min_lr = 3e-4, 3e-5
    warmup, total = 10, 100

    # Linear warmup reaches peak at step = warmup - 1
    lr_start = cosine_lr_schedule(0, total, warmup, max_lr, min_lr)
    lr_peak = cosine_lr_schedule(warmup - 1, total, warmup, max_lr, min_lr)
    lr_warmup_end = cosine_lr_schedule(warmup, total, warmup, max_lr, min_lr)
    lr_mid = cosine_lr_schedule(55, total, warmup, max_lr, min_lr)
    lr_end = cosine_lr_schedule(total, total, warmup, max_lr, min_lr)

    assert pytest.approx(lr_start) == max_lr * 0.1
    assert pytest.approx(lr_peak) == max_lr
    assert pytest.approx(lr_warmup_end) == max_lr
    assert pytest.approx(lr_mid) == 0.5 * (max_lr + min_lr)
    assert pytest.approx(lr_end) == min_lr


def test_adamw_parameter_decay_split_no_duplicates() -> None:
    m_cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        attention_type="mla",
        d_kv_comp=16,
        d_q_comp=32,
        d_rope=8,
        tie_embeddings=True,
    )
    t_cfg = TrainConfig(weight_decay=0.1)
    model = TransformerLM(m_cfg)
    opt = build_adamw_optimizer(model, t_cfg, device_type="cpu")

    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert opt.param_groups[1]["weight_decay"] == 0.0

    # Every 1D RMSNorm gain vector must reside in the zero-decay group
    assert all(p.ndim >= 2 for p in opt.param_groups[0]["params"])
    assert all(p.ndim < 2 for p in opt.param_groups[1]["params"])

    total_opt_numel = sum(
        p.numel() for group in opt.param_groups for p in group["params"]
    )
    assert total_opt_numel == model.num_parameters()


def test_all_repository_yaml_configs_parse_cleanly() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    yaml_paths = sorted((repo_root / "configs").rglob("*.yaml"))
    assert len(yaml_paths) >= 10

    for yaml_path in yaml_paths:
        cfg = ExperimentConfig.from_yaml(yaml_path)
        assert cfg.data.seq_len <= cfg.model.max_seq_len


def test_trainer_end_to_end_with_mlflow_and_checkpoint_resume(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "shards"
    data_dir.mkdir()

    rng = np.random.default_rng(7)
    (data_dir / "train.bin").write_bytes(
        rng.integers(0, 128, size=1024, dtype=np.uint16).tobytes()
    )
    (data_dir / "val.bin").write_bytes(
        rng.integers(0, 128, size=512, dtype=np.uint16).tobytes()
    )

    mlflow_db = tmp_path / "test_mlflow.db"
    ckpt_dir = tmp_path / "ckpts"

    cfg = ExperimentConfig(
        model=ModelConfig(
            vocab_size=128,
            d_model=64,
            n_layers=2,
            n_heads=4,
            head_dim=16,
            attention_type="mla",
            d_kv_comp=16,
            d_q_comp=32,
            d_rope=8,
            max_seq_len=64,
        ),
        data=DataConfig(
            dataset_name="tinystories",
            data_dir=str(data_dir),
            seq_len=32,
        ),
        train=TrainConfig(
            batch_size=2,
            grad_accum_steps=2,
            max_steps=3,
            warmup_steps=1,
            eval_interval=2,
            eval_steps=2,
            log_interval=1,
            save_interval=3,
            checkpoint_dir=str(ckpt_dir),
            device="cpu",
            dtype="float32",
            mlflow_tracking_uri=f"sqlite:///{mlflow_db}",
            mlflow_experiment_name="pytest-ablation",
            run_name="pytest_mla_smoke",
        ),
    )

    trainer = Trainer(cfg, enable_mlflow=True)
    metrics = trainer.train()

    assert "train.loss" in metrics
    assert "val.perplexity" in metrics
    assert (ckpt_dir / "pytest_mla_smoke" / "best.pt").is_file()
    assert (ckpt_dir / "pytest_mla_smoke" / "last.pt").is_file()

    # Verify resuming from saved checkpoint
    cfg.train.max_steps = 4
    resumed_trainer = Trainer(cfg, enable_mlflow=False)
    resumed_metrics = resumed_trainer.train(
        resume_from=ckpt_dir / "pytest_mla_smoke" / "last.pt"
    )
    assert np.isfinite(resumed_metrics["val.loss"])
