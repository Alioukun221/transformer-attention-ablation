"""End-to-end Causal LM Trainer with AMP, Gradient Accumulation, Checkpointing, and MLflow."""

from __future__ import annotations

import argparse
import contextlib
import math
import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import torch
from torch import Tensor

from transformer_from_scratch.config import ExperimentConfig
from transformer_from_scratch.data import create_dataloader
from transformer_from_scratch.model import (
    TransformerLM,
    decode_attention_arithmetic_intensity,
    estimate_prefill_flops,
)
from transformer_from_scratch.train.optim import (
    build_adamw_optimizer,
    cosine_lr_schedule,
    resolve_device_and_dtype,
)


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _infinite_batches(
    loader: torch.utils.data.DataLoader[tuple[Tensor, Tensor]],
) -> Iterator[tuple[Tensor, Tensor]]:
    while True:
        yield from loader


class Trainer:
    """Researcher-grade training and evaluation loop with MLflow tracking."""

    def __init__(
        self,
        config: ExperimentConfig,
        enable_mlflow: bool = True,
    ) -> None:
        self.config = config
        self.enable_mlflow = enable_mlflow

        set_reproducible_seed(config.train.seed)
        self.device, self.amp_dtype = resolve_device_and_dtype(
            config.train.device, config.train.dtype
        )

        self.model = TransformerLM(config.model).to(self.device)
        if config.train.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)  # type: ignore[assignment]

        self.optimizer = build_adamw_optimizer(
            self.model, config.train, device_type=self.device.type
        )
        use_grad_scaler = (
            self.device.type == "cuda" and self.amp_dtype == torch.float16
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

        self.run_name = (
            config.train.run_name
            or f"{config.data.dataset_name}_{config.model.attention_type}_L{config.data.seq_len}"
        )
        self.ckpt_dir = Path(config.train.checkpoint_dir) / self.run_name

    def _autocast_ctx(self) -> contextlib.AbstractContextManager[Any]:
        if self.amp_dtype == torch.float32:
            return contextlib.nullcontext()
        if self.device.type in ("cuda", "mps", "cpu"):
            return torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype
            )
        return contextlib.nullcontext()

    def architectural_summary(self) -> dict[str, float | int]:
        """Compute static model complexity metrics for logging and `--dry-run` inspection."""
        m_cfg = self.config.model
        d_cfg = self.config.data
        t_cfg = self.config.train

        params = self.model.parameter_breakdown()
        micro_flops = estimate_prefill_flops(
            m_cfg, seq_len=d_cfg.seq_len, batch_size=t_cfg.batch_size
        )
        step_train_flops = (
            micro_flops.total_train_step_flops * t_cfg.grad_accum_steps
        )
        kv_bytes_seq = m_cfg.kv_cache_bytes(
            batch_size=1, seq_len=d_cfg.seq_len, bytes_per_elem=2
        )
        ai_decode = decode_attention_arithmetic_intensity(
            m_cfg, cache_len=d_cfg.seq_len, batch_size=1, bytes_per_elem=2
        )

        return {
            "params.total": params["total"],
            "params.non_embedding": params["total"] - params["embeddings"],
            "params.attention": params["attention"],
            "params.ffn": params["ffn"],
            "kv_cache.elems_per_token_layer": m_cfg.kv_cache_elements_per_token_per_layer(),
            "kv_cache.mb_b1_fp16": kv_bytes_seq / (1024.0 * 1024.0),
            "flops.prefill_gflops_b1": estimate_prefill_flops(
                m_cfg, seq_len=d_cfg.seq_len, batch_size=1
            ).total_forward_flops
            / 1e9,
            "flops.train_tflops_per_step": step_train_flops / 1e12,
            "roofline.decode_ai_flops_per_byte": ai_decode,
        }

    @torch.no_grad()
    def evaluate(
        self,
        val_loader: torch.utils.data.DataLoader[tuple[Tensor, Tensor]],
        max_batches: int,
    ) -> dict[str, float]:
        """Evaluate cross-entropy loss, perplexity, and bits-per-token on `val_loader`."""
        self.model.eval()
        losses: list[float] = []
        for batch_idx, (x, y) in enumerate(val_loader):
            if batch_idx >= max_batches:
                break
            x_dev = x.to(self.device, non_blocking=True)
            y_dev = y.to(self.device, non_blocking=True)
            with self._autocast_ctx():
                _, loss = self.model(x_dev, targets=y_dev)
            assert loss is not None
            losses.append(float(loss.item()))

        self.model.train()
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        ppl = math.exp(min(mean_loss, 20.0)) if math.isfinite(mean_loss) else float("inf")
        bpt = mean_loss / math.log(2.0) if math.isfinite(mean_loss) else float("nan")
        return {
            "val/loss": mean_loss,
            "val/perplexity": ppl,
            "val/bits_per_token": bpt,
        }

    def save_checkpoint(
        self,
        path: Path,
        step: int,
        val_loss: float,
    ) -> None:
        """Persist model weights, optimizer state, step counter, and full config."""
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_model = getattr(self.model, "_orig_mod", self.model)
        payload = {
            "step": step,
            "val_loss": val_loss,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config.to_dict(),
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore model and optimizer state from a saved checkpoint, returning `step`."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        raw_model = getattr(self.model, "_orig_mod", self.model)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return int(ckpt["step"])

    def train(self, resume_from: str | Path | None = None) -> dict[str, float]:
        """Execute full training loop with periodic validation and MLflow logging."""
        d_cfg = self.config.data
        t_cfg = self.config.train
        data_root = Path(d_cfg.data_dir)
        pin_mem = self.device.type == "cuda"

        train_loader = create_dataloader(
            bin_path=data_root / "train.bin",
            seq_len=d_cfg.seq_len,
            batch_size=t_cfg.batch_size,
            shuffle=True,
            num_workers=d_cfg.num_workers,
            pin_memory=pin_mem,
            seed=t_cfg.seed,
        )
        val_loader = create_dataloader(
            bin_path=data_root / "val.bin",
            seq_len=d_cfg.seq_len,
            batch_size=t_cfg.batch_size,
            shuffle=False,
            num_workers=d_cfg.num_workers,
            pin_memory=pin_mem,
            drop_last=False,
            seed=t_cfg.seed,
        )

        start_step = 0
        if resume_from is not None:
            start_step = self.load_checkpoint(resume_from)

        summary = self.architectural_summary()
        tokens_per_step = (
            t_cfg.batch_size * t_cfg.grad_accum_steps * d_cfg.seq_len
        )

        mlflow_ctx: contextlib.AbstractContextManager[Any]
        if self.enable_mlflow:
            mlflow.set_tracking_uri(t_cfg.mlflow_tracking_uri)
            mlflow.set_experiment(t_cfg.mlflow_experiment_name)
            mlflow_ctx = mlflow.start_run(run_name=self.run_name)
        else:
            mlflow_ctx = contextlib.nullcontext()

        best_val_loss = float("inf")
        last_metrics: dict[str, float] = {}
        batch_iter = _infinite_batches(train_loader)

        with mlflow_ctx:
            if self.enable_mlflow:
                mlflow.log_params(self.config.to_flat_dict())
                mlflow.log_metrics(
                    {k: float(v) for k, v in summary.items()}, step=0
                )

            self.model.train()
            for step in range(start_step, t_cfg.max_steps):
                t0 = time.perf_counter()
                lr = cosine_lr_schedule(
                    step=step,
                    max_steps=t_cfg.max_steps,
                    warmup_steps=t_cfg.warmup_steps,
                    learning_rate=t_cfg.learning_rate,
                    min_lr=t_cfg.min_lr,
                )
                for group in self.optimizer.param_groups:
                    group["lr"] = lr

                self.optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0

                for _ in range(t_cfg.grad_accum_steps):
                    x, y = next(batch_iter)
                    x_dev = x.to(self.device, non_blocking=True)
                    y_dev = y.to(self.device, non_blocking=True)

                    with self._autocast_ctx():
                        _, loss = self.model(x_dev, targets=y_dev)
                        assert loss is not None
                        scaled_loss = loss / float(t_cfg.grad_accum_steps)

                    self.scaler.scale(scaled_loss).backward()
                    accum_loss += float(scaled_loss.item())

                if t_cfg.grad_clip > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), t_cfg.grad_clip
                        ).item()
                    )
                else:
                    grad_norm = 0.0

                self.scaler.step(self.optimizer)
                self.scaler.update()

                elapsed = max(time.perf_counter() - t0, 1e-9)
                tok_per_sec = tokens_per_step / elapsed
                step_num = step + 1

                if step_num % t_cfg.log_interval == 0 or step_num == 1:
                    train_ppl = math.exp(min(accum_loss, 20.0))
                    train_metrics = {
                        "train.loss": accum_loss,
                        "train.perplexity": train_ppl,
                        "train.lr": lr,
                        "train.grad_norm": grad_norm,
                        "perf.tokens_per_sec": tok_per_sec,
                        "perf.step_ms": elapsed * 1000.0,
                    }
                    last_metrics.update(train_metrics)
                    if self.enable_mlflow:
                        mlflow.log_metrics(train_metrics, step=step_num)
                    print(
                        f"[step {step_num:5d}/{t_cfg.max_steps}] "
                        f"loss={accum_loss:.4f} ppl={train_ppl:.2f} "
                        f"lr={lr:.2e} tok/s={tok_per_sec:,.0f}"
                    )

                is_eval_step = (
                    step_num % t_cfg.eval_interval == 0
                    or step_num == t_cfg.max_steps
                )
                if is_eval_step:
                    val_raw = self.evaluate(
                        val_loader, max_batches=t_cfg.eval_steps
                    )
                    val_metrics = {
                        k.replace("/", "."): v for k, v in val_raw.items()
                    }
                    last_metrics.update(val_metrics)
                    if self.enable_mlflow:
                        mlflow.log_metrics(val_metrics, step=step_num)
                    print(
                        f"  -> [eval step {step_num}] "
                        f"val_loss={val_raw['val/loss']:.4f} "
                        f"val_ppl={val_raw['val/perplexity']:.2f} "
                        f"bpt={val_raw['val/bits_per_token']:.3f}"
                    )
                    if val_raw["val/loss"] < best_val_loss:
                        best_val_loss = val_raw["val/loss"]
                        self.save_checkpoint(
                            self.ckpt_dir / "best.pt",
                            step=step_num,
                            val_loss=best_val_loss,
                        )

                if step_num % t_cfg.save_interval == 0 or step_num == t_cfg.max_steps:
                    self.save_checkpoint(
                        self.ckpt_dir / "last.pt",
                        step=step_num,
                        val_loss=best_val_loss,
                    )

        return last_metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or inspect a Causal Transformer LM from a YAML configuration."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML file (e.g. configs/tinystories/mla.yaml).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional path to a .pt checkpoint to resume training from.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional override for train.max_steps.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional override for train.device (cuda, mps, cpu, auto).",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking for quick local debugging.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Instantiate model, print parameter / KV-cache / FLOPs summary, and exit without training.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = ExperimentConfig.from_yaml(args.config)

    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
        cfg.train.warmup_steps = min(cfg.train.warmup_steps, args.max_steps)
    if args.device is not None:
        cfg.train.device = args.device

    trainer = Trainer(cfg, enable_mlflow=not args.no_mlflow)
    summary = trainer.architectural_summary()

    print(f"=== Experiment: {trainer.run_name} ===")
    print(f"  Device / AMP dtype : {trainer.device} / {trainer.amp_dtype}")
    print(f"  Attention variant  : {cfg.model.attention_type.upper()}")
    print(f"  Total parameters   : {int(summary['params.total']):,}")
    print(f"  Non-emb parameters : {int(summary['params.non_embedding']):,}")
    print(f"  Attention params   : {int(summary['params.attention']):,}")
    print(f"  SwiGLU FFN params  : {int(summary['params.ffn']):,}")
    print(
        f"  KV-cache / tok / L : {int(summary['kv_cache.elems_per_token_layer'])} elems "
        f"({summary['kv_cache.mb_b1_fp16']:.2f} MB @ B=1, L={cfg.data.seq_len}, FP16/BF16)"
    )
    print(
        f"  Prefill FLOPs (B=1): {summary['flops.prefill_gflops_b1']:.2f} GFLOPs"
    )
    print(
        f"  Decode Roofline AI : {summary['roofline.decode_ai_flops_per_byte']:.2f} FLOPs/Byte"
    )

    if args.dry_run:
        return

    trainer.train(resume_from=args.resume)


if __name__ == "__main__":
    main()
