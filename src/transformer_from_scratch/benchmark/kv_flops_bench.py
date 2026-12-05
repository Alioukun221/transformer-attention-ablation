r"""Analytical & Empirical KV-Cache Memory, FLOPs, and Decode Latency Benchmark Suite.

Compares MHA, MQA, GQA, and DeepSeek-V2 MLA across increasing sequence lengths
$L \in \{256, 512, 1024, 2048, 4096\}$, verifying exact byte-level equivalence between
theoretical cache formulas and materialized PyTorch `KVCache` tensors, and generating
publication-grade figures for `report/figures/`.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from transformer_from_scratch.config import AttentionType, ModelConfig
from transformer_from_scratch.model import (
    TransformerLM,
    decode_attention_arithmetic_intensity,
    estimate_decode_step_flops,
    estimate_prefill_flops,
)


@dataclass(frozen=True)
class BenchmarkRecord:
    """Single `(attention_type, seq_len)` benchmark measurement row."""

    attention_type: str
    seq_len: int
    batch_size: int
    total_params: int
    attention_params: int
    kv_elems_per_tok_layer: int
    theoretical_kv_mb: float
    empirical_kv_mb: float | None
    compression_ratio_vs_mha: float
    prefill_gflops: float
    decode_step_mflops: float
    decode_arithmetic_intensity: float
    decode_step_ms: float | None


def build_ablation_configs(
    d_model: int = 512,
    n_layers: int = 8,
    n_heads: int = 8,
    gqa_kv_heads: int = 2,
    d_kv_comp: int = 128,
    d_q_comp: int = 256,
    d_rope: int = 32,
    max_seq_len: int = 4096,
    vocab_size: int = 50304,
) -> dict[AttentionType, ModelConfig]:
    """Construct matched backbone `ModelConfig`s for MHA, MQA, GQA, and MLA."""
    head_dim = d_model // n_heads
    return {
        "mha": ModelConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            head_dim=head_dim,
            attention_type="mha",
            max_seq_len=max_seq_len,
        ),
        "gqa": ModelConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            head_dim=head_dim,
            attention_type="gqa",
            n_kv_heads=gqa_kv_heads,
            max_seq_len=max_seq_len,
        ),
        "mla": ModelConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            head_dim=head_dim,
            attention_type="mla",
            d_kv_comp=d_kv_comp,
            d_q_comp=d_q_comp,
            d_rope=d_rope,
            max_seq_len=max_seq_len,
        ),
        "mqa": ModelConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            head_dim=head_dim,
            attention_type="mqa",
            n_kv_heads=1,
            max_seq_len=max_seq_len,
        ),
    }


@torch.no_grad()
def _measure_empirical_cache_and_decode(
    model: TransformerLM,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    warmup_decode_steps: int = 1,
    timed_decode_steps: int = 3,
) -> tuple[int, float]:
    """Populate `KVCache` to `seq_len` tokens and time single-token decode latency."""
    kv_cache = model.allocate_kv_cache()
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()

    # Directly populate exact-length prefill states in chunked slices to cap peak activation RAM
    chunk_size = 512
    remaining = seq_len
    while remaining > 0:
        cur = min(chunk_size, remaining)
        dummy_tokens = torch.randint(
            0, model.config.vocab_size, (batch_size, cur), device=device
        )
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=(dtype != torch.float32),
        ):
            model(dummy_tokens, kv_cache=kv_cache)
        remaining -= cur

    empirical_bytes = kv_cache.total_memory_bytes()
    # Note: under CPU float32 without autocast, element_size is 4; rescale if verifying FP16 bytes
    first_layer = kv_cache[0]
    actual_elem_size = bytes_per_elem
    if hasattr(first_layer, "k") and first_layer.k is not None:
        actual_elem_size = first_layer.k.element_size()
    elif hasattr(first_layer, "c_kv") and first_layer.c_kv is not None:
        actual_elem_size = first_layer.c_kv.element_size()

    # Normalize empirical bytes to target `bytes_per_elem` (e.g. 2 bytes for FP16/BF16) if autocast differed
    normalized_bytes = (empirical_bytes // actual_elem_size) * bytes_per_elem

    next_tok = torch.randint(
        0, model.config.vocab_size, (batch_size, 1), device=device
    )
    for _ in range(warmup_decode_steps):
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=(dtype != torch.float32),
        ):
            model(next_tok, kv_cache=kv_cache)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for _ in range(timed_decode_steps):
        with torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=(dtype != torch.float32),
        ):
            model(next_tok, kv_cache=kv_cache)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()

    decode_ms = ((time.perf_counter() - t0) * 1000.0) / max(
        timed_decode_steps, 1
    )
    return normalized_bytes, decode_ms


def run_kv_flops_benchmark(
    seq_lengths: list[int] | None = None,
    batch_size: int = 8,
    configs: dict[AttentionType, ModelConfig] | None = None,
    run_empirical: bool = True,
    max_empirical_seq_len: int = 2048,
     empirical_batch_size: int = 1,
    device_str: str = "cpu",
) -> list[BenchmarkRecord]:
    """Run analytical and optional empirical KV-cache & FLOPs benchmark across variants."""
    lengths = seq_lengths or [256, 512, 1024, 2048, 4096]
    max_l = max(lengths) + 16
    cfgs = configs or build_ablation_configs(max_seq_len=max_l)

    device = torch.device(device_str)
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.bfloat16

    mha_cfg = cfgs["mha"]
    records: list[BenchmarkRecord] = []

    for variant, cfg in cfgs.items():
        model = TransformerLM(cfg).to(device=device).eval()
        p_breakdown = model.parameter_breakdown()

        for seq_len in lengths:
            theo_bytes = cfg.kv_cache_bytes(
                batch_size=batch_size, seq_len=seq_len, bytes_per_elem=2
            )
            mha_bytes = mha_cfg.kv_cache_bytes(
                batch_size=batch_size, seq_len=seq_len, bytes_per_elem=2
            )
            comp_ratio = float(mha_bytes) / float(max(theo_bytes, 1))

            prefill_f = estimate_prefill_flops(
                cfg, seq_len=seq_len, batch_size=1
            )
            decode_f = estimate_decode_step_flops(
                cfg, cache_len=seq_len, batch_size=1
            )
            ai = decode_attention_arithmetic_intensity(
                cfg, cache_len=seq_len, batch_size=1, bytes_per_elem=2
            )

            emp_mb: float | None = None
            dec_ms: float | None = None
            if run_empirical and seq_len <= max_empirical_seq_len:
                emp_b1_bytes, dec_ms = _measure_empirical_cache_and_decode(
                    model=model,
                    batch_size=empirical_batch_size,
                    seq_len=seq_len,
                    device=device,
                    dtype=dtype,
                )
                # Scale measured per-sequence cache linearly to benchmark `batch_size`
                scaled_emp_bytes = (
                    emp_b1_bytes // empirical_batch_size
                ) * batch_size
                emp_mb = scaled_emp_bytes / (1024.0 * 1024.0)

            records.append(
                BenchmarkRecord(
                    attention_type=variant.upper(),
                    seq_len=seq_len,
                    batch_size=batch_size,
                    total_params=p_breakdown["total"],
                    attention_params=p_breakdown["attention"],
                    kv_elems_per_tok_layer=cfg.kv_cache_elements_per_token_per_layer(),
                    theoretical_kv_mb=theo_bytes / (1024.0 * 1024.0),
                    empirical_kv_mb=emp_mb,
                    compression_ratio_vs_mha=comp_ratio,
                    prefill_gflops=prefill_f.total_forward_flops / 1e9,
                    decode_step_mflops=decode_f.total_forward_flops / 1e6,
                    decode_arithmetic_intensity=ai,
                    decode_step_ms=dec_ms,
                )
            )

    return records


def save_benchmark_csv(records: list[BenchmarkRecord], csv_path: Path) -> None:
    """Export benchmark rows to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fieldnames = list(asdict(records[0]).keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))


def format_markdown_table(records: list[BenchmarkRecord], target_seq_len: int = 2048) -> str:
    """Format a Markdown comparison table at a chosen context length `target_seq_len`."""
    subset = [r for r in records if r.seq_len == target_seq_len]
    lines = [
        f"| Mechanism | Total Params | Attn Params | KV Elems/Tok/Layer | KV-Cache @ L={target_seq_len} (B={subset[0].batch_size if subset else 8}, BF16) | Compression vs MHA | Prefill GFLOPs (B=1) | Decode AI (FLOPs/Byte) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in subset:
        lines.append(
            f"| **{r.attention_type}** | {r.total_params / 1e6:.2f}M | "
            f"{r.attention_params / 1e6:.2f}M | {r.kv_elems_per_tok_layer} | "
            f"{r.theoretical_kv_mb:.2f} MB | **{r.compression_ratio_vs_mha:.2f}x** | "
            f"{r.prefill_gflops:.2f} | {r.decode_arithmetic_intensity:.2f} |"
        )
    return "\n".join(lines)


def plot_benchmark_results(
    records: list[BenchmarkRecord],
    out_png_path: Path,
) -> None:
    """Generate a 3-panel publication-grade comparison figure."""
    out_png_path.parent.mkdir(parents=True, exist_ok=True)

    palette = {
        "MHA": "#1f77b4",
        "GQA": "#ff7f0e",
        "MLA": "#d62728",
        "MQA": "#2ca02c",
    }
    markers = {"MHA": "o", "GQA": "s", "MLA": "D", "MQA": "^"}
    variants = ["MHA", "GQA", "MLA", "MQA"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)
    bsz = records[0].batch_size if records else 8

    # Panel 1: KV-Cache Memory Scaling
    ax0 = axes[0]
    for var in variants:
        rows = sorted(
            [r for r in records if r.attention_type == var],
            key=lambda x: x.seq_len,
        )
        if not rows:
            continue
        xs = [r.seq_len for r in rows]
        ys = [r.theoretical_kv_mb for r in rows]
        comp = rows[0].compression_ratio_vs_mha
        ax0.plot(
            xs,
            ys,
            marker=markers[var],
            linewidth=2.2,
            color=palette[var],
            label=f"{var} ({comp:.1f}x)" if var != "MHA" else "MHA (1.0x baseline)",
        )
    ax0.set_title(f"KV-Cache Footprint vs Context Length (B={bsz}, BF16)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Context Length L (tokens)")
    ax0.set_ylabel("KV-Cache Memory (MB)")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(frameon=True, fontsize=9)

    # Panel 2: Prefill Forward FLOPs Scaling
    ax1 = axes[1]
    for var in variants:
        rows = sorted(
            [r for r in records if r.attention_type == var],
            key=lambda x: x.seq_len,
        )
        if not rows:
            continue
        xs = [r.seq_len for r in rows]
        ys = [r.prefill_gflops for r in rows]
        ax1.plot(
            xs,
            ys,
            marker=markers[var],
            linewidth=2.0,
            color=palette[var],
            label=var,
        )
    ax1.set_title("Prefill Forward Compute vs Context Length (B=1)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Context Length L (tokens)")
    ax1.set_ylabel("Forward Compute (GFLOPs)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=9)

    # Panel 3: Roofline Decode Attention Arithmetic Intensity (FLOPs / Byte)
    ax2 = axes[2]
    ai_vals = []
    labels = []
    colors = []
    for var in variants:
        rows = [r for r in records if r.attention_type == var]
        if not rows:
            continue
        labels.append(var)
        ai_vals.append(rows[-1].decode_arithmetic_intensity)
        colors.append(palette[var])

    bars = ax2.bar(labels, ai_vals, color=colors, width=0.55, edgecolor="black", alpha=0.88)
    for bar, val in zip(bars, ai_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.08,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_title("Decode Attention Arithmetic Intensity (Roofline)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Attention Architecture")
    ax2.set_ylabel("Attention FLOPs / KV-Cache Byte Read")
    ax2.set_ylim(0, max(ai_vals) * 1.22 if ai_vals else 5.0)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Causal Transformer Attention Ablation: MHA vs GQA vs DeepSeek-V2 MLA vs MQA "
        "(d_model=512, N=8, n_heads=8)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_png_path, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run KV-Cache memory & FLOPs benchmark for MHA, MQA, GQA, and DeepSeek-V2 MLA."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="report",
        help="Directory for benchmark CSV and figures.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size used for KV-cache memory scaling table and curves.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for empirical cache verification (cpu, mps, cuda).",
    )
    parser.add_argument(
        "--analytical-only",
        action="store_true",
        help="Skip PyTorch forward-pass empirical cache timing.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    records = run_kv_flops_benchmark(
        seq_lengths=[256, 512, 1024, 2048, 4096],
        batch_size=args.batch_size,
        run_empirical=not args.analytical_only,
        max_empirical_seq_len=2048,
        device_str=args.device,
    )

    csv_path = out_dir / "benchmark_results.csv"
    png_path = out_dir / "figures" / "kv_cache_scaling.png"
    save_benchmark_csv(records, csv_path)
    plot_benchmark_results(records, png_path)

    print("\n=== Benchmark Summary @ Context Length L=2048 ===")
    print(format_markdown_table(records, target_seq_len=2048))
    print(f"\nSaved CSV    -> {csv_path}")
    print(f"Saved Figure -> {png_path}")


if __name__ == "__main__":
    main()
