#!/usr/bin/env python3
"""Extract completed MLflow runs from `mlflow.db` and plot validation convergence curves.

Automatically adapts as additional variants (MHA, MQA, GQA, MLA) complete training,
exporting `report/tinystories_results.csv` and `report/figures/tinystories_convergence.png`.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "MHA": "#1f77b4",
    "GQA": "#ff7f0e",
    "MLA": "#d62728",
    "MQA": "#2ca02c",
}
MARKERS = {"MHA": "o", "GQA": "s", "MLA": "D", "MQA": "^"}
ORDER = ["MHA", "GQA", "MLA", "MQA"]


def _variant_from_run_name(name: str) -> str:
    lower = name.lower()
    for tag in ("mha", "gqa", "mla", "mqa"):
        if f"_{tag}_" in lower or lower.endswith(f"_{tag}"):
            return tag.upper()
    return name.upper()


def load_finished_runs(
    db_path: Path,
    experiment_name: str = "tinystories-attention-ablation",
) -> dict[str, dict[str, Any]]:
    """Load latest `FINISHED` run per attention variant from the MLflow SQLite store."""
    if not db_path.is_file():
        raise FileNotFoundError(f"MLflow database not found: {db_path}")

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    cur.execute(
        """
        SELECT r.run_uuid, r.name, r.start_time, r.end_time
        FROM runs r
        JOIN experiments e ON r.experiment_id = e.experiment_id
        WHERE e.name = ?
          AND r.status = 'FINISHED'
          AND r.lifecycle_stage = 'active'
        ORDER BY r.start_time ASC
        """,
        (experiment_name,),
    )
    rows = cur.fetchall()

    runs_by_variant: dict[str, dict[str, Any]] = {}
    for run_uuid, run_name, start_ms, end_ms in rows:
        variant = _variant_from_run_name(run_name)

        cur.execute(
            "SELECT key, value FROM latest_metrics WHERE run_uuid = ?",
            (run_uuid,),
        )
        latest = {k: float(v) for k, v in cur.fetchall()}

        cur.execute(
            "SELECT step, value FROM metrics WHERE run_uuid = ? AND key = 'val.loss' ORDER BY step ASC",
            (run_uuid,),
        )
        val_loss_series = [(int(s), float(v)) for s, v in cur.fetchall()]

        cur.execute(
            "SELECT step, value FROM metrics WHERE run_uuid = ? AND key = 'val.perplexity' ORDER BY step ASC",
            (run_uuid,),
        )
        val_ppl_series = [(int(s), float(v)) for s, v in cur.fetchall()]

        cur.execute(
            "SELECT step, value FROM metrics WHERE run_uuid = ? AND key = 'train.loss' ORDER BY step ASC",
            (run_uuid,),
        )
        train_loss_series = [(int(s), float(v)) for s, v in cur.fetchall()]

        duration_min = (float(end_ms - start_ms) / 1000.0) / 60.0 if end_ms and start_ms else 0.0
        runs_by_variant[variant] = {
            "variant": variant,
            "run_name": run_name,
            "run_uuid": run_uuid,
            "duration_min": duration_min,
            "latest": latest,
            "val_loss_series": val_loss_series,
            "val_ppl_series": val_ppl_series,
            "train_loss_series": train_loss_series,
        }

    conn.close()
    return runs_by_variant


def export_summary_csv(
    runs_by_variant: dict[str, dict[str, Any]],
    out_csv: Path,
) -> None:
    """Export final metrics summary table for all completed TinyStories variants."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "total_params",
        "non_embedding_params",
        "attention_params",
        "kv_elems_per_tok_layer",
        "kv_cache_mb_b1_L512",
        "decode_roofline_ai",
        "final_train_loss",
        "final_val_loss",
        "final_val_perplexity",
        "final_val_bpt",
        "tokens_per_sec",
        "duration_min",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for var in ORDER:
            if var not in runs_by_variant:
                continue
            info = runs_by_variant[var]
            m = info["latest"]
            writer.writerow(
                {
                    "variant": var,
                    "total_params": int(m.get("params.total", 0)),
                    "non_embedding_params": int(m.get("params.non_embedding", 0)),
                    "attention_params": int(m.get("params.attention", 0)),
                    "kv_elems_per_tok_layer": int(m.get("kv_cache.elems_per_token_layer", 0)),
                    "kv_cache_mb_b1_L512": round(m.get("kv_cache.mb_b1_fp16", 0.0), 3),
                    "decode_roofline_ai": round(m.get("roofline.decode_ai_flops_per_byte", 0.0), 2),
                    "final_train_loss": round(m.get("train.loss", 0.0), 4),
                    "final_val_loss": round(m.get("val.loss", 0.0), 4),
                    "final_val_perplexity": round(m.get("val.perplexity", 0.0), 3),
                    "final_val_bpt": round(m.get("val.bits_per_token", 0.0), 4),
                    "tokens_per_sec": round(m.get("perf.tokens_per_sec", 0.0), 1),
                    "duration_min": round(info["duration_min"], 1),
                }
            )


def plot_convergence(
    runs_by_variant: dict[str, dict[str, Any]],
    out_png: Path,
) -> None:
    """Generate a 2-panel validation loss & zoomed validation perplexity convergence figure."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=180)

    # Panel 1: Full Validation Cross-Entropy Loss (steps 100..1500) + faint Training Loss
    ax0 = axes[0]
    for var in ORDER:
        if var not in runs_by_variant:
            continue
        info = runs_by_variant[var]
        color = PALETTE.get(var, "#333333")
        marker = MARKERS.get(var, "o")

        t_steps = [s for s, _ in info["train_loss_series"] if s >= 50]
        t_vals = [v for s, v in info["train_loss_series"] if s >= 50]
        if t_steps:
            ax0.plot(t_steps, t_vals, color=color, alpha=0.22, linewidth=1.1)

        v_steps = [s for s, _ in info["val_loss_series"]]
        v_vals = [v for _, v in info["val_loss_series"]]
        final_loss = v_vals[-1] if v_vals else float("nan")
        ax0.plot(
            v_steps,
            v_vals,
            color=color,
            marker=marker,
            markersize=4.5,
            linewidth=2.1,
            label=f"{var} (val loss = {final_loss:.4f})",
        )

    ax0.set_title("TinyStories Validation Cross-Entropy Loss (L=512)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Optimization Steps (16,384 tokens / step)")
    ax0.set_ylabel("Cross-Entropy Loss (nats / token)")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(frameon=True, fontsize=9.5)

    # Panel 2: Zoomed Validation Perplexity Convergence (steps >= 300) to highlight architectural gap
    ax1 = axes[1]
    for var in ORDER:
        if var not in runs_by_variant:
            continue
        info = runs_by_variant[var]
        color = PALETTE.get(var, "#333333")
        marker = MARKERS.get(var, "o")

        z_steps = [s for s, _ in info["val_ppl_series"] if s >= 300]
        z_ppls = [v for s, v in info["val_ppl_series"] if s >= 300]
        if not z_steps:
            z_steps = [s for s, _ in info["val_ppl_series"]]
            z_ppls = [v for _, v in info["val_ppl_series"]]
        final_ppl = z_ppls[-1] if z_ppls else float("nan")
        kv_mb = info["latest"].get("kv_cache.mb_b1_fp16", 0.0)
        ax1.plot(
            z_steps,
            z_ppls,
            color=color,
            marker=marker,
            markersize=4.8,
            linewidth=2.1,
            label=f"{var}: PPL = {final_ppl:.2f} (KV = {kv_mb:.2f} MB)",
        )

    ax1.set_title("Validation Perplexity Convergence (Steps 300–1500)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Optimization Steps")
    ax1.set_ylabel("Validation Perplexity")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=9.5)

    present = ", ".join(v for v in ORDER if v in runs_by_variant)
    fig.suptitle(
        f"Empirical Convergence on TinyStories (Apple M1 Pro MPS, BF16) — Completed: [{present}]",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Plot TinyStories training & validation curves from MLflow SQLite DB."
    )
    parser.add_argument("--db", type=str, default="mlflow.db")
    parser.add_argument(
        "--experiment",
        type=str,
        default="tinystories-attention-ablation",
    )
    parser.add_argument("--out-dir", type=str, default="report")
    args = parser.parse_args(argv)

    runs = load_finished_runs(Path(args.db), experiment_name=args.experiment)
    if not runs:
        raise RuntimeError(
            f"No FINISHED runs found in {args.db} for experiment {args.experiment!r}."
        )

    out_dir = Path(args.out_dir)
    csv_path = out_dir / "tinystories_results.csv"
    png_path = out_dir / "figures" / "tinystories_convergence.png"

    export_summary_csv(runs, csv_path)
    plot_convergence(runs, png_path)

    print(f"Exported {len(runs)} completed run(s): {sorted(runs.keys())}")
    print(f"  CSV    -> {csv_path}")
    print(f"  Figure -> {png_path}")


if __name__ == "__main__":
    main()
