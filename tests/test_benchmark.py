"""Unit tests for the KV-Cache & FLOPs benchmark suite and plot generator."""

from __future__ import annotations

from pathlib import Path

import pytest

from transformer_from_scratch.benchmark import (
    build_ablation_configs,
    format_markdown_table,
    plot_benchmark_results,
    run_kv_flops_benchmark,
    save_benchmark_csv,
)


def test_benchmark_empirical_matches_theoretical_and_exports(
    tmp_path: Path,
) -> None:
    small_cfgs = build_ablation_configs(
        d_model=128,
        n_layers=2,
        n_heads=8,
        gqa_kv_heads=2,
        d_kv_comp=32,
        d_q_comp=64,
        d_rope=8,
        max_seq_len=512,
        vocab_size=512,
    )
    records = run_kv_flops_benchmark(
        seq_lengths=[64, 128],
        batch_size=4,
        configs=small_cfgs,
        run_empirical=True,
        max_empirical_seq_len=128,
        empirical_batch_size=1,
        device_str="cpu",
    )

    assert len(records) == 8  # 4 variants x 2 lengths
    for rec in records:
        assert rec.empirical_kv_mb is not None
        assert pytest.approx(rec.empirical_kv_mb, rel=1e-6) == rec.theoretical_kv_mb

    by_var = {r.attention_type: r for r in records if r.seq_len == 128}
    # MHA: 2*8*16 = 256, GQA: 2*2*16 = 64 (4x), MLA: 32+8 = 40 (6.4x), MQA: 2*1*16 = 32 (8x)
    assert pytest.approx(by_var["GQA"].compression_ratio_vs_mha) == 4.0
    assert pytest.approx(by_var["MLA"].compression_ratio_vs_mha) == 6.4
    assert pytest.approx(by_var["MQA"].compression_ratio_vs_mha) == 8.0

    csv_path = tmp_path / "bench.csv"
    png_path = tmp_path / "figures" / "bench.png"
    save_benchmark_csv(records, csv_path)
    plot_benchmark_results(records, png_path)

    assert csv_path.is_file() and csv_path.stat().st_size > 100
    assert png_path.is_file() and png_path.stat().st_size > 1000

    md_table = format_markdown_table(records, target_seq_len=128)
    assert "**MLA**" in md_table and "6.40x" in md_table
