#!/usr/bin/env bash
# Reproducible end-to-end ablation protocol: MHA vs MQA vs GQA vs DeepSeek-V2 MLA
set -euo pipefail

echo "=== Phase 1: Tokenize TinyStories (validation & smoke runs) ==="
uv run python scripts/prepare_data.py \
    --dataset tinystories \
    --out-dir data/tinystories \
    --max-train-tokens 30000000 \
    --max-val-tokens 1500000

echo "=== Phase 2: TinyStories Attention Ablation (L=512, MLflow tracked) ==="
for variant in mha mqa gqa mla; do
    echo ">>> Running TinyStories [${variant}]"
    uv run python scripts/train.py --config "configs/tinystories/${variant}.yaml"
done

echo "=== Phase 3: Tokenize FineWeb-Edu (sample-10BT streaming) ==="
uv run python scripts/prepare_data.py \
    --dataset fineweb-edu \
    --out-dir data/fineweb_edu \
    --max-train-tokens 100000000 \
    --max-val-tokens 4000000

echo "=== Phase 4: FineWeb-Edu Ablation @ L=1024 & Long-Context L=2048 ==="
for cfg in mha_1024 mqa_1024 gqa_1024 mla_1024 gqa_2048 mla_2048; do
    echo ">>> Running FineWeb-Edu [${cfg}]"
    uv run python scripts/train.py --config "configs/fineweb_edu/${cfg}.yaml"
done

echo "=== Done! Inspect experiments with: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db ==="
