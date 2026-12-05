#!/usr/bin/env python3
"""CLI entrypoint to train or inspect (`--dry-run`) a Causal Transformer LM.

Examples:
    # Architectural inspection (no training):
    uv run python scripts/train.py --config configs/fineweb_edu/mla_2048.yaml --dry-run

    # Full TinyStories validation run with MLflow tracking:
    uv run python scripts/train.py --config configs/tinystories/mla.yaml
"""

from transformer_from_scratch.train.trainer import main

if __name__ == "__main__":
    main()
