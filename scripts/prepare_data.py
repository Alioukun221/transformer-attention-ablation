#!/usr/bin/env python3
"""CLI entrypoint to stream and tokenize TinyStories or FineWeb-Edu into memmap shards.

Examples:
    # Fast validation corpus (TinyStories, 30M train tokens / 1M val tokens):
    uv run python scripts/prepare_data.py --dataset tinystories --max-train-tokens 30000000 --max-val-tokens 1000000

    # Long-context research corpus (FineWeb-Edu sample-10BT, 100M train tokens / 4M val tokens):
    uv run python scripts/prepare_data.py --dataset fineweb-edu --max-train-tokens 100000000 --max-val-tokens 4000000
"""

from transformer_from_scratch.data.prepare import main

if __name__ == "__main__":
    main()
