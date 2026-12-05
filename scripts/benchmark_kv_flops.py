#!/usr/bin/env python3
"""CLI entrypoint to benchmark KV-Cache memory & FLOPs across MHA, MQA, GQA, and MLA.

Example:
    uv run python scripts/benchmark_kv_flops.py --out-dir report --batch-size 8
"""

from transformer_from_scratch.benchmark.kv_flops_bench import main

if __name__ == "__main__":
    main()
