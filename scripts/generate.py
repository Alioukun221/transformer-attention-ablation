#!/usr/bin/env python3
"""Autoregressive text generation script using KV-Cache (`StandardLayerCache` or `LatentLayerCache`).

Example:
    uv run python scripts/generate.py \
        --checkpoint checkpoints/tinystories_mla_L512/best.pt \
        --prompt "Once upon a time, a curious mathematician" \
        --max-new-tokens 128 --temperature 0.8 --top-k 40
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from transformer_from_scratch.config import ExperimentConfig
from transformer_from_scratch.data import GPT2Tokenizer
from transformer_from_scratch.model import TransformerLM
from transformer_from_scratch.train import resolve_device_and_dtype


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate text from a trained TransformerLM checkpoint using KV-Cache."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to saved .pt checkpoint.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Input text prompt.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-kv-cache", action="store_true")
    args = parser.parse_args(argv)

    device, _ = resolve_device_and_dtype(args.device, "float32")
    ckpt = torch.load(Path(args.checkpoint), map_location=device, weights_only=False)
    exp_cfg = ExperimentConfig.from_dict(ckpt["config"])

    model = TransformerLM(exp_cfg.model).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = GPT2Tokenizer(exp_cfg.data.tokenizer_name)
    prompt_ids = tokenizer.encode(args.prompt, append_eot=False)
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    output_ids = model.generate(
        prompt_tensor,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tokenizer.eot_token_id,
        use_kv_cache=not args.no_kv_cache,
    )
    elapsed = max(time.perf_counter() - t0, 1e-9)
    gen_tokens = output_ids.size(1) - prompt_tensor.size(1)

    print(tokenizer.decode(output_ids[0].tolist()))
    print(
        f"\n[Generated {gen_tokens} tokens in {elapsed:.2f}s "
        f"({gen_tokens / elapsed:.1f} tok/s) | attention={exp_cfg.model.attention_type.upper()} "
        f"| kv_cache={not args.no_kv_cache}]"
    )


if __name__ == "__main__":
    main()
