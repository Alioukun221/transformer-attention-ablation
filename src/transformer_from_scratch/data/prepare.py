"""Streaming dataset tokenization pipeline for TinyStories and FineWeb-Edu.

Writes compact `uint16` memory-mapped binary files (`train.bin`, `val.bin`) and a
reproducibility manifest (`meta.json`) with bounded O(1) RAM usage.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from transformer_from_scratch.data.tokenizer import GPT2Tokenizer


def write_tokenized_stream(
    texts: Iterable[str],
    out_bin_path: Path,
    tokenizer: GPT2Tokenizer,
    max_tokens: int | None = None,
    doc_batch_size: int = 512,
    desc: str = "Tokenizing",
) -> int:
    """Stream-tokenize an iterable of text documents directly into a `uint16` `.bin` shard.

    Args:
        texts: Iterable yielding raw document strings.
        out_bin_path: Destination `.bin` path.
        tokenizer: `GPT2Tokenizer` instance (`vocab_size <= 65535`).
        max_tokens: Optional cap on total tokens written (stops streaming immediately when reached).
        doc_batch_size: Number of documents encoded per multithreaded Rust BPE batch.
        desc: Progress bar description.

    Returns:
        Exact number of `uint16` tokens written to `out_bin_path`.
    """
    if tokenizer.vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) exceeds uint16 capacity (65536)."
        )

    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    total_written = 0
    doc_buffer: list[str] = []

    pbar = tqdm(total=max_tokens, unit="tok", desc=desc)
    with out_bin_path.open("wb") as fh:
        for text in texts:
            if not text:
                continue
            doc_buffer.append(text)
            if len(doc_buffer) >= doc_batch_size:
                written = _flush_doc_buffer(
                    doc_buffer, fh, tokenizer, max_tokens, total_written
                )
                doc_buffer.clear()
                total_written += written
                pbar.update(written)
                if max_tokens is not None and total_written >= max_tokens:
                    break

        if doc_buffer and (max_tokens is None or total_written < max_tokens):
            written = _flush_doc_buffer(
                doc_buffer, fh, tokenizer, max_tokens, total_written
            )
            doc_buffer.clear()
            total_written += written
            pbar.update(written)

    pbar.close()
    return total_written


def _flush_doc_buffer(
    doc_buffer: list[str],
    fh: Any,
    tokenizer: GPT2Tokenizer,
    max_tokens: int | None,
    already_written: int,
) -> int:
    encoded_docs = tokenizer.encode_batch(doc_buffer, append_eot=True)
    flat_ids = [tok for doc in encoded_docs for tok in doc]
    if max_tokens is not None:
        remaining = max_tokens - already_written
        if remaining <= 0:
            return 0
        flat_ids = flat_ids[:remaining]
    if not flat_ids:
        return 0
    arr = np.asarray(flat_ids, dtype=np.uint16)
    fh.write(arr.tobytes())
    return int(arr.size)


def prepare_tinystories(
    out_dir: str | Path = "data/tinystories",
    max_train_tokens: int | None = 50_000_000,
    max_val_tokens: int | None = 2_000_000,
    tokenizer: GPT2Tokenizer | None = None,
) -> dict[str, Any]:
    """Download (streaming) and tokenize `roneneldan/TinyStories` into `train.bin` and `val.bin`."""
    from datasets import load_dataset

    tok = tokenizer if tokenizer is not None else GPT2Tokenizer("gpt2")
    out_path = Path(out_dir)

    train_ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    val_ds = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)

    train_tokens = write_tokenized_stream(
        (row["text"] for row in train_ds),
        out_bin_path=out_path / "train.bin",
        tokenizer=tok,
        max_tokens=max_train_tokens,
        desc="TinyStories [train]",
    )
    val_tokens = write_tokenized_stream(
        (row["text"] for row in val_ds),
        out_bin_path=out_path / "val.bin",
        tokenizer=tok,
        max_tokens=max_val_tokens,
        desc="TinyStories [val]",
    )

    meta = {
        "dataset_name": "tinystories",
        "hf_repo": "roneneldan/TinyStories",
        "tokenizer_name": tok.encoding_name,
        "vocab_size": tok.vocab_size,
        "eot_token_id": tok.eot_token_id,
        "dtype": "uint16",
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }
    _write_meta(out_path / "meta.json", meta)
    return meta


def prepare_fineweb_edu(
    out_dir: str | Path = "data/fineweb_edu",
    subset: str = "sample-10BT",
    max_train_tokens: int = 100_000_000,
    max_val_tokens: int = 4_000_000,
    tokenizer: GPT2Tokenizer | None = None,
) -> dict[str, Any]:
    """Stream and tokenize `HuggingFaceFW/fineweb-edu` (`sample-10BT`) without full parquet download.

    Carves out the first `max_val_tokens` tokens from the deterministic stream into `val.bin`
    and the subsequent `max_train_tokens` tokens into `train.bin` to guarantee zero document overlap.
    """
    from datasets import load_dataset

    tok = tokenizer if tokenizer is not None else GPT2Tokenizer("gpt2")
    out_path = Path(out_dir)

    stream = iter(
        load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name=subset,
            split="train",
            streaming=True,
        )
    )

    val_tokens = write_tokenized_stream(
        (row["text"] for row in stream),
        out_bin_path=out_path / "val.bin",
        tokenizer=tok,
        max_tokens=max_val_tokens,
        desc=f"FineWeb-Edu ({subset}) [val]",
    )
    # `stream` iterator continues immediately after the validation documents, ensuring strict disjointness
    train_tokens = write_tokenized_stream(
        (row["text"] for row in stream),
        out_bin_path=out_path / "train.bin",
        tokenizer=tok,
        max_tokens=max_train_tokens,
        desc=f"FineWeb-Edu ({subset}) [train]",
    )

    meta = {
        "dataset_name": "fineweb-edu",
        "hf_repo": "HuggingFaceFW/fineweb-edu",
        "subset": subset,
        "tokenizer_name": tok.encoding_name,
        "vocab_size": tok.vocab_size,
        "eot_token_id": tok.eot_token_id,
        "dtype": "uint16",
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }
    _write_meta(out_path / "meta.json", meta)
    return meta


def _write_meta(meta_path: Path, meta: dict[str, Any]) -> None:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tokenize TinyStories or FineWeb-Edu into uint16 memmap shards using GPT-2 tiktoken."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["tinystories", "fineweb-edu"],
        required=True,
        help="Target corpus to stream and tokenize.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Destination folder (defaults to data/tinystories or data/fineweb_edu).",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default="sample-10BT",
        help="HuggingFace subset for FineWeb-Edu (default: sample-10BT).",
    )
    parser.add_argument(
        "--max-train-tokens",
        type=int,
        default=100_000_000,
        help="Maximum training tokens to write (0 for full split on TinyStories).",
    )
    parser.add_argument(
        "--max-val-tokens",
        type=int,
        default=4_000_000,
        help="Maximum validation tokens to write.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train_cap = None if args.max_train_tokens <= 0 else args.max_train_tokens
    val_cap = None if args.max_val_tokens <= 0 else args.max_val_tokens

    if args.dataset == "tinystories":
        target_dir = args.out_dir or "data/tinystories"
        meta = prepare_tinystories(
            out_dir=target_dir,
            max_train_tokens=train_cap,
            max_val_tokens=val_cap,
        )
    else:
        if train_cap is None or val_cap is None:
            raise ValueError(
                "FineWeb-Edu streaming requires positive --max-train-tokens and --max-val-tokens."
            )
        target_dir = args.out_dir or "data/fineweb_edu"
        meta = prepare_fineweb_edu(
            out_dir=target_dir,
            subset=args.subset,
            max_train_tokens=train_cap,
            max_val_tokens=val_cap,
        )

    print(f"Prepared {meta['dataset_name']} in {target_dir}:")
    print(f"  train_tokens = {meta['train_tokens']:,}")
    print(f"  val_tokens   = {meta['val_tokens']:,}")


if __name__ == "__main__":
    main()
