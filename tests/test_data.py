"""Offline unit tests for `tiktoken` BPE wrapper, stream shard writer, and `MemmapTokenDataset`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tiktoken
import torch

from transformer_from_scratch.data import (
    GPT2Tokenizer,
    MemmapTokenDataset,
    create_dataloader,
    write_tokenized_stream,
)


def _build_offline_test_encoding() -> tiktoken.Encoding:
    """Construct a real `tiktoken.Encoding` in-memory without network access."""
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    # Add common BPE merges to exercise multi-byte token compression
    mergeable_ranks[b"th"] = 256
    mergeable_ranks[b"the"] = 257
    mergeable_ranks[b"in"] = 258
    mergeable_ranks[b"ing"] = 259
    return tiktoken.Encoding(
        name="offline_gpt2_mock",
        pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[0-9]+| ?[^\s\w]+|\s+""",
        mergeable_ranks=mergeable_ranks,
        special_tokens={"<|endoftext|>": 260},
    )


def test_tokenizer_roundtrip_and_raw_special_token_safety() -> None:
    enc = _build_offline_test_encoding()
    tok = GPT2Tokenizer(encoding_name="offline_gpt2_mock", encoding=enc)

    assert tok.vocab_size == 261
    assert tok.eot_token_id == 260

    # Scraped web text containing literal `<|endoftext|>` must NOT raise ValueError
    scraped_doc = "Attention is all you need <|endoftext|> in modern transformers."
    ids = tok.encode(scraped_doc, append_eot=False)
    assert tok.eot_token_id not in ids
    assert tok.decode(ids) == scraped_doc

    ids_with_eot = tok.encode(scraped_doc, append_eot=True)
    assert ids_with_eot[-1] == tok.eot_token_id
    assert ids_with_eot[:-1] == ids


def test_stream_writer_and_memmap_dataset_causal_shift(tmp_path: Path) -> None:
    enc = _build_offline_test_encoding()
    tok = GPT2Tokenizer(encoding_name="offline_gpt2_mock", encoding=enc)

    docs = [
        f"Document {i}: studying the scaling laws of multi-head latent attention."
        for i in range(60)
    ]
    shard_path = tmp_path / "train.bin"
    written = write_tokenized_stream(
        docs,
        out_bin_path=shard_path,
        tokenizer=tok,
        max_tokens=2500,
        doc_batch_size=16,
    )
    assert written == 2500
    assert shard_path.stat().st_size == 2500 * 2  # uint16 = 2 bytes/token

    # Verify causal next-token alignment at context length L=1024
    ds = MemmapTokenDataset(bin_path=shard_path, seq_len=1024)
    assert len(ds) == 2  # floor((2500 - 1025) / 1024) + 1 == 2

    x0, y0 = ds[0]
    assert x0.shape == (1024,)
    assert y0.shape == (1024,)
    assert x0.dtype == torch.long
    # Target y[t] must equal input x[t+1] everywhere inside the window
    assert torch.equal(x0[1:], y0[:-1])

    # Verify DataLoader batching
    loader = create_dataloader(
        bin_path=shard_path,
        seq_len=512,
        batch_size=2,
        shuffle=True,
        drop_last=True,
    )
    bx, by = next(iter(loader))
    assert bx.shape == (2, 512)
    assert by.shape == (2, 512)
    assert torch.equal(bx[:, 1:], by[:, :-1])


def test_memmap_dataset_long_context_2048_and_bounds(tmp_path: Path) -> None:
    shard_path = tmp_path / "long_ctx.bin"
    synthetic = np.arange(5000, dtype=np.uint16)
    shard_path.write_bytes(synthetic.tobytes())

    ds_2048 = MemmapTokenDataset(bin_path=shard_path, seq_len=2048)
    assert len(ds_2048) == 2
    x, y = ds_2048[1]
    assert x[0].item() == 2048
    assert y[-1].item() == 2048 + 2048

    too_short = tmp_path / "short.bin"
    too_short.write_bytes(np.arange(100, dtype=np.uint16).tobytes())
    with pytest.raises(ValueError, match="requires at least seq_len"):
        MemmapTokenDataset(bin_path=too_short, seq_len=1024)
