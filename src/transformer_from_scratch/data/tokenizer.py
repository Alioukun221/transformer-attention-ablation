"""GPT-2 BPE Tokenizer wrapper built on `tiktoken`.

Uses `encode_ordinary` / `encode_ordinary_batch` so raw `<|endoftext|>` literals
appearing inside scraped web corpora (e.g. FineWeb-Edu) are tokenized cleanly as text
rather than raising special-token exceptions, while appending the true EOT token ID
explicitly between documents.
"""

from __future__ import annotations

from collections.abc import Sequence

import tiktoken


class GPT2Tokenizer:
    """Thin, deterministic wrapper around `tiktoken` BPE encodings."""

    def __init__(
        self,
        encoding_name: str = "gpt2",
        encoding: tiktoken.Encoding | None = None,
    ) -> None:
        self.encoding_name = encoding_name
        self._enc = (
            encoding
            if encoding is not None
            else tiktoken.get_encoding(encoding_name)
        )

    @property
    def vocab_size(self) -> int:
        """Exact BPE vocabulary size (50,257 for `gpt2`)."""
        return int(self._enc.n_vocab)

    @property
    def eot_token_id(self) -> int:
        """End-of-text document separator token ID (50,256 for `gpt2`)."""
        return int(self._enc.eot_token)

    def encode(self, text: str, append_eot: bool = False) -> list[int]:
        """Encode a single document string into BPE token IDs."""
        ids = self._enc.encode_ordinary(text)
        if append_eot:
            ids.append(self.eot_token_id)
        return ids

    def encode_batch(
        self,
        texts: list[str],
        append_eot: bool = True,
        num_threads: int = 4,
    ) -> list[list[int]]:
        """Multithreaded Rust-backed batch BPE encoding across documents."""
        encoded = self._enc.encode_ordinary_batch(texts, num_threads=num_threads)
        if append_eot:
            eot = self.eot_token_id
            for doc_ids in encoded:
                doc_ids.append(eot)
        return encoded

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode a sequence of BPE token IDs back to UTF-8 text."""
        return self._enc.decode(list(token_ids))
