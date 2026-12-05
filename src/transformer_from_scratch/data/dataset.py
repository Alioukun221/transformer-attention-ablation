"""Zero-copy `uint16` memory-mapped token datasets for Causal Language Modeling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


class MemmapTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Contiguous zero-copy `np.memmap` dataset over pre-tokenized `uint16` shards.

    Each item returns `(x, y)` of shape `(seq_len,)` (`torch.long`), where
    `y` is shifted by one token relative to `x` for next-token cross-entropy training.
    """

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        stride: int | None = None,
    ) -> None:
        super().__init__()
        self.bin_path = Path(bin_path)
        if not self.bin_path.is_file():
            raise FileNotFoundError(
                f"Token shard not found: {self.bin_path}. "
                "Run `uv run python scripts/prepare_data.py` first."
            )
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}.")

        self.seq_len = seq_len
        self.stride = seq_len if stride is None else stride
        if self.stride <= 0:
            raise ValueError(f"stride must be > 0, got {self.stride}.")

        file_bytes = self.bin_path.stat().st_size
        if file_bytes % 2 != 0:
            raise ValueError(
                f"Corrupted uint16 shard {self.bin_path}: odd byte size {file_bytes}."
            )
        self.num_tokens = file_bytes // 2
        if self.num_tokens < self.seq_len + 1:
            raise ValueError(
                f"Shard {self.bin_path} has only {self.num_tokens} tokens, "
                f"requires at least seq_len + 1 = {self.seq_len + 1}."
            )

        self._num_windows = (self.num_tokens - (self.seq_len + 1)) // self.stride + 1
        self._memmap: np.memmap | None = None

    def _get_memmap(self) -> np.memmap:
        # Lazily opened per worker process so multi-worker DataLoaders do not pickle open descriptors
        if self._memmap is None:
            self._memmap = np.memmap(
                self.bin_path, dtype=np.uint16, mode="r"
            )
        return self._memmap

    def __len__(self) -> int:
        return self._num_windows

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        if idx < 0 or idx >= self._num_windows:
            raise IndexError(f"Index {idx} out of range for {self._num_windows} windows.")
        mmap = self._get_memmap()
        start = idx * self.stride
        chunk = np.asarray(
            mmap[start : start + self.seq_len + 1], dtype=np.int64
        )
        tensor_chunk = torch.from_numpy(chunk)
        return tensor_chunk[:-1], tensor_chunk[1:]


def create_dataloader(
    bin_path: str | Path,
    seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = True,
    seed: int = 42,
) -> DataLoader[tuple[Tensor, Tensor]]:
    """Construct a reproducible PyTorch `DataLoader` backed by `MemmapTokenDataset`."""
    dataset = MemmapTokenDataset(bin_path=bin_path, seq_len=seq_len)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=generator if shuffle else None,
    )
