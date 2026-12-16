"""Shared bookkeeping for key-value caches."""
from __future__ import annotations

import torch

from ..config import ModelConfig


class KVCache:
    """Track each row's populated token positions across layers."""

    def __init__(self, config: ModelConfig, batch_size: int, max_seq_len: int):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not 1 <= max_seq_len <= config.max_position:
            raise ValueError(f"max_seq_len must be between 1 and {config.max_position}")

        self.capacity = max_seq_len
        self.batch_size = batch_size
        self.num_layers = config.n_layers
        self._kv_shape = (config.n_kv_heads, config.head_dim)
        self._storage: torch.Tensor
        self._layer_lengths = [[0] * config.n_layers for _ in range(batch_size)]

    @property
    def size_bytes(self) -> int:
        """Return the bytes allocated for key and value storage."""
        return self._storage.numel() * self._storage.element_size()

    def _check_layer(self, layer: int) -> None:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"Invalid cache layer: {layer}")

    @property
    def lengths(self) -> tuple[int, ...]:
        """Return the prefix length populated in every layer of each row."""
        return tuple(min(layer_lengths) for layer_lengths in self._layer_lengths)

    def truncate(self, row: int, length: int) -> None:
        """Discard cached positions at or after length for one row."""
        self._check_row(row)
        if not 0 <= length <= min(self._layer_lengths[row]):
            raise ValueError("Truncation must stay within the populated cache prefix")
        self._layer_lengths[row] = [length] * self.num_layers

    def _check_row(self, row: int) -> None:
        if not 0 <= row < self.batch_size:
            raise IndexError(f"Invalid cache row: {row}")

    def _append_bounds(
        self, row: int, layer: int, keys: torch.Tensor, values: torch.Tensor,
    ) -> tuple[int, int]:
        self._check_row(row)
        self._check_layer(layer)

        kv_heads, head_dim = self._kv_shape
        if keys.ndim != 3 or (keys.shape[0], keys.shape[2]) != (kv_heads, head_dim):
            raise ValueError(f"Keys must have shape ({kv_heads}, tokens, {head_dim})")
        if values.shape != keys.shape:
            raise ValueError("Keys and values must have the same shape")

        start = self._layer_lengths[row][layer]
        end = start + keys.shape[1]
        if end > self.capacity:
            raise ValueError(f"Cache write ends at {end}, beyond capacity {self.capacity}")
        return start, end

    def aligned_lengths(self) -> tuple[int, ...]:
        """Return row lengths at a forward boundary, where every layer must agree."""
        lengths = self.lengths
        if any(
            max(layer_lengths) != length
            for layer_lengths, length in zip(self._layer_lengths, lengths)
        ):
            raise ValueError("All cache layers in each row must start at the same position")
        return lengths
