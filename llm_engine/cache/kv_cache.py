"""Contiguous key-value storage for single sequences and batches."""
from __future__ import annotations

import torch

from ..config import ModelConfig


class BatchedKVCache:
    """Store keys and values for all sequences in one contiguous buffer."""

    def __init__(
        self, config: ModelConfig, batch_size: int, max_seq_len: int, device: str | torch.device
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not 1 <= max_seq_len <= config.max_position:
            raise ValueError(f"max_seq_len must be between 1 and {config.max_position}")

        self.capacity = max_seq_len
        self._storage = torch.zeros(
            (batch_size, config.n_layers, 2, config.n_kv_heads, max_seq_len, config.head_dim),
            dtype=config.dtype,
            device=device,
        )
        self._layer_lengths = [[0] * config.n_layers for _ in range(batch_size)]

    @property
    def batch_size(self) -> int:
        """Return the number of rows in the cache."""
        return self._storage.shape[0]

    @property
    def num_layers(self) -> int:
        """Return the number of layers in the cache."""
        return self._storage.shape[1]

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

    def reset_row(self, row: int) -> None:
        """Clear a row's written KV state before assigning it to a new request."""
        self._check_row(row)
        end = max(self._layer_lengths[row])
        self._storage[row, ..., :end, :].zero_()
        self._layer_lengths[row] = [0] * self.num_layers

    def _check_row(self, row: int) -> None:
        if not 0 <= row < self.batch_size:
            raise IndexError(f"Invalid cache row: {row}")

    @torch.no_grad()
    def append(self, row: int, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Append tensors shaped (kv_heads, tokens, head_dim) to one layer."""
        self._check_row(row)
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"Invalid cache layer: {layer}")

        kv_heads, _, head_dim = self._storage.shape[3:]
        if keys.ndim != 3 or (keys.shape[0], keys.shape[2]) != (kv_heads, head_dim):
            raise ValueError(f"Keys must have shape ({kv_heads}, tokens, {head_dim})")
        if values.shape != keys.shape:
            raise ValueError("Keys and values must have the same shape")

        start = self._layer_lengths[row][layer]
        end = start + keys.shape[1]
        if end > self.capacity:
            raise ValueError(f"Cache write ends at {end}, beyond capacity {self.capacity}")

        self._storage[row, layer, 0, :, start:end].copy_(keys)
        self._storage[row, layer, 1, :, start:end].copy_(values)
        self._layer_lengths[row][layer] = end

    def get(self, row: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return views of the populated keys and values for one layer."""
        self._check_row(row)
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"Invalid cache layer: {layer}")

        end = self._layer_lengths[row][layer]
        return self._storage[row, layer, 0, :, :end], self._storage[row, layer, 1, :, :end]

    def get_batch(
        self, layer: int, *,
        rows: slice | torch.Tensor = slice(None), history_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return views through the longest selected row."""
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"Invalid cache layer: {layer}")
        if history_length is None:
            history_length = max(lengths[layer] for lengths in self._layer_lengths)
        return (
            self._storage[rows, layer, 0, :, :history_length],
            self._storage[rows, layer, 1, :, :history_length],
        )

    def aligned_lengths(self) -> tuple[int, ...]:
        """Return row lengths at a forward boundary, where every layer must agree."""
        lengths = self.lengths
        if any(
            max(layer_lengths) != length
            for layer_lengths, length in zip(self._layer_lengths, lengths)
        ):
            raise ValueError("All cache layers in each row must start at the same position")
        return lengths
