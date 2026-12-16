"""Contiguous key-value storage for batched requests."""
from __future__ import annotations

import torch

from ..config import ModelConfig
from .base_kv_cache import KVCache


class BatchedKVCache(KVCache):
    """Store keys and values for all sequences in one contiguous buffer."""

    def __init__(
        self, config: ModelConfig, batch_size: int, max_seq_len: int, device: str | torch.device,
    ):
        super().__init__(config, batch_size, max_seq_len)
        self._storage = torch.zeros(
            (batch_size, config.n_layers, 2, config.n_kv_heads, max_seq_len, config.head_dim),
            dtype=config.dtype, device=device,
        )

    def reset_row(self, row: int) -> None:
        """Clear a row's written KV state before assigning it to a new request."""
        self._check_row(row)
        end = max(self._layer_lengths[row])
        self._storage[row, ..., :end, :].zero_()
        self._layer_lengths[row] = [0] * self.num_layers

    @torch.no_grad()
    def append(self, row: int, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Append tensors shaped (kv_heads, tokens, head_dim) to one layer."""
        start, end = self._append_bounds(row, layer, keys, values)
        self._storage[row, layer, 0, :, start:end].copy_(keys)
        self._storage[row, layer, 1, :, start:end].copy_(values)
        self._layer_lengths[row][layer] = end

    def get(self, row: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return views of the populated keys and values for one layer."""
        self._check_row(row)
        self._check_layer(layer)

        end = self._layer_lengths[row][layer]
        return self._storage[row, layer, 0, :, :end], self._storage[row, layer, 1, :, :end]

    def get_batch(
        self, layer: int, *,
        rows: slice | torch.Tensor = slice(None), history_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Read the selected rows up to the requested history length."""
        self._check_layer(layer)
        if history_length is None:
            history_length = max(lengths[layer] for lengths in self._layer_lengths)
        return (
            self._storage[rows, layer, 0, :, :history_length],
            self._storage[rows, layer, 1, :, :history_length],
        )
