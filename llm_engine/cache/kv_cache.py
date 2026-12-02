"""Contiguous key-value storage for one sequence."""
from __future__ import annotations

import torch

from ..config import ModelConfig


class KVCache:
    """Preallocate keys and values for every transformer layer."""

    def __init__(self, config: ModelConfig, max_seq_len: int, device: str | torch.device):
        if not 1 <= max_seq_len <= config.max_position:
            raise ValueError(f"max_seq_len must be between 1 and {config.max_position}")

        self.capacity = max_seq_len
        self._storage = torch.empty(
            (config.n_layers, 2, config.n_kv_heads, max_seq_len, config.head_dim),
            dtype=config.dtype,
            device=device,
        )
        self._layer_lengths = [0] * config.n_layers

    @property
    def num_layers(self) -> int:
        """Return the number of layers in the cache."""
        return len(self._layer_lengths)

    @property
    def length(self) -> int:
        """Return the prefix length populated in every layer."""
        return min(self._layer_lengths)

    def truncate(self, length: int) -> None:
        """Discard cached positions at or after length in every layer."""
        if not 0 <= length <= self.length:
            raise ValueError("Truncation must stay within the populated cache prefix")
        self._layer_lengths[:] = [length] * len(self._layer_lengths)

    @torch.no_grad()
    def append(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Append tensors shaped (kv_heads, tokens, head_dim) to one layer."""
        if not 0 <= layer < len(self._layer_lengths):
            raise IndexError(f"Invalid cache layer: {layer}")

        kv_heads, _, head_dim = self._storage.shape[2:]
        if keys.ndim != 3 or (keys.shape[0], keys.shape[2]) != (kv_heads, head_dim):
            raise ValueError(f"Keys must have shape ({kv_heads}, tokens, {head_dim})")
        if values.shape != keys.shape:
            raise ValueError("Keys and values must have the same shape")

        start = self._layer_lengths[layer]
        end = start + keys.shape[1]
        if end > self.capacity:
            raise ValueError(f"Cache write ends at {end}, beyond capacity {self.capacity}")

        self._storage[layer, 0, :, start:end].copy_(keys)
        self._storage[layer, 1, :, start:end].copy_(values)
        self._layer_lengths[layer] = end

    def get(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return views of the populated keys and values for one layer."""
        if not 0 <= layer < len(self._layer_lengths):
            raise IndexError(f"Invalid cache layer: {layer}")

        end = self._layer_lengths[layer]
        return self._storage[layer, 0, :, :end], self._storage[layer, 1, :, :end]
