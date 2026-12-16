"""Paged key-value storage backed by a shared block pool."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from ..config import ModelConfig
from .base_kv_cache import KVCache


BLOCK_SIZE = 16


class PagedKVCache(KVCache):
    """Allocate physical blocks on demand and gather each row's KV history."""

    def __init__(
        self, config: ModelConfig, batch_size: int, max_seq_len: int, device: str | torch.device,
        num_blocks: int, block_size: int = BLOCK_SIZE,
    ):
        super().__init__(config, batch_size, max_seq_len)
        if num_blocks < 1 or block_size < 1:
            raise ValueError("The block count and block size must be positive")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self._storage = torch.zeros(
            (config.n_layers, 2, num_blocks * block_size, config.n_kv_heads, config.head_dim),
            dtype=config.dtype, device=device,
        )
        self._free_blocks = list(reversed(range(num_blocks)))
        self._block_tables: list[list[int]] = [[] for _ in range(batch_size)]
        self._positions: dict[int, torch.Tensor] = {}

    def blocks_for(self, length: int) -> int:
        """Return the number of blocks needed to hold a token prefix."""
        return (length + self.block_size - 1) // self.block_size

    @property
    def free_blocks(self) -> int:
        return len(self._free_blocks)

    def additional_blocks(self, row: int, length: int) -> int:
        """Return the physical blocks a row still needs for this length."""
        return max(0, self.blocks_for(length) - len(self._block_tables[row]))

    @property
    def assigned_tokens(self) -> int:
        """Return the token capacity of the physically assigned blocks."""
        return (self.num_blocks - len(self._free_blocks)) * self.block_size

    def prepare(
        self, rows: Sequence[int], ends: Sequence[int], *, width: int = 0,
    ) -> torch.Tensor | None:
        """Assign new blocks and build physical token indices once per forward."""
        needed = [self.additional_blocks(row, end) for row, end in zip(rows, ends)]
        if sum(needed) > self.free_blocks:
            raise ValueError("Scheduled step exceeds the free KV block capacity")

        positions = []
        for row, end, blocks in zip(rows, ends, needed):
            table = self._block_tables[row]
            table.extend(self._free_blocks.pop() for _ in range(blocks))
            positions.append([
                block * self.block_size + offset for block in table for offset in range(self.block_size)
            ][:end])
        if width:
            selection = torch.tensor(
                [indices + [0] * (width - len(indices)) for indices in positions],
                device=self._storage.device, dtype=torch.long,
            )
            self._positions.update((row, indices[:end]) for row, indices, end in zip(rows, selection, ends))
            return selection
        self._positions.update(
            (row, torch.tensor(indices, device=self._storage.device, dtype=torch.long))
            for row, indices in zip(rows, positions)
        )
        return None

    def truncate(self, row: int, length: int) -> None:
        """Rewind the row and return any blocks beyond its valid prefix."""
        super().truncate(row, length)
        table = self._block_tables[row]
        blocks = self.blocks_for(length)
        self._free_blocks.extend(reversed(table[blocks:]))
        del table[blocks:]
        if row in self._positions:
            self._positions[row] = self._positions[row][:length]

    def reset_row(self, row: int) -> None:
        """Return the row's blocks to the pool."""
        self.truncate(row, 0)
        self._positions.pop(row, None)

    @torch.no_grad()
    def append(self, row: int, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Write new tokens into the physical positions prepared for this step."""
        start, end = self._append_bounds(row, layer, keys, values)
        indices = self._positions[row][start:end]
        self._storage[layer, 0].index_copy_(0, indices, keys.transpose(0, 1))
        self._storage[layer, 1].index_copy_(0, indices, values.transpose(0, 1))
        self._layer_lengths[row][layer] = end

    def get(self, row: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather a row's valid history in logical token order."""
        self._check_row(row)
        self._check_layer(layer)
        end = self._layer_lengths[row][layer]
        history = self._storage[layer]
        if end:
            history = history.index_select(1, self._positions[row][:end])
        else:
            history = history[:, :0]
        keys, values = history.transpose(1, 2).unbind()
        return keys, values

    def get_batch(
        self, layer: int, *, rows: torch.Tensor, history_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the padded physical indices prepared for a batched forward."""
        history = self._storage[layer].index_select(1, rows.flatten())
        keys, values = history.unflatten(1, (-1, history_length)).transpose(2, 3).unbind()
        return keys, values
