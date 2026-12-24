"""Paged key-value storage backed by a shared block pool."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

import torch

from ..config import ModelConfig
from .base_kv_cache import KVCache


BLOCK_SIZE = 16


class PagedKVCache(KVCache):
    """Allocate physical blocks on demand and gather each row's KV history."""

    def __init__(
        self, config: ModelConfig, batch_size: int, max_seq_len: int, device: str | torch.device,
        num_blocks: int, block_size: int = BLOCK_SIZE, *, prefix_caching: bool = False,
    ):
        super().__init__(config, batch_size, max_seq_len)
        if num_blocks < 1 or block_size < 1:
            raise ValueError("The block count and block size must be positive")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.prefix_caching = prefix_caching
        self._storage = torch.zeros(
            (config.n_layers, 2, num_blocks * block_size, config.n_kv_heads, config.head_dim),
            dtype=config.dtype, device=device,
        )
        self._free_blocks = list(reversed(range(num_blocks)))
        self._block_tables: list[list[int]] = [[] for _ in range(batch_size)]
        self._positions: dict[int, torch.Tensor] = {}
        self._block_users = [0] * num_blocks
        self._prefix_blocks: dict[tuple[int, ...], int] = {}
        self._block_prefixes: dict[int, tuple[int, ...]] = {}
        self._idle_prefix_blocks: OrderedDict[int, None] = OrderedDict()

    def blocks_for(self, length: int) -> int:
        """Return the number of blocks needed to hold a token prefix."""
        return (length + self.block_size - 1) // self.block_size

    @property
    def free_blocks(self) -> int:
        return len(self._free_blocks) + len(self._idle_prefix_blocks)

    def additional_blocks(self, row: int, length: int) -> int:
        """Return the physical blocks a row still needs for this length."""
        return max(0, self.blocks_for(length) - len(self._block_tables[row]))

    @property
    def assigned_tokens(self) -> int:
        """Return the token capacity of the physically assigned blocks."""
        return (self.num_blocks - len(self._free_blocks)) * self.block_size

    def populated_tokens(self) -> int:
        """Count valid physical positions, including retained prefixes and shared blocks once."""
        lengths = self.lengths
        if not self.prefix_caching:
            return sum(lengths)
        positions = dict.fromkeys(self._idle_prefix_blocks, self.block_size)
        for length, table in zip(lengths, self._block_tables):
            for index, block in enumerate(table):
                count = min(self.block_size, length - index * self.block_size)
                positions[block] = max(positions.get(block, 0), count)
        return sum(positions.values())

    def match_prefix(self, prompt_ids: tuple[int, ...]) -> list[int]:
        """Find consecutive cached blocks, leaving a token to produce next-token logits."""
        blocks = []
        if self._prefix_blocks:
            for end in range(self.block_size, len(prompt_ids), self.block_size):
                block = self._prefix_blocks.get(prompt_ids[:end])
                if block is None:
                    break
                blocks.append(block)
        return blocks

    def admission_blocks(self, length: int, prefix: Sequence[int]) -> int:
        """Count scratch allocations and cached blocks that will stop being evictable."""
        return self.blocks_for(length) - sum(block not in self._idle_prefix_blocks for block in prefix)

    def attach_prefix(self, row: int, blocks: list[int]) -> int:
        """Pin an immutable prefix and set the new row's starting position."""
        for block in blocks:
            self._idle_prefix_blocks.pop(block, None)
            self._block_users[block] += 1
        self._block_tables[row].extend(blocks)
        length = len(blocks) * self.block_size
        self._layer_lengths[row] = [length] * self.num_layers
        return length

    def remember_prompt(self, row: int, prompt_ids: tuple[int, ...]) -> None:
        """Make fully computed prompt blocks available to later requests."""
        for index, block in enumerate(self._block_tables[row][:len(prompt_ids) // self.block_size], 1):
            prefix = prompt_ids[:index * self.block_size]
            if prefix not in self._prefix_blocks:
                self._prefix_blocks[prefix] = block
                self._block_prefixes[block] = prefix

    def _take_block(self) -> int:
        if self._free_blocks:
            block = self._free_blocks.pop()
        else:
            block, _ = self._idle_prefix_blocks.popitem(last=False)
            del self._prefix_blocks[self._block_prefixes.pop(block)]
        self._block_users[block] = 1
        return block

    def _release_block(self, block: int) -> None:
        self._block_users[block] -= 1
        if self._block_users[block] == 0:
            if block in self._block_prefixes:
                self._idle_prefix_blocks[block] = None
            else:
                self._free_blocks.append(block)

    def _allocate_blocks(self, rows: Sequence[int], ends: Sequence[int]) -> None:
        needed = [self.additional_blocks(row, end) for row, end in zip(rows, ends)]
        if sum(needed) > self.free_blocks:
            raise ValueError("Scheduled step exceeds the free KV block capacity")
        for row, blocks in zip(rows, needed):
            self._block_tables[row].extend(self._take_block() for _ in range(blocks))

    def _physical_positions(self, row: int, end: int) -> list[int]:
        return [
            block * self.block_size + offset
            for block in self._block_tables[row] for offset in range(self.block_size)
        ][:end]

    def prepare(
        self, rows: Sequence[int], ends: Sequence[int], *, width: int = 0,
    ) -> torch.Tensor | None:
        """Assign new blocks and build physical token indices once per forward."""
        self._allocate_blocks(rows, ends)
        positions = [self._physical_positions(row, end) for row, end in zip(rows, ends)]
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

    def prepare_packed_attention(
        self, rows: Sequence[int], starts: Sequence[int], ends: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the block table, write slots, and causal context length for packed queries."""
        self._allocate_blocks(rows, ends)
        width = max(len(self._block_tables[row]) for row in rows)
        pages, slots, metadata = [], [], []
        for batch_row, (row, start, end) in enumerate(zip(rows, starts, ends)):
            table = self._block_tables[row]
            pages.append(table + [0] * (width - len(table)))
            for position in range(start, end):
                block, offset = divmod(position, self.block_size)
                slots.append(table[block] * self.block_size + offset)
                metadata.append((batch_row, position + 1))
            self._positions.pop(row, None)
        device = self._storage.device
        return (
            torch.tensor(pages, dtype=torch.int32).to(device, non_blocking=True),
            torch.tensor(slots, dtype=torch.long).to(device, non_blocking=True),
            torch.tensor(metadata, dtype=torch.int32).to(device, non_blocking=True),
        )

    def append_packed_attention(
        self, rows: Sequence[int], ends: Sequence[int], layer: int, slots: torch.Tensor,
        keys: torch.Tensor, values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write packed tokens and return the layer's physical KV pool."""
        key_pool, value_pool = self._storage[layer].unbind()
        key_pool.index_copy_(0, slots, keys)
        value_pool.index_copy_(0, slots, values)
        for row, end in zip(rows, ends):
            self._layer_lengths[row][layer] = end
        return key_pool, value_pool

    def truncate(self, row: int, length: int) -> None:
        """Rewind the row and return any blocks beyond its valid prefix."""
        self._check_row(row)
        table = self._block_tables[row]
        blocks = self.blocks_for(length)
        tail = table[blocks - 1] if length % self.block_size and 0 < blocks <= len(table) else None
        shared_tail = tail is not None and tail in self._block_prefixes and self._block_users[tail] > 1
        if shared_tail and not self.free_blocks and all(self._block_users[block] > 1 for block in table[blocks:]):
            raise ValueError("Rewinding a shared partial block requires one free KV block")
        super().truncate(row, length)
        for block in reversed(table[blocks:]):
            self._release_block(block)
        del table[blocks:]
        if tail is not None and tail in self._block_prefixes:
            if not shared_tail:
                del self._prefix_blocks[self._block_prefixes.pop(tail)]
            else:
                new = self._take_block()
                width = self.block_size
                self._storage[:, :, new * width:(new + 1) * width].copy_(
                    self._storage[:, :, tail * width:(tail + 1) * width]
                )
                table[-1] = new
                self._release_block(tail)
            self._positions.pop(row, None)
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
            positions = self._positions.get(row)
            if positions is None:
                positions = torch.tensor(self._physical_positions(row, end), device=history.device)
            history = history.index_select(1, positions[:end])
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
