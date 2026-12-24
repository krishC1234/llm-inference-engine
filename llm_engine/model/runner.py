"""Load and run a causal language model."""
from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from itertools import accumulate

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..cache.kv_cache import BatchedKVCache
from ..cache.paged_kv_cache import PagedKVCache
from ..config import ModelConfig
from .attention import (
    batched_attention,
    cached_attention,
    fused_cuda_packed_attention,
    pytorch_packed_attention,
)
from .paged_attention import load_paged_attention


class ModelRunner:
    def __init__(
        self, model, config: ModelConfig, tokenizer=None, device: str = "cuda", *,
        cuda_paged_attention: bool = False,
    ):
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        self.device = device
        self.cuda_paged_attention = cuda_paged_attention

    def _use_packed_cuda(self, cache: BatchedKVCache | PagedKVCache, query_count: int) -> bool:
        return (
            self.cuda_paged_attention and isinstance(cache, PagedKVCache)
            and torch.device(self.device).type == "cuda"
            and self.config.dtype == torch.float16 and self.config.head_dim in (64, 128)
            and query_count <= 65535
        )

    @classmethod
    def load(
        cls, model_name: str, device: str = "cuda", *, cuda_paged_attention: bool = False,
    ) -> "ModelRunner":
        """Load the model in evaluation mode and its matching tokenizer."""
        config = ModelConfig.from_hf(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=config.dtype).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if (
            cuda_paged_attention and model.device.type == "cuda"
            and config.dtype == torch.float16 and config.head_dim in (64, 128)
        ):
            load_paged_attention(model.device, config.head_dim)
        print(torch.cuda.memory_allocated() / 1e9)  # Report allocated CUDA memory in GB.
        return cls(model, config, tokenizer, device, cuda_paged_attention=cuda_paged_attention)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run the full sequence and return logits of shape (seq_len, vocab_size)."""
        ids = input_ids.to(self.device)
        out = self.model(ids.unsqueeze(0), use_cache=False)
        return out.logits.squeeze(0)

    @torch.no_grad()
    def forward_cached(self, input_ids: torch.Tensor, cache: BatchedKVCache) -> torch.Tensor:
        """Process new tokens and append their attention state to the cache."""
        if input_ids.ndim != 1 or input_ids.numel() == 0:
            raise ValueError("input_ids must be a nonempty one-dimensional tensor")
        if self.model.config.model_type != "llama":
            raise ValueError("Cached forward supports Llama models")

        start = cache.lengths[0]
        end = start + input_ids.numel()

        decoder = self.model.model
        if cache.num_layers != len(decoder.layers):
            raise ValueError("The cache must have one slot per model layer")
        for layer in decoder.layers:
            keys, _ = cache.get(0, layer.self_attn.layer_idx)
            if keys.shape[1] != start:
                raise ValueError("All cache layers must start at the same position")

        ids = input_ids.to(self.device).unsqueeze(0)
        position_ids = torch.arange(start, end, device=ids.device).unsqueeze(0)
        hidden = decoder.embed_tokens(ids)
        position_embeddings = decoder.rotary_emb(hidden, position_ids)

        try:
            for layer in decoder.layers:
                hidden = hidden + cached_attention(
                    layer.self_attn, layer.input_layernorm(hidden), position_embeddings, cache, position_ids
                )
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            return self.model.lm_head(decoder.norm(hidden)).squeeze(0)
        except Exception:
            cache.truncate(0, start)
            raise

    @torch.no_grad()
    def forward_batched(
        self, input_ids: torch.Tensor, cache: BatchedKVCache | PagedKVCache, token_counts: Sequence[int],
        *, cache_rows: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Process right-padded inputs and return last-token logits for each row.

        A count of zero leaves the row's cache unchanged and returns zero logits.
        """
        if input_ids.ndim != 2 or not 0 < input_ids.shape[0] <= cache.batch_size:
            raise ValueError("input_ids must have shape (selected cache rows, tokens)")
        batch_size = input_ids.shape[0]
        if cache_rows is None:
            cache_rows = range(batch_size)
        elif len(cache_rows) != batch_size or len(set(cache_rows)) != batch_size or any(
            row < 0 or row >= cache.batch_size for row in cache_rows
        ):
            raise ValueError("cache_rows must select one distinct cache row per input")
        if len(token_counts) != batch_size or not any(token_counts) or any(
            count < 0 or count > input_ids.shape[1] for count in token_counts
        ):
            raise ValueError("token_counts must describe each row and include an active row")
        if self.model.config.model_type != "llama":
            raise ValueError("Batched forward supports Llama models")

        decoder = self.model.model
        if cache.num_layers != len(decoder.layers):
            raise ValueError("The cache must have one slot per model layer")

        lengths = cache.aligned_lengths()
        starts = [lengths[row] for row in cache_rows]
        ends = [start + count for start, count in zip(starts, token_counts)]
        history_length = max(ends)
        if history_length > cache.capacity:
            raise ValueError("Batched input exceeds cache capacity")

        if self._use_packed_cuda(cache, sum(token_counts)) and all(token_counts):
            if all(count == input_ids.shape[1] for count in token_counts):
                packed = input_ids.flatten()
            else:
                packed = torch.cat([row[:count] for row, count in zip(input_ids, token_counts)])
            return self.forward_packed(packed, cache, token_counts, cache_rows=cache_rows)

        ids = input_ids.to(self.device)
        counts = torch.tensor(token_counts, device=ids.device)
        offsets = torch.arange(ids.shape[1], device=ids.device)
        valid = offsets < counts[:, None]
        position_ids = (torch.tensor(starts, device=ids.device)[:, None] + offsets).masked_fill(~valid, 0)
        key_positions = torch.arange(history_length, device=ids.device)
        mask = (valid[..., None] & (key_positions <= position_ids[..., None])).unsqueeze(1)
        hidden = decoder.embed_tokens(ids.masked_fill(~valid, 0))
        position_embeddings = decoder.rotary_emb(hidden, position_ids)

        try:
            if isinstance(cache, PagedKVCache):
                cache_selection = cache.prepare(cache_rows, ends, width=history_length)
            else:
                cache_selection = torch.tensor(cache_rows, device=ids.device)
            for layer in decoder.layers:
                hidden = hidden + batched_attention(
                    layer.self_attn, layer.input_layernorm(hidden), position_embeddings,
                    cache, token_counts, mask, cache_rows, cache_selection,
                )
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            rows = torch.arange(batch_size, device=ids.device)
            last = (counts - 1).clamp_min(0)
            logits = self.model.lm_head(decoder.norm(hidden[rows, last]))
            return logits.masked_fill(counts[:, None] == 0, 0)
        except Exception:
            for row, start in zip(cache_rows, starts):
                cache.truncate(row, start)
            raise

    @torch.no_grad()
    def forward_packed(
        self, input_ids: torch.Tensor, cache: BatchedKVCache | PagedKVCache, token_counts: Sequence[int],
        *, cache_rows: Sequence[int],
    ) -> torch.Tensor:
        """Process packed whole prompts and single-token decodes."""
        if (
            input_ids.ndim != 1 or not token_counts or min(token_counts) < 1
            or sum(token_counts) != input_ids.numel()
            or len(cache_rows) != len(token_counts) or len(set(cache_rows)) != len(cache_rows)
            or any(row < 0 or row >= cache.batch_size for row in cache_rows)
        ):
            raise ValueError("Packed input must contain one nonempty span per distinct cache row")
        if self.model.config.model_type != "llama":
            raise ValueError("Packed forward supports Llama models")
        decoder = self.model.model
        if cache.num_layers != len(decoder.layers):
            raise ValueError("The cache must have one slot per model layer")

        lengths = cache.aligned_lengths()
        starts = [lengths[row] for row in cache_rows]
        ends = [start + count for start, count in zip(starts, token_counts)]
        if max(ends) > cache.capacity:
            raise ValueError("Packed input exceeds cache capacity")
        use_packed_cuda = self._use_packed_cuda(cache, input_ids.numel())
        if not use_packed_cuda and any(start > 0 and count != 1 for start, count in zip(starts, token_counts)):
            raise ValueError("Packed decode requires one token per cached row")
        offsets = list(accumulate(token_counts, initial=0))
        ids = input_ids.to(self.device).unsqueeze(0)
        positions = [position for start, count in zip(starts, token_counts)
                     for position in range(start, start + count)]
        position_ids = torch.tensor(positions, device=ids.device).unsqueeze(0)
        last = torch.tensor([end - 1 for end in offsets[1:]], device=ids.device)
        hidden = decoder.embed_tokens(ids)
        position_embeddings = decoder.rotary_emb(hidden, position_ids)
        try:
            if use_packed_cuda:
                pages, slots, metadata = cache.prepare_packed_attention(cache_rows, starts, ends)
                attend = partial(
                    fused_cuda_packed_attention, cache=cache, rows=cache_rows, ends=ends,
                    pages=pages, slots=slots, metadata=metadata,
                )
            else:
                if isinstance(cache, PagedKVCache):
                    cache.prepare(cache_rows, ends)
                spans = [slice(start, end) for start, end in zip(offsets, offsets[1:])]
                attend = partial(pytorch_packed_attention, cache=cache, cache_rows=cache_rows, spans=spans)
            for layer in decoder.layers:
                hidden = hidden + attend(layer.self_attn, layer.input_layernorm(hidden), position_embeddings)
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            return self.model.lm_head(decoder.norm(hidden[0, last]))
        except Exception:
            for row, start in zip(cache_rows, starts):
                cache.truncate(row, start)
            raise
