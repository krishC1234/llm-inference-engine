"""Load and run a causal language model."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from ..cache.kv_cache import BatchedKVCache
from ..config import ModelConfig
from .attention import batched_attention, cached_attention
from transformers import AutoModelForCausalLM, AutoTokenizer


class ModelRunner:
    def __init__(self, model, config: ModelConfig, tokenizer=None, device: str = "cuda"):
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def load(cls, model_name: str, device: str = "cuda") -> "ModelRunner":
        """Load the model in evaluation mode and its matching tokenizer."""
        config = ModelConfig.from_hf(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=config.dtype).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(torch.cuda.memory_allocated() / 1e9)  # Report allocated CUDA memory in GB.
        return cls(model, config, tokenizer, device)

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
        self, input_ids: torch.Tensor, cache: BatchedKVCache, token_counts: Sequence[int]
    ) -> torch.Tensor:
        """Process right-padded inputs and return last-token logits for each row.

        A count of zero leaves the row's cache unchanged and returns zero logits.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != cache.batch_size:
            raise ValueError("input_ids must have shape (cache batch size, tokens)")
        if len(token_counts) != cache.batch_size or not any(token_counts) or any(
            count < 0 or count > input_ids.shape[1] for count in token_counts
        ):
            raise ValueError("token_counts must describe each row and include an active row")
        if self.model.config.model_type != "llama":
            raise ValueError("Batched forward supports Llama models")

        decoder = self.model.model
        if cache.num_layers != len(decoder.layers):
            raise ValueError("The cache must have one slot per model layer")

        starts = cache.aligned_lengths()
        history_length = max(start + count for start, count in zip(starts, token_counts))
        if history_length > cache.capacity:
            raise ValueError("Batched input exceeds cache capacity")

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
            for layer in decoder.layers:
                hidden = hidden + batched_attention(
                    layer.self_attn, layer.input_layernorm(hidden), position_embeddings, cache, token_counts, mask
                )
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            rows = torch.arange(cache.batch_size, device=ids.device)
            last = (counts - 1).clamp_min(0)
            logits = self.model.lm_head(decoder.norm(hidden[rows, last]))
            return logits.masked_fill(counts[:, None] == 0, 0)
        except Exception:
            for row, start in enumerate(starts):
                cache.truncate(row, start)
            raise
