"""Cached attention for Llama models."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from ..cache.kv_cache import KVCache


def cached_attention(
    attention: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    cache: KVCache,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """Project new tokens and attend over the populated cache prefix."""
    batch_size, token_count, _ = hidden_states.shape
    head_shape = (batch_size, token_count, -1, attention.head_dim)
    queries = attention.q_proj(hidden_states).view(head_shape).transpose(1, 2)
    keys = attention.k_proj(hidden_states).view(head_shape).transpose(1, 2)
    values = attention.v_proj(hidden_states).view(head_shape).transpose(1, 2)
    queries, keys = apply_rotary_pos_emb(queries, keys, *position_embeddings)

    layer = attention.layer_idx
    cache.append(layer, keys.squeeze(0), values.squeeze(0))
    keys, values = cache.get(layer)
    history_length = keys.shape[1]

    mask = None
    is_causal = token_count > 1 and token_count == history_length
    if token_count > 1 and not is_causal:
        key_positions = torch.arange(history_length, device=queries.device)
        mask = key_positions <= position_ids.transpose(0, 1)

    output = F.scaled_dot_product_attention(
        queries,
        keys.unsqueeze(0),
        values.unsqueeze(0),
        attn_mask=mask,
        is_causal=is_causal,
        scale=attention.scaling,
        enable_gqa=queries.shape[1] != keys.shape[0],
    )
    return attention.o_proj(output.transpose(1, 2).reshape(batch_size, token_count, -1))
