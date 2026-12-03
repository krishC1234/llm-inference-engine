"""Cached attention for Llama models."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from ..cache.kv_cache import BatchedKVCache


def _project_qkv(
    attention: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, token_count, _ = hidden_states.shape
    head_shape = (batch_size, token_count, -1, attention.head_dim)
    queries = attention.q_proj(hidden_states).view(head_shape).transpose(1, 2)
    keys = attention.k_proj(hidden_states).view(head_shape).transpose(1, 2)
    values = attention.v_proj(hidden_states).view(head_shape).transpose(1, 2)
    queries, keys = apply_rotary_pos_emb(queries, keys, *position_embeddings)
    return queries, keys, values


def cached_attention(
    attention: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    cache: BatchedKVCache,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """Project new tokens and attend over the populated cache prefix."""
    batch_size, token_count, _ = hidden_states.shape
    queries, keys, values = _project_qkv(attention, hidden_states, position_embeddings)

    layer = attention.layer_idx
    cache.append(0, layer, keys.squeeze(0), values.squeeze(0))
    keys, values = cache.get(0, layer)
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


def batched_attention(
    attention: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    cache: BatchedKVCache,
    token_counts: Sequence[int],
    mask: torch.Tensor,
) -> torch.Tensor:
    """Append only real tokens, then attend over each row's own history."""
    batch_size, token_count, _ = hidden_states.shape
    queries, keys, values = _project_qkv(attention, hidden_states, position_embeddings)
    layer = attention.layer_idx
    for row, count in enumerate(token_counts):
        if count:
            cache.append(row, layer, keys[row, :, :count], values[row, :, :count])
    keys, values = cache.get_batch(layer)
    output = F.scaled_dot_product_attention(
        queries,
        keys,
        values,
        attn_mask=mask,
        scale=attention.scaling,
        enable_gqa=queries.shape[1] != keys.shape[1],
    )
    return attention.o_proj(output.transpose(1, 2).reshape(batch_size, token_count, -1))
