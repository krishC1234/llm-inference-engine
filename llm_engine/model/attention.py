"""Cached attention for Llama models."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from ..cache.kv_cache import BatchedKVCache
from ..cache.paged_kv_cache import PagedKVCache
from .paged_attention import launch_fused_paged_attention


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
    cache: BatchedKVCache | PagedKVCache,
    token_counts: Sequence[int],
    mask: torch.Tensor,
    cache_rows: Sequence[int],
    cache_selection: torch.Tensor,
) -> torch.Tensor:
    """Append only real tokens, then attend over each row's own history."""
    batch_size, token_count, _ = hidden_states.shape
    queries, keys, values = _project_qkv(attention, hidden_states, position_embeddings)
    layer = attention.layer_idx
    for row, (cache_row, count) in enumerate(zip(cache_rows, token_counts)):
        if count:
            cache.append(cache_row, layer, keys[row, :, :count], values[row, :, :count])
    keys, values = cache.get_batch(
        layer, rows=cache_selection, history_length=mask.shape[-1]
    )
    output = F.scaled_dot_product_attention(
        queries,
        keys,
        values,
        attn_mask=mask,
        scale=attention.scaling,
        enable_gqa=queries.shape[1] != keys.shape[1],
    )
    return attention.o_proj(output.transpose(1, 2).reshape(batch_size, token_count, -1))


def pytorch_packed_attention(
    attention: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    cache: BatchedKVCache | PagedKVCache,
    cache_rows: Sequence[int],
    spans: Sequence[slice],
) -> torch.Tensor:
    """Project packed tokens together and run attention separately per request."""
    queries, keys, values = _project_qkv(attention, hidden_states, position_embeddings)
    layer = attention.layer_idx
    outputs = []
    for row, span in zip(cache_rows, spans):
        cache.append(row, layer, keys[0, :, span, :], values[0, :, span, :])
        history_keys, history_values = cache.get(row, layer)
        query_count = span.stop - span.start
        history_length = history_keys.shape[1]
        mask = None
        if 1 < query_count < history_length:
            keys_at = torch.arange(history_length, device=queries.device)
            mask = keys_at <= keys_at[-query_count:].unsqueeze(1)
        outputs.append(F.scaled_dot_product_attention(
            queries[:, :, span, :], history_keys.unsqueeze(0), history_values.unsqueeze(0),
            attn_mask=mask, is_causal=query_count > 1 and mask is None, scale=attention.scaling,
            enable_gqa=queries.shape[1] != history_keys.shape[0],
        ))
    output = torch.cat(outputs, dim=2).transpose(1, 2).reshape(1, hidden_states.shape[1], -1)
    return attention.o_proj(output)


def fused_cuda_packed_attention(
    attention: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    *, cache: PagedKVCache, rows: Sequence[int], ends: Sequence[int], pages: torch.Tensor,
    slots: torch.Tensor, metadata: torch.Tensor,
) -> torch.Tensor:
    """Write packed KV, then attend directly over each query's causal prefix."""
    queries, keys, values = _project_qkv(attention, hidden_states, position_embeddings)
    keys, values = cache.append_packed_attention(
        rows, ends, attention.layer_idx, slots, keys[0].transpose(0, 1), values[0].transpose(0, 1),
    )
    queries = queries[0].transpose(0, 1).unsqueeze(2)
    output = launch_fused_paged_attention(
        queries, keys, values, pages, cache.block_size, attention.scaling, metadata=metadata,
    )
    return attention.o_proj(output.reshape(hidden_states.shape))
