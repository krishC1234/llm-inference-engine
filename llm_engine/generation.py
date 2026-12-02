"""Single-request text generation."""
from __future__ import annotations

import torch

from .cache.kv_cache import KVCache
from .model.runner import ModelRunner
from .sampling.sampler import Sampler, SamplingParams


def _output_token_budget(prompt_length: int, context_limit: int, requested_tokens: int) -> int:
    remaining_context = context_limit - prompt_length
    if remaining_context < 0:
        raise ValueError("Prompt exceeds the model's context limit")
    max_tokens = min(requested_tokens, remaining_context)
    if max_tokens > 0 and prompt_length == 0:
        raise ValueError("Prompt must encode to at least one token")
    return max_tokens


def generate_naive(runner: ModelRunner, prompt: str, params: SamplingParams) -> str:
    """Generate and decode a completion by rerunning the full sequence each step."""
    prompt_ids = runner.tokenizer.encode(prompt)
    t0 = len(prompt_ids)
    max_tokens = _output_token_budget(t0, runner.config.max_position, params.max_tokens)
    if max_tokens <= 0:
        return runner.tokenizer.decode([])
    ids = torch.tensor(prompt_ids, device=runner.device)
    sampler = Sampler()
    for _ in range(max_tokens):
        logits = runner.forward(ids)
        token = sampler.sample(logits[-1], params)
        if token == params.stop_token_id:
            break
        ids = torch.cat([ids, torch.tensor([token], device=runner.device)])
    return runner.tokenizer.decode(ids[t0:])


def generate_cached(runner: ModelRunner, prompt: str, params: SamplingParams) -> str:
    """Generate a completion by reusing attention state across steps."""
    prompt_ids = runner.tokenizer.encode(prompt)
    max_tokens = _output_token_budget(len(prompt_ids), runner.config.max_position, params.max_tokens)
    if max_tokens <= 0:
        return runner.tokenizer.decode([])

    cache = KVCache(runner.config, len(prompt_ids) + max_tokens - 1, runner.device)
    sampler = Sampler()
    output_ids = []
    ids = torch.tensor(prompt_ids, device=runner.device)
    for _ in range(max_tokens):
        logits = runner.forward_cached(ids, cache)
        token = sampler.sample(logits[-1], params)
        if token == params.stop_token_id:
            break
        output_ids.append(token)
        ids = torch.tensor([token], device=runner.device)

    return runner.tokenizer.decode(output_ids)
