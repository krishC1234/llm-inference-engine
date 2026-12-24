"""Text generation for single requests and static batches."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from .cache.kv_cache import BatchedKVCache
from .core.request import output_token_budget
from .model.runner import ModelRunner
from .sampling.sampler import Sampler, SamplingParams


def generate_naive(runner: ModelRunner, prompt: str, params: SamplingParams) -> str:
    """Generate and decode a completion by rerunning the full sequence each step."""
    prompt_ids = runner.tokenizer.encode(prompt)
    t0 = len(prompt_ids)
    max_tokens = output_token_budget(t0, runner.config.max_position, params.max_tokens)
    if max_tokens <= 0:
        return runner.tokenizer.decode([])
    ids = torch.tensor(prompt_ids, device=runner.device)
    sampler = Sampler()
    for _ in range(max_tokens):
        logits = runner.forward(ids)
        token = sampler.sample(logits[-1], params, ids[t0:])
        if token == params.stop_token_id:
            break
        ids = torch.cat([ids, torch.tensor([token], device=runner.device)])
    return runner.tokenizer.decode(ids[t0:])


def generate_cached(runner: ModelRunner, prompt: str, params: SamplingParams) -> str:
    """Generate a completion by reusing attention state across steps."""
    prompt_ids = runner.tokenizer.encode(prompt)
    max_tokens = output_token_budget(len(prompt_ids), runner.config.max_position, params.max_tokens)
    if max_tokens <= 0:
        return runner.tokenizer.decode([])

    cache = BatchedKVCache(runner.config, 1, len(prompt_ids) + max_tokens - 1, runner.device)
    sampler = Sampler()
    output_ids = []
    ids = torch.tensor(prompt_ids, device=runner.device)
    for _ in range(max_tokens):
        logits = runner.forward_cached(ids, cache)
        token = sampler.sample(logits[-1], params, output_ids)
        if token == params.stop_token_id:
            break
        output_ids.append(token)
        ids = torch.tensor([token], device=runner.device)

    return runner.tokenizer.decode(output_ids)


def generate_batched_completions(
    runner: ModelRunner, prompts: Sequence[str], params: Sequence[SamplingParams],
    *, on_token: Callable[[int], None] | None = None,
) -> list[str]:
    """Generate completions for a fixed batch with per-request stopping rules."""
    if len(prompts) != len(params):
        raise ValueError("Provide one SamplingParams per prompt")

    prompt_ids = [runner.tokenizer.encode(prompt) for prompt in prompts]
    remaining = [
        output_token_budget(len(ids), runner.config.max_position, settings.max_tokens)
        for ids, settings in zip(prompt_ids, params)
    ]
    token_counts = [len(ids) if budget > 0 else 0 for ids, budget in zip(prompt_ids, remaining)]
    if not any(token_counts):
        return [runner.tokenizer.decode([]) for _ in prompts]

    capacity = max(
        count + budget - 1 for count, budget in zip(token_counts, remaining) if count
    )
    cache = BatchedKVCache(runner.config, len(prompts), capacity, runner.device)
    ids = pad_sequence(
        [torch.tensor(tokens[:count], dtype=torch.long) for tokens, count in zip(prompt_ids, token_counts)],
        batch_first=True,
    )
    sampler = Sampler()
    output_ids: list[list[int]] = [[] for _ in prompts]

    while any(token_counts):
        logits = runner.forward_batched(ids, cache, token_counts)
        next_ids = [0] * len(prompts)
        next_counts = [0] * len(prompts)
        for row, count in enumerate(token_counts):
            if not count:
                continue
            settings = params[row]
            token = sampler.sample(logits[row], settings, output_ids[row])
            if token == settings.stop_token_id:
                continue
            output_ids[row].append(token)
            if on_token is not None:
                on_token(row)
            remaining[row] -= 1
            if remaining[row] > 0:
                next_ids[row] = token
                next_counts[row] = 1

        token_counts = next_counts
        if any(token_counts):
            ids = torch.tensor(next_ids, dtype=torch.long).unsqueeze(1)

    return [runner.tokenizer.decode(tokens) for tokens in output_ids]
