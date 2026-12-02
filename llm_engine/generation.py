"""Single-request text generation."""
from __future__ import annotations

import torch

from .model.runner import ModelRunner
from .sampling.sampler import Sampler, SamplingParams


def generate_naive(runner: ModelRunner, prompt: str, params: SamplingParams) -> str:
    """Generate and decode a completion by rerunning the full sequence each step."""
    ids = torch.tensor(runner.tokenizer.encode(prompt), device=runner.device)
    t0 = len(ids)
    sampler = Sampler()
    for _ in range(params.max_tokens):
        logits = runner.forward(ids)
        token = sampler.sample(logits[-1], params)
        if token == params.stop_token_id:
            break
        ids = torch.cat([ids, torch.tensor([token], device=runner.device)])
    return runner.tokenizer.decode(ids[t0:])
