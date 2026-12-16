"""Tokenized requests, generation state, and output budgets."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..sampling.sampler import SamplingParams


def output_token_budget(prompt_length: int, context_limit: int, requested_tokens: int) -> int:
    """Limit the output budget to the remaining model context."""
    remaining_context = context_limit - prompt_length
    if remaining_context < 0:
        raise ValueError("Prompt exceeds the model's context limit")
    max_tokens = min(requested_tokens, remaining_context)
    if max_tokens > 0 and prompt_length == 0:
        raise ValueError("Prompt must encode to at least one token")
    return max_tokens


@dataclass(frozen=True)
class Request:
    """A tokenized prompt and its sampling settings."""

    request_id: int
    prompt_ids: tuple[int, ...]
    params: SamplingParams

    @property
    def cache_tokens(self) -> int:
        """Return the most KV positions this request will write."""
        if self.params.max_tokens == 0:
            return 0
        return len(self.prompt_ids) + self.params.max_tokens - 1


@dataclass
class ActiveRequest:
    """Track output tokens for a request from admission to completion."""

    request: Request
    output_ids: list[int] = field(default_factory=list)
    admission_bypassed: bool = False

    @property
    def remaining_tokens(self) -> int:
        """Return the unused output budget."""
        return self.request.params.max_tokens - len(self.output_ids)

    @property
    def next_cache_tokens(self) -> int:
        """Return the cached length after the next model step."""
        if self.remaining_tokens == 0:
            return 0
        return len(self.request.prompt_ids) + len(self.output_ids)
