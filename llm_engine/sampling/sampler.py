"""Next-token sampling from model logits."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    temperature: float = 1.0     
    top_k: int | None = None
    top_p: float | None = None
    max_tokens: int = 128
    stop_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")


class Sampler:
    """Select one token per call without storing request state."""

    def sample(self, logits: torch.Tensor, params: SamplingParams) -> int:
        """Select a token ID from one vocabulary-wide row of logits."""
        if params.temperature == 0.0:
            return int(logits.argmax())
        logits = logits / params.temperature
        if params.top_k:
            logits = self._top_k_filter(logits, params.top_k)
        if params.top_p:
            logits = self._top_p_filter(logits, params.top_p)
        probs = torch.softmax(logits, -1)
        return int(torch.multinomial(probs, 1))

    def _top_k_filter(self, logits: torch.Tensor, k: int) -> torch.Tensor:
        """Mask logits below the kth-highest score."""
        threshold = torch.topk(logits, k).values[-1]
        logits = logits.clone()
        logits[logits < threshold] = float("-inf")
        return logits

    def _top_p_filter(self, logits: torch.Tensor, p: float) -> torch.Tensor:
        """Mask tokens after the cumulative probability reaches the threshold."""
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        # Keep the token that first reaches the threshold.
        remove_sorted = (cumprobs - probs) >= p
        remove = torch.zeros_like(remove_sorted)
        remove.scatter_(-1, sorted_idx, remove_sorted)
        logits = logits.clone()
        logits[remove] = float("-inf")
        return logits
