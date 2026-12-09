"""Execute continuous batches on fixed KV cache rows."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from torch.nn.utils.rnn import pad_sequence

from ..cache.kv_cache import BatchedKVCache
from ..model.runner import ModelRunner
from ..sampling.sampler import Sampler
from .request import Request, output_token_budget
from .scheduler import Scheduler


@dataclass
class StepResult:
    """Generated tokens, completions, and occupancy for one step."""

    tokens: dict[int, int]
    completed: dict[int, list[int]]
    actual_batch_size: int = 0
    decode_count: int = 0


class ContinuousBatchEngine:
    """Admit requests and generate one new token per active row on each step."""

    def __init__(self, runner: ModelRunner, batch_size: int, max_seq_len: int):
        self.runner = runner
        self.scheduler = Scheduler(batch_size)
        self.cache = BatchedKVCache(runner.config, batch_size, max_seq_len, runner.device)
        self.sampler = Sampler()

    @property
    def has_work(self) -> bool:
        """Report whether a step can make progress on submitted requests."""
        return self.scheduler.has_work

    def submit(self, request: Request) -> None:
        """Queue a tokenized request after validating its context budget."""
        prompt_length = len(request.prompt_ids)
        budget = output_token_budget(
            prompt_length, self.runner.config.max_position, request.params.max_tokens
        )
        if budget > 0 and prompt_length + budget - 1 > self.cache.capacity:
            raise ValueError(f"Request {request.request_id} exceeds the cache row capacity")
        self.scheduler.submit(replace(request, params=replace(request.params, max_tokens=budget)))

    def step(
        self, *, on_admit: Callable[[int], None] | None = None,
        on_token: Callable[[int], None] | None = None,
    ) -> StepResult:
        """Prefill new requests and advance ongoing decodes."""
        admitted = self.scheduler.admit()
        if on_admit is not None:
            for request_id in admitted:
                on_admit(request_id)
        result = StepResult({}, {})
        running = self.scheduler.running
        row_inputs: dict[int, tuple[int, ...]] = {}
        for row, state in running.items():
            if state.remaining_tokens == 0:
                result.completed[state.request.request_id] = self.scheduler.finish(row).output_ids
                continue
            if state.output_ids:
                row_inputs[row] = (state.output_ids[-1],)
                result.decode_count += 1
            else:
                row_inputs[row] = state.request.prompt_ids
        if not row_inputs:
            return result

        rows = list(row_inputs)
        token_counts = [len(tokens) for tokens in row_inputs.values()]
        result.actual_batch_size = len(rows)
        starts = self.cache.lengths
        mixed_step = 0 < result.decode_count < result.actual_batch_size
        uneven_prefill = result.decode_count == 0 and min(token_counts) != max(token_counts)
        if mixed_step or uneven_prefill:
            ids = torch.tensor([token for tokens in row_inputs.values() for token in tokens], dtype=torch.long)
            logits = self.runner.forward_packed(ids, self.cache, token_counts, cache_rows=rows)
        else:
            ids = pad_sequence(
                [torch.tensor(tokens, dtype=torch.long) for tokens in row_inputs.values()],
                batch_first=True,
            )
            logits = self.runner.forward_batched(ids, self.cache, token_counts, cache_rows=rows)

        try:
            sampled = {
                row: self.sampler.sample(row_logits, running[row].request.params)
                for row, row_logits in zip(rows, logits)
            }
        except Exception:
            for row in rows:
                self.cache.truncate(row, starts[row])
            raise

        for row, token in sampled.items():
            state = running[row]
            request_id = state.request.request_id
            stopped = token == state.request.params.stop_token_id
            if not stopped:
                state.output_ids.append(token)
                result.tokens[request_id] = token
            if stopped or state.remaining_tokens == 0:
                self.cache.reset_row(row)
                result.completed[request_id] = self.scheduler.finish(row).output_ids

        if on_token is not None:
            for request_id in result.tokens:
                on_token(request_id)
        return result
