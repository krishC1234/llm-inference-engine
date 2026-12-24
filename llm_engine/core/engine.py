"""Execute continuous batches with KV caching."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from torch.nn.utils.rnn import pad_sequence

from ..cache.kv_cache import BatchedKVCache
from ..cache.paged_kv_cache import PagedKVCache
from ..model.runner import ModelRunner
from ..sampling.sampler import Sampler
from .request import ActiveRequest, Request, output_token_budget
from .scheduler import Scheduler


PAGED_KV_HEADROOM_PCT = 15


@dataclass
class StepResult:
    """Generated tokens, completions, and occupancy for one step."""

    tokens: dict[int, int]
    completed: dict[int, list[int]]
    actual_batch_size: int = 0
    decode_count: int = 0
    preemptions: int = 0
    recomputed_tokens: int = 0
    cached_prompt_tokens: int = 0


class ContinuousBatchEngine:
    """Admit requests and generate one new token per active row on each step."""

    def __init__(
        self, runner: ModelRunner, batch_size: int, max_seq_len: int, *, kv_blocks: int | None = None,
        prefix_caching: bool = False,
    ):
        if prefix_caching:
            if kv_blocks is None:
                raise ValueError("Prefix caching requires a paged KV cache")
            rope_type = getattr(runner.model.model.rotary_emb, "rope_type", "default")
            if "dynamic" in rope_type or rope_type == "longrope":
                raise ValueError("Prefix caching requires rotary frequencies that stay fixed across requests")
        self.runner = runner
        self.scheduler = Scheduler(batch_size)
        self._admission_headroom_blocks = ((kv_blocks or 0) * PAGED_KV_HEADROOM_PCT + 99) // 100
        self.cache: BatchedKVCache | PagedKVCache
        if kv_blocks is None:
            self.cache = BatchedKVCache(runner.config, batch_size, max_seq_len, runner.device)
        else:
            self.cache = PagedKVCache(
                runner.config, batch_size, max_seq_len, runner.device, kv_blocks, prefix_caching=prefix_caching,
            )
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
        if isinstance(self.cache, PagedKVCache) and budget:
            pool_tokens = self.cache.num_blocks * self.cache.block_size
            if prompt_length > pool_tokens:
                raise ValueError(f"Request {request.request_id} prompt exceeds the KV block pool capacity")
            budget = min(budget, pool_tokens - prompt_length + 1)
        queued = replace(request, params=replace(request.params, max_tokens=budget))
        if queued.cache_tokens > self.cache.capacity:
            raise ValueError(f"Request {request.request_id} exceeds the cache row capacity")
        self.scheduler.submit(queued)

    def cancel(self, request_ids: set[int]) -> None:
        """Drop cancelled requests and release their KV cache rows."""
        for row in self.scheduler.cancel(request_ids):
            self.cache.reset_row(row)

    def _admit_on_demand(self, cache: PagedKVCache, result: StepResult) -> list[int]:
        """Budget the next step, pausing newer requests to let older ones grow."""
        demand = {row: cache.additional_blocks(row, state.next_cache_tokens)
                  for row, state in self.scheduler.running.items()}
        needed = sum(demand.values())
        while needed > cache.free_blocks:
            row, blocks = demand.popitem()
            needed -= blocks
            cache.reset_row(row)
            self.scheduler.preempt(row)
            result.preemptions += 1

        available = cache.free_blocks - needed
        has_active = bool(demand)

        def fits(row: int, state: ActiveRequest) -> bool:
            nonlocal available, has_active
            length = state.next_cache_tokens
            prefix = cache.match_prefix(state.request.prompt_ids) if length and cache.prefix_caching else []
            blocks = cache.admission_blocks(length, prefix)
            if blocks > available:
                return False
            # Leave room for growth on admission. An idle engine can start one request that fits.
            if blocks and has_active and available - blocks < self._admission_headroom_blocks:
                return False
            available -= blocks
            has_active = has_active or blocks > 0
            if prefix:
                result.cached_prompt_tokens += cache.attach_prefix(row, prefix)
            return True

        return self.scheduler.admit(fits)

    def step(
        self, *, on_admit: Callable[[int], None] | None = None,
        on_token: Callable[[int], None] | None = None,
    ) -> StepResult:
        """Prefill new requests and advance ongoing decodes."""
        result = StepResult({}, {})
        if isinstance(self.cache, PagedKVCache):
            admitted = self._admit_on_demand(self.cache, result)
        else:
            admitted = self.scheduler.admit()
        if on_admit is not None:
            for request_id in admitted:
                on_admit(request_id)
        running = self.scheduler.running
        starts = self.cache.lengths
        row_inputs: dict[int, tuple[int, ...]] = {}
        for row, state in running.items():
            if state.remaining_tokens == 0:
                result.completed[state.request.request_id] = self.scheduler.finish(row).output_ids
                continue
            prompt = state.request.prompt_ids
            if starts[row] >= len(prompt):
                row_inputs[row] = (state.output_ids[-1],)
                result.decode_count += 1
            else:
                row_inputs[row] = (prompt + tuple(state.output_ids))[starts[row]:]
                if state.output_ids:
                    result.recomputed_tokens += len(row_inputs[row]) - 1
        if not row_inputs:
            return result

        rows = list(row_inputs)
        token_counts = [len(tokens) for tokens in row_inputs.values()]
        result.actual_batch_size = len(rows)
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
                row: self.sampler.sample(row_logits, running[row].request.params, running[row].output_ids)
                for row, row_logits in zip(rows, logits)
            }
        except Exception:
            for row in rows:
                self.cache.truncate(row, starts[row])
            raise

        for row, token in sampled.items():
            state = running[row]
            prompt = state.request.prompt_ids
            if isinstance(self.cache, PagedKVCache) and self.cache.prefix_caching and starts[row] < len(prompt):
                self.cache.remember_prompt(row, prompt)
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
