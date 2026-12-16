"""Wall-clock request timing shared by scheduler benchmarks."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class RequestTiming:
    arrival_ms: float
    admitted_ms: float | None = None
    first_token_ms: float | None = None
    last_token_ms: float | None = None
    completed_ms: float | None = None
    output_tokens: int = 0


class RequestClock:
    """Record request events against one monotonic clock."""

    def __init__(self, arrivals_ms: dict[int, float]):
        self.requests = {key: RequestTiming(value) for key, value in arrivals_ms.items()}
        self._token_gaps_ms: list[float] = []
        self._start = time.perf_counter()

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000

    def admit(self, request_id: int, timestamp_ms: float) -> None:
        request = self.requests[request_id]
        if request.admitted_ms is None:
            request.admitted_ms = timestamp_ms

    def token(self, request_id: int) -> None:
        request = self.requests[request_id]
        timestamp = self.elapsed_ms()
        if request.first_token_ms is None:
            request.first_token_ms = timestamp
        if request.last_token_ms is not None:
            self._token_gaps_ms.append(timestamp - request.last_token_ms)
        request.last_token_ms = timestamp
        request.output_tokens += 1

    def complete(self, request_id: int) -> None:
        self.requests[request_id].completed_ms = self.elapsed_ms()

    def summarize(self, ttft_target_ms: float, tpot_target_ms: float, duration_ms: float) -> dict:
        good_requests = 0
        requests = []
        for request_id, request in self.requests.items():
            ttft_ms = tpot_ms = None
            if request.first_token_ms is not None and request.last_token_ms is not None:
                ttft_ms = request.first_token_ms - request.arrival_ms
                if request.output_tokens > 1:
                    tpot_ms = (request.last_token_ms - request.first_token_ms) / (request.output_tokens - 1)
            meets_targets = (
                request.completed_ms is not None
                and ttft_ms is not None
                and ttft_ms <= ttft_target_ms
                and (tpot_ms is None or tpot_ms <= tpot_target_ms)
            )
            good_requests += meets_targets
            requests.append({
                "request_id": request_id, **asdict(request),
                "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "meets_targets": meets_targets,
            })
        ttft_values = [row["ttft_ms"] for row in requests if row["ttft_ms"] is not None]
        tpot_values = [row["tpot_ms"] for row in requests if row["tpot_ms"] is not None]
        queue_waits = [
            row["admitted_ms"] - row["arrival_ms"]
            for row in requests if row["admitted_ms"] is not None
        ]
        return {
            "ttft_target_ms": ttft_target_ms,
            "tpot_target_ms": tpot_target_ms,
            "duration_ms": duration_ms,
            "requests_meeting_targets": good_requests,
            "goodput_requests_per_second": good_requests * 1000 / duration_ms,
            "p95_ttft_ms": float(np.percentile(ttft_values, 95)) if ttft_values else None,
            "p95_tpot_ms": float(np.percentile(tpot_values, 95)) if tpot_values else None,
            "p95_itl_ms": float(np.percentile(self._token_gaps_ms, 95)) if self._token_gaps_ms else None,
            "p99_itl_ms": float(np.percentile(self._token_gaps_ms, 99)) if self._token_gaps_ms else None,
            "p95_queue_wait_ms": float(np.percentile(queue_waits, 95)) if queue_waits else None,
            "requests": requests,
        }
