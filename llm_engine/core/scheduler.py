"""Admission into fixed cache rows."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable

from .request import ActiveRequest, Request


class Scheduler:
    """Assign arrived requests to free rows at each scheduling step."""

    def __init__(self, batch_size: int):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = batch_size
        self._waiting: deque[ActiveRequest] = deque()
        self._running: dict[int, ActiveRequest] = {}
        self._request_ids: set[int] = set()

    @property
    def running(self) -> dict[int, ActiveRequest]:
        """Return the current row assignments."""
        return self._running.copy()

    @property
    def has_work(self) -> bool:
        """Report whether any requests are waiting or running."""
        return bool(self._request_ids)

    def submit(self, request: Request) -> None:
        """Queue a request once it has arrived."""
        if request.request_id in self._request_ids:
            raise ValueError(f"Request {request.request_id} is already queued or running")
        self._waiting.append(ActiveRequest(request))
        self._request_ids.add(request.request_id)

    def admit(self, can_admit: Callable[[int, ActiveRequest], bool] | None = None) -> list[int]:
        """Fill free rows from the queue, with one pass of backfilling per blocked request."""
        admitted = []
        skipped = []
        bypassed_count = 0
        free_rows = (row for row in range(self.batch_size) if row not in self._running)
        row = next(free_rows, None)
        try:
            while self._waiting and row is not None:
                state = self._waiting[0]
                if can_admit is not None and not can_admit(row, state):
                    if state.admission_bypassed:
                        break
                    skipped.append(self._waiting.popleft())
                    continue

                self._running[row] = self._waiting.popleft()
                state.admission_bypassed = False
                admitted.append(state.request.request_id)
                bypassed_count = len(skipped)
                row = next(free_rows, None)
        finally:
            for state in skipped[:bypassed_count]:
                state.admission_bypassed = True
            self._waiting.extendleft(reversed(skipped))
        return admitted

    def preempt(self, row: int) -> None:
        """Put a paused request back before any waiting requests."""
        self._waiting.appendleft(self._running.pop(row))

    def finish(self, row: int) -> ActiveRequest:
        """Release a row and return the finished request's state."""
        state = self._running.pop(row)
        self._request_ids.remove(state.request.request_id)
        return state

    def cancel(self, request_ids: set[int]) -> list[int]:
        """Remove cancelled requests and return the rows they occupied."""
        self._waiting = deque(state for state in self._waiting if state.request.request_id not in request_ids)
        rows = [row for row, state in self._running.items() if state.request.request_id in request_ids]
        for row in rows:
            self.finish(row)
        self._request_ids.difference_update(request_ids)
        return rows
