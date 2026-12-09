"""FIFO admission into fixed cache rows."""
from __future__ import annotations

from collections import deque

from .request import ActiveRequest, Request


class Scheduler:
    """Assign arrived requests to free rows at each scheduling step."""

    def __init__(self, batch_size: int):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = batch_size
        self._waiting: deque[Request] = deque()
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
        self._waiting.append(request)
        self._request_ids.add(request.request_id)

    def admit(self) -> list[int]:
        """Fill available rows in FIFO order and return the admitted request IDs."""
        admitted = []
        for row in range(self.batch_size):
            if not self._waiting:
                break
            if row not in self._running:
                request = self._waiting.popleft()
                self._running[row] = ActiveRequest(request)
                admitted.append(request.request_id)
        return admitted

    def finish(self, row: int) -> ActiveRequest:
        """Release a row and return the finished request's state."""
        state = self._running.pop(row)
        self._request_ids.remove(state.request.request_id)
        return state
