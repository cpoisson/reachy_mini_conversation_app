"""A decision backend speaking HTTP API v0 in memory, for the delegate client's tests (httpx mock transport)."""

import json
import asyncio
from typing import Any
from collections.abc import AsyncIterator

import httpx


TERMINAL = {"done", "failed", "cancelled"}


class FakeDecisionBackend:
    """Tasks, their event streams with ``Last-Event-ID`` resume, cancel, and failure switches the tests flip."""

    def __init__(self, token: str = "secret") -> None:
        """Start up, knowing no task."""
        self.token = token
        self.tasks: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
        self.posts: list[dict[str, Any]] = []
        self.deletes: list[str] = []
        self.stream_requests: list[tuple[str, str | None]] = []  # (task id, Last-Event-ID)
        self.down = False  # connections refused
        self._changed: dict[str, asyncio.Event] = {}
        self._drop: set[str] = set()
        self.transport = httpx.MockTransport(self._handle)

    def emit(self, task_id: str, kind: str, **data: Any) -> None:
        """Append one event to a task's stream."""
        events = self.tasks[task_id]
        events.append((len(events) + 1, kind, data))
        self._changed[task_id].set()

    def drop_streams(self, task_id: str) -> None:
        """Cut the open stream of ``task_id`` without a terminal event, as a network drop or a server restart."""
        self._drop.add(task_id)
        self._changed[task_id].set()

    def forget(self) -> None:
        """Lose every task, as a backend restarted without its store."""
        for task_id in list(self.tasks):
            self.drop_streams(task_id)
        self.tasks.clear()

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if request.headers.get("Authorization") != f"Bearer {self.token}":
            return httpx.Response(401, json={"error": "bad token"})
        parts = request.url.path.strip("/").split("/")
        if request.method == "POST" and parts == ["tasks"]:
            body = json.loads(request.content)
            self.posts.append(body)
            if body["task_id"] in self.tasks:
                return httpx.Response(409, json={"error": "exists"})
            self.tasks[body["task_id"]] = []
            self._changed[body["task_id"]] = asyncio.Event()
            return httpx.Response(202, json={"task_id": body["task_id"]})
        task_id = parts[1]
        if task_id not in self.tasks:
            return httpx.Response(404, json={"error": "unknown task"})
        if request.method == "DELETE":
            self.deletes.append(task_id)
            if not any(kind in TERMINAL for _, kind, _ in self.tasks[task_id]):
                self.emit(task_id, "cancelled", reason="client")
            return httpx.Response(202, json={})
        last_event_id = request.headers.get("Last-Event-ID")
        self.stream_requests.append((task_id, last_event_id))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=self._stream(task_id, int(last_event_id or 0), request),
        )

    async def _stream(self, task_id: str, after: int, request: httpx.Request) -> AsyncIterator[bytes]:
        self._drop.discard(task_id)
        sent = after
        while True:
            for seq, kind, data in self.tasks.get(task_id, [])[sent:]:
                sent = seq
                yield f"event: {kind}\nid: {seq}\ndata: {json.dumps(data)}\n\n".encode()
                if kind in TERMINAL:
                    return
            if task_id in self._drop:
                self._drop.discard(task_id)
                raise httpx.ReadError("stream dropped", request=request)
            changed = self._changed[task_id]
            await changed.wait()
            changed.clear()
