"""A service speaking the task API v0.1 in memory, for the delegation client's tests (httpx mock transport)."""

import json
import asyncio
from typing import Any
from collections.abc import AsyncIterator

import httpx

from reachy_mini_conversation_app.tasks.backends.config import Backend, TaskApiBackend


TERMINAL = {"done", "failed", "cancelled"}


class FakeTaskApi:
    """Tasks, their event streams with ``Last-Event-ID`` resume, cancel, and failure switches the tests flip."""

    def __init__(self, token: str = "secret") -> None:
        """Start up, knowing no task."""
        self.token = token
        # Per task, what its stream sends: (event id or None for a raw chunk, bytes, whether it ends the task).
        self.tasks: dict[str, list[tuple[int | None, bytes, bool]]] = {}
        self.posts: list[dict[str, Any]] = []
        self.deletes: list[str] = []
        self.inputs: list[tuple[str, dict[str, Any]]] = []  # (task id, body) of each POST /input
        self.questions: dict[str, set[str]] = {}  # per task, the request ids asked and not answered yet
        self.answered: set[str] = set()
        self.stream_requests: list[tuple[str, str | None]] = []  # (task id, Last-Event-ID)
        self.down = False  # connections refused
        self.answer_next: list[int] = []  # statuses answered to the next requests instead of serving them
        self._changed: dict[str, asyncio.Event] = {}
        self._drop: set[str] = set()
        self._end: set[str] = set()
        self.transport = httpx.MockTransport(self._handle)

    def backends(self, url: str = "http://backend.local") -> dict[str, Backend]:
        """Return this service as the only task backend, named as ``TASK_API_URL`` alone names it."""
        return {"task-api": TaskApiBackend("task-api", url, self.token)}

    def emit(self, task_id: str, kind: str, **data: Any) -> None:
        """Append one event to a task's stream."""
        seq = sum(1 for event_id, _, _ in self.tasks[task_id] if event_id is not None) + 1
        if kind == "input_required":
            self.questions.setdefault(task_id, set()).add(data["request_id"])
        chunk = f"event: {kind}\nid: {seq}\ndata: {json.dumps(data)}\n\n".encode()
        self.tasks[task_id].append((seq, chunk, kind in TERMINAL))
        self._changed[task_id].set()

    def emit_raw(self, task_id: str, text: str, *, terminal: bool = False) -> None:
        """Append raw stream text (comments, CRLF, multi-line data) to a task's stream."""
        self.tasks[task_id].append((None, text.encode(), terminal))
        self._changed[task_id].set()

    def ended(self, task_id: str) -> bool:
        """Whether the task's stream holds a terminal event."""
        return any(terminal for _, _, terminal in self.tasks.get(task_id, []))

    def drop_streams(self, task_id: str) -> None:
        """Cut the open stream of ``task_id`` without a terminal event, as a network drop or a server restart."""
        self._drop.add(task_id)
        self._changed[task_id].set()

    def end_streams(self, task_id: str) -> None:
        """Close the open stream of ``task_id`` cleanly, without a terminal event."""
        self._end.add(task_id)
        self._changed[task_id].set()

    def forget(self) -> None:
        """Lose every task, as a backend restarted without its store."""
        for task_id in list(self.tasks):
            self.drop_streams(task_id)
        self.tasks.clear()

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if self.answer_next:
            return httpx.Response(self.answer_next.pop(0), json={"error": "scripted"})
        if request.headers.get("Authorization") != f"Bearer {self.token}":
            return httpx.Response(401, json={"error": "bad token"})
        parts = request.url.path.strip("/").split("/")
        if request.method == "GET" and parts == ["tasks"]:
            running = [
                body for body in self.posts if body["task_id"] in self.tasks and not self.ended(body["task_id"])
            ]
            return httpx.Response(200, json={"tasks": running})
        if request.method == "POST" and parts == ["tasks"]:
            body = json.loads(request.content)
            self.posts.append(body)
            if body["task_id"] in self.tasks:
                return httpx.Response(409, json={"error": "exists"})
            self.tasks[body["task_id"]] = []
            self._changed[body["task_id"]] = asyncio.Event()
            replaced = body.get("replaces")
            if replaced in self.tasks and not self.ended(replaced):
                self.emit(replaced, "cancelled", reason="superseded")
            return httpx.Response(202, json={"task_id": body["task_id"]})
        task_id = parts[1]
        if task_id not in self.tasks:
            return httpx.Response(404, json={"error": "unknown task"})
        if request.method == "POST" and parts[2:] == ["input"]:
            body = json.loads(request.content)
            self.inputs.append((task_id, body))
            asked = self.questions.get(task_id, set())
            if body["request_id"] in self.answered:
                return httpx.Response(409, json={"error": "already answered"})
            if body["request_id"] not in asked:
                return httpx.Response(404, json={"error": "unknown request"})
            asked.discard(body["request_id"])
            self.answered.add(body["request_id"])
            return httpx.Response(202, json={})
        if request.method == "DELETE":
            self.deletes.append(task_id)
            if not self.ended(task_id):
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
        self._end.discard(task_id)
        entries = self.tasks.get(task_id, [])
        sent = next((index + 1 for index, (seq, _, _) in enumerate(entries) if after and seq == after), 0)
        while True:
            for _, chunk, terminal in self.tasks.get(task_id, [])[sent:]:
                sent += 1
                yield chunk
                if terminal:
                    return
            if task_id in self._drop:
                self._drop.discard(task_id)
                raise httpx.ReadError("stream dropped", request=request)
            if task_id in self._end:
                self._end.discard(task_id)
                return
            changed = self._changed[task_id]
            await changed.wait()
            changed.clear()
