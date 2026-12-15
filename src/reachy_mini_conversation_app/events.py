"""In-process event bus for the tool-call lifecycle and conversation state.

Events are typed records published by the handler, the background tool manager and the
announcement dispatcher. Subscribers run on the bus loop; other threads publish through it.
When ``EVENT_TRACE_PATH`` is set, every event is appended to that file as one JSON line.
Events are stamped when published, so an event published from another thread can be delivered,
and written, after a later-stamped one: sort a trace by ``ts.mono`` before replaying it.
"""

import json
import time
import uuid
import queue
import asyncio
import logging
import threading
from typing import Any, Literal
from pathlib import Path
from dataclasses import field, dataclass
from collections.abc import Callable


logger = logging.getLogger(__name__)

Priority = Literal["low", "normal", "high", "urgent"]
PRIORITY_RANK: dict[Priority, int] = {"low": 0, "normal": 1, "high": 2, "urgent": 3}
_MAX_PAYLOAD_STRING = 2000  # longer strings (base64 images, audio) are cut in event payloads


def compact(value: Any) -> Any:
    """Return ``value`` with long strings cut, so payloads stay small in memory and in traces."""
    if isinstance(value, str) and len(value) > _MAX_PAYLOAD_STRING:
        return f"{value[:200]}... ({len(value)} chars)"
    if isinstance(value, dict):
        return {key: compact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [compact(item) for item in value]
    return value


@dataclass(frozen=True)
class Event:
    """One event; ``ts_mono`` and ``expires_at`` share the bus's monotonic clock."""

    kind: str
    source: str
    ts_mono: float
    ts_wall: float
    payload: dict[str, Any] = field(default_factory=dict)
    correlation_id: str | None = None
    priority: Priority = "normal"
    expires_at: float | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> dict[str, Any]:
        """Return the trace shape: one JSON object per event."""
        return {
            "id": self.id,
            "kind": self.kind,
            "source": self.source,
            "ts": {"mono": self.ts_mono, "wall": self.ts_wall},
            "correlation_id": self.correlation_id,
            "priority": self.priority,
            "expires_at": self.expires_at,
            "payload": self.payload,
        }


EventCallback = Callable[[Event], None]


class EventBus:
    """Synchronous fan-out on one asyncio loop; publishing from another thread hops onto it."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        """Create a bus stamping events with ``clock`` (monotonic) and ``wall_clock``."""
        self.clock = clock
        self._wall_clock = wall_clock
        self._subscribers: list[tuple[frozenset[str] | None, EventCallback]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread_id: int | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Deliver events on ``loop``; call from the thread running it."""
        self._loop = loop
        self._loop_thread_id = threading.get_ident()

    def subscribe(self, callback: EventCallback, kinds: set[str] | None = None) -> Callable[[], None]:
        """Call ``callback`` for each event of ``kinds`` (all when None); return an unsubscribe function."""
        entry = (frozenset(kinds) if kinds is not None else None, callback)
        self._subscribers.append(entry)
        return lambda: self._subscribers.remove(entry)

    def publish(
        self,
        kind: str,
        source: str,
        payload: dict[str, Any] | None = None,
        *,
        correlation_id: str | None = None,
        priority: Priority = "normal",
        expires_at: float | None = None,
    ) -> Event:
        """Stamp and deliver one event; safe to call from any thread."""
        event = Event(
            kind=kind,
            source=source,
            ts_mono=self.clock(),
            ts_wall=self._wall_clock(),
            payload=payload or {},
            correlation_id=correlation_id,
            priority=priority,
            expires_at=expires_at,
        )
        loop = self._loop
        if loop is not None and threading.get_ident() != self._loop_thread_id and not loop.is_closed():
            loop.call_soon_threadsafe(self._deliver, event)
        else:
            self._deliver(event)
        return event

    def _deliver(self, event: Event) -> None:
        for kinds, callback in list(self._subscribers):
            if kinds is not None and event.kind not in kinds:
                continue
            try:
                callback(event)
            except Exception as exc:
                logger.warning("Event subscriber failed on %s: %s", event.kind, exc)


class JsonlTrace:
    """Append each event to a file as one JSON line, written by a thread off the event loop."""

    MAX_BACKLOG = 10_000

    def __init__(self, path: Path) -> None:
        """Open ``path`` for appending, creating its directory, and start the writer thread."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        self._backlog: queue.Queue[Event | None] = queue.Queue(maxsize=self.MAX_BACKLOG)
        self._closed = False
        self._dropped = 0
        self._writer = threading.Thread(target=self._write_loop, name="event-trace", daemon=True)
        self._writer.start()

    def __call__(self, event: Event) -> None:
        """Hand one event to the writer; drop it if the writer is that far behind."""
        if self._closed:
            return
        try:
            self._backlog.put_nowait(event)
        except queue.Full:
            self._dropped += 1
            if self._dropped == 1 or self._dropped % 1000 == 0:
                logger.warning("Event trace writer behind; %d events dropped", self._dropped)

    def _write_loop(self) -> None:
        while (event := self._backlog.get()) is not None:
            # Flushed per line, so a crash keeps the trace up to that point.
            self._file.write(json.dumps(event.to_dict(), default=str) + "\n")
            self._file.flush()
        self._file.close()

    def close(self) -> None:
        """Write what is queued, then close the file."""
        if self._closed:
            return
        self._closed = True
        self._backlog.put(None)
        self._writer.join(timeout=5.0)
