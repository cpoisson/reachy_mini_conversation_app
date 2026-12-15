"""In-process event bus for the tool-call lifecycle and conversation state.

Events are typed records published by the handler, the background tool manager and the
announcement dispatcher. Subscribers run on the bus loop; other threads publish through it.
When ``EVENT_TRACE_PATH`` is set, every event is appended to that file as one JSON line.
"""

import json
import time
import uuid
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
    """Append each event to a file as one JSON line."""

    def __init__(self, path: Path) -> None:
        """Open ``path`` for appending, creating its directory."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def __call__(self, event: Event) -> None:
        """Write one event and flush, so a crash keeps the trace up to that point."""
        self._file.write(json.dumps(event.to_dict(), default=str) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the trace file."""
        self._file.close()
