"""Requests the conversation hands to a decision backend, followed outside the realtime session.

The ``delegate`` tool hands its call here: the request is posted to the backend's HTTP API (``POST /tasks``,
task id = the tool call id), and its server-sent event stream is followed on the app's event loop, resumed with
``Last-Event-ID`` after a drop. Stream events become bus events under the call id: ``task.routed``,
``task.progress`` (trace only), then exactly one of ``task.done``, ``task.failed``, ``task.cancelled`` or
``task.superseded``. A transport error (backend unreachable, bad token, stream lost after the retries) ends the
request as ``task.failed``.

Requests are stored in SQLite, in the timers' file: a running one is re-attached to its stream after an app
restart, and a result no handler could announce yet (backend restart) is announced by the next handler (see
:meth:`DelegationClient.unannounced`); the dispatcher's ``announce.heard`` or a final ``announce.dropped``
closes it. Every method runs on the app's event loop.
"""

import json
import time
import asyncio
import logging
import sqlite3
from typing import Any, Literal
from pathlib import Path
from collections import deque
from dataclasses import dataclass
from urllib.parse import quote
from collections.abc import Callable, Sequence

import httpx

from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.timers import FINAL_DROP_REASONS


logger = logging.getLogger(__name__)

SOURCE = "delegate"
DELEGATE_TOOL_NAME = "delegate"
ORIGIN = "reachy"
# running: posted or to post, stream followed; finished: done or failed, to announce;
# closed: announced, dropped, cancelled or superseded.
DelegationState = Literal["running", "finished", "closed"]
Outcome = Literal["done", "failed", "cancelled", "superseded"]
UNREACHABLE = "could not reach the decision backend"
_KEEP_FINISHED_S = 3600  # finished requests stay visible to task_status for an hour
_RECENT_TURNS = 6
# Waits before each new attempt after a failed connection or a dropped stream; long enough to span a backend restart.
DEFAULT_RETRY_DELAYS_S: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 15.0)
_TIMEOUT = httpx.Timeout(10.0, read=None)  # a request can run for minutes without an event

_SCHEMA = """
CREATE TABLE IF NOT EXISTS delegations (
    task_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    language TEXT NOT NULL,
    replaces TEXT,
    state TEXT NOT NULL,
    outcome TEXT,
    speakable TEXT,
    error TEXT,
    posted INTEGER NOT NULL DEFAULT 0,
    last_event_id INTEGER,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
)
"""


@dataclass(frozen=True)
class Delegation:
    """One delegated request; ``task_id`` is the delegate call's id, also its correlation id."""

    task_id: str
    text: str
    language: str
    replaces: str | None
    state: DelegationState
    outcome: Outcome | None
    speakable: str | None
    error: str | None
    posted: int
    last_event_id: int | None
    created_at: float
    updated_at: float


class _BackendRejected(Exception):
    """The backend refused the request (bad token, invalid body) or no longer knows it: retrying cannot help."""


class DelegationClient:
    """Post delegated requests to the decision backend and publish their lifecycle on the app's event bus."""

    def __init__(
        self,
        path: Path | str,
        bus: EventBus,
        base_url: str,
        token: str | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_delays_s: Sequence[float] = DEFAULT_RETRY_DELAYS_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Open (or create) the request store at ``path``; ``:memory:`` keeps requests for this run only."""
        self._bus = bus
        self._base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._transport = transport
        self._retry_delays_s = tuple(retry_delays_s)
        self._clock = clock
        # Created on the main thread, then used only from the event loop's thread.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        with self._db:
            self._db.execute(_SCHEMA)
            self._db.execute(
                "DELETE FROM delegations WHERE state != 'running' AND updated_at < ?",
                (clock() - _KEEP_FINISHED_S,),
            )
        self._followers: dict[str, asyncio.Task[None]] = {}
        self._recent_turns: deque[dict[str, str]] = deque(maxlen=_RECENT_TURNS)
        self._unsubscribe = bus.subscribe(self._on_announcement, {"announce.heard", "announce.dropped"})

    def start(self) -> None:
        """Re-attach to the streams of the requests still running (after an app restart); idempotent."""
        for delegation in self._in_state("running"):
            self._follow(delegation.task_id)

    def close(self) -> None:
        """Stop following the streams and close the store; running requests are re-attached on the next start."""
        for task in self._followers.values():
            if not task.done():
                task.cancel()
        self._unsubscribe()
        self._db.close()

    def note_turn(self, role: Literal["user", "assistant"], text: str) -> None:
        """Remember a finished turn, sent with the next requests as context."""
        if text.strip():
            self._recent_turns.append({"role": role, "text": text.strip()})

    def submit(self, task_id: str, text: str, language: str, *, replaces: str | None = None) -> Delegation | None:
        """Store and post a request, superseding the running request ``replaces``; return the superseded one."""
        now = self._clock()
        old = self.get(replaces) if replaces else None
        if old is not None and old.state != "running":
            old = None
        with self._db:
            self._db.execute(
                "INSERT INTO delegations (task_id, text, language, replaces, state, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, 'running', ?, ?)",
                (task_id, text, language, old.task_id if old else None, now, now),
            )
        if old is not None and self._finish(old.task_id, "superseded", by=task_id):
            self._stop_following(old.task_id)
            asyncio.get_running_loop().create_task(self._delete(old.task_id), name=f"delegate-delete-{old.task_id}")
        self._follow(task_id, context=list(self._recent_turns))
        return old

    async def cancel(self, task_id: str) -> Delegation | None:
        """Ask the backend to cancel a running request; return it, or None if it is not running.

        The stream then ends with ``cancelled``; if the request was not posted yet or the backend cannot be
        reached, it is closed here.
        """
        delegation = self.get(task_id)
        if delegation is None or delegation.state != "running":
            return None
        if not delegation.posted:
            self._stop_following(task_id)
        if (not await self._delete(task_id) or not delegation.posted) and self._finish(
            task_id, "cancelled", reason="client"
        ):
            self._stop_following(task_id)
        return delegation

    def get(self, task_id: str) -> Delegation | None:
        """Return the request with this id, in whatever state."""
        row = self._db.execute("SELECT * FROM delegations WHERE task_id = ?", (task_id,)).fetchone()
        return None if row is None else Delegation(**dict(row))

    def recent(self) -> list[Delegation]:
        """Return the requests still running or to announce, and those closed in the last hour, newest first."""
        rows = self._db.execute(
            "SELECT * FROM delegations WHERE state != 'closed' OR updated_at >= ? ORDER BY created_at DESC",
            (self._clock() - _KEEP_FINISHED_S,),
        ).fetchall()
        return [Delegation(**dict(row)) for row in rows]

    def unannounced(self) -> list[Delegation]:
        """Return the requests that finished but were not announced yet, oldest first."""
        return self._in_state("finished")

    def _in_state(self, state: DelegationState) -> list[Delegation]:
        rows = self._db.execute("SELECT * FROM delegations WHERE state = ? ORDER BY updated_at", (state,)).fetchall()
        return [Delegation(**dict(row)) for row in rows]

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url, headers=self._headers, timeout=_TIMEOUT, transport=self._transport
        )

    def _follow(self, task_id: str, context: list[dict[str, str]] | None = None) -> None:
        running = self._followers.get(task_id)
        if running is not None and not running.done():
            return
        self._followers[task_id] = asyncio.get_running_loop().create_task(
            self._run(task_id, context or []), name=f"delegate-{task_id}"
        )

    def _stop_following(self, task_id: str) -> None:
        task = self._followers.pop(task_id, None)
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _run(self, task_id: str, context: list[dict[str, str]]) -> None:
        """Post the request if needed, then follow its stream to the terminal event, retrying transport errors."""
        failures = 0
        error = UNREACHABLE
        async with self._client() as client:
            while True:
                delegation = self.get(task_id)
                if delegation is None or delegation.state != "running":
                    return
                try:
                    if not delegation.posted:
                        await self._post(client, delegation, context)
                    if await self._stream(client, task_id):
                        return
                    failures = 0  # the stream delivered events before it dropped: a new run of attempts
                    error = "the stream to the decision backend ended without a result"
                except _BackendRejected as exc:
                    logger.warning("Delegated request %s rejected: %s", task_id, exc)
                    self._finish(task_id, "failed", error=str(exc))
                    return
                except httpx.HTTPError as exc:
                    logger.warning("Delegated request %s: transport error: %s", task_id, exc)
                    error = UNREACHABLE
                except sqlite3.Error as exc:
                    logger.warning("Delegated request %s: store failed: %s", task_id, exc)
                    return
                if failures >= len(self._retry_delays_s):
                    self._finish(task_id, "failed", error=error)
                    return
                await asyncio.sleep(self._retry_delays_s[failures])
                failures += 1

    async def _post(self, client: httpx.AsyncClient, delegation: Delegation, context: list[dict[str, str]]) -> None:
        body: dict[str, Any] = {
            "task_id": delegation.task_id,
            "text": delegation.text,
            "language": delegation.language,
            "context": {"recent_turns": context},
            "origin": ORIGIN,
            "deadline_s": None,
            "replaces": delegation.replaces,
        }
        response = await client.post("/tasks", json=body)
        # 409: an earlier post got through before the app restarted or the answer was lost.
        if response.status_code not in (202, 409):
            raise _BackendRejected(f"POST /tasks answered {response.status_code}: {response.text[:200]}")
        with self._db:
            self._db.execute("UPDATE delegations SET posted = 1 WHERE task_id = ?", (delegation.task_id,))

    async def _stream(self, client: httpx.AsyncClient, task_id: str) -> bool:
        """Follow the stream from the last event seen; return True once the request is closed, False on a drop.

        Raises ``httpx.HTTPError`` when no event could be read.
        """
        delegation = self.get(task_id)
        headers = {"Accept": "text/event-stream"}
        if delegation is not None and delegation.last_event_id is not None:
            headers["Last-Event-ID"] = str(delegation.last_event_id)
        received = False
        async with client.stream("GET", f"/tasks/{quote(task_id, safe='')}/events", headers=headers) as response:
            if response.status_code == 404:
                raise _BackendRejected("the decision backend no longer knows this request (it may have restarted)")
            if response.status_code != 200:
                raise _BackendRejected(f"GET events answered {response.status_code}")
            kind, event_id, data = "message", None, []
            try:
                async for line in response.aiter_lines():
                    if line:
                        field, _, value = line.partition(":")
                        value = value[1:] if value.startswith(" ") else value
                        if field == "event":
                            kind = value
                        elif field == "id":
                            event_id = value
                        elif field == "data":
                            data.append(value)
                        continue
                    if data and self._on_stream_event(task_id, kind, event_id, "\n".join(data)):
                        return True
                    received = received or bool(data)
                    kind, event_id, data = "message", None, []
            except httpx.HTTPError:
                if not received:
                    raise
                logger.info("Stream of delegated request %s dropped; resuming", task_id)
        if not received:
            raise httpx.RemoteProtocolError("stream ended without an event")
        return False

    def _on_stream_event(self, task_id: str, kind: str, event_id: str | None, raw: str) -> bool:
        """Publish one stream event; return True if it ended the request."""
        try:
            payload = json.loads(raw)
        except ValueError:
            logger.warning("Delegated request %s: unreadable %s event: %r", task_id, kind, raw[:200])
            payload = None
        if event_id is not None and event_id.isdigit():
            with self._db:
                self._db.execute(
                    "UPDATE delegations SET last_event_id = ? WHERE task_id = ?", (int(event_id), task_id)
                )
        if not isinstance(payload, dict):
            return False
        if kind == "routed":
            self._publish("task.routed", task_id, **_pick(payload, "backend", "target", "reason"))
        elif kind == "progress":
            self._publish("task.progress", task_id, **_pick(payload, "message", "fraction"))
        elif kind == "done":
            result = payload.get("result")
            result = result if isinstance(result, dict) else {}
            speakable = result.get("speakable")
            self._finish(
                task_id,
                "done",
                speakable=speakable if isinstance(speakable, str) else None,
                details=result.get("details"),
            )
            return True
        elif kind == "failed":
            speakable = payload.get("speakable")
            self._finish(
                task_id,
                "failed",
                error=str(payload.get("error") or "failed"),
                speakable=speakable if isinstance(speakable, str) else None,
            )
            return True
        elif kind == "cancelled":
            reason = str(payload.get("reason") or "client")
            self._finish(task_id, "superseded" if reason == "superseded" else "cancelled", reason=reason)
            return True
        else:
            logger.debug("Delegated request %s: ignoring %s event", task_id, kind)
        return False

    async def _delete(self, task_id: str) -> bool:
        """Ask the backend to cancel ``task_id``; return whether it took the request."""
        try:
            async with self._client() as client:
                response = await client.delete(f"/tasks/{quote(task_id, safe='')}")
        except httpx.HTTPError as exc:
            logger.warning("Could not cancel delegated request %s: %s", task_id, exc)
            return False
        if response.status_code != 202:
            logger.warning("Cancelling delegated request %s answered %s", task_id, response.status_code)
        return response.status_code == 202

    def _finish(
        self,
        task_id: str,
        outcome: Outcome,
        *,
        speakable: str | None = None,
        error: str | None = None,
        **payload: Any,
    ) -> bool:
        """Close a running request once and publish its terminal event; return False if it was not running."""
        state: DelegationState = "finished" if outcome in ("done", "failed") else "closed"
        with self._db:
            cursor = self._db.execute(
                "UPDATE delegations SET state = ?, outcome = ?, speakable = ?, error = ?, updated_at = ?"
                " WHERE task_id = ? AND state = 'running'",
                (state, outcome, speakable, error, self._clock(), task_id),
            )
        if cursor.rowcount != 1:
            return False
        if outcome == "done":
            payload["result"] = {"speakable": speakable, "details": payload.pop("details", None)}
        elif outcome == "failed":
            payload.update(error=error, speakable=speakable)
        elif outcome == "superseded":
            payload.pop("reason", None)
        self._publish(f"task.{outcome}", task_id, **payload)
        return True

    def _on_announcement(self, event: Event) -> None:
        if event.correlation_id is None:
            return
        if event.kind == "announce.dropped" and event.payload.get("reason") not in FINAL_DROP_REASONS:
            return
        with self._db:
            self._db.execute(
                "UPDATE delegations SET state = 'closed', updated_at = ? WHERE task_id = ? AND state = 'finished'",
                (self._clock(), event.correlation_id),
            )

    def _publish(self, kind: str, task_id: str, **payload: Any) -> None:
        self._bus.publish(
            kind,
            SOURCE,
            {"call_id": task_id, "task_id": task_id, "name": DELEGATE_TOOL_NAME, "long_running": True, **payload},
            correlation_id=task_id,
        )


def _pick(payload: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {key: payload.get(key) for key in keys}
