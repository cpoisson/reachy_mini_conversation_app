"""Requests the conversation hands to a decision backend, followed outside the realtime session.

The ``delegate`` tool hands its call here: the request is posted to the backend's HTTP API (``POST /tasks``,
task id = the tool call id), and its server-sent event stream is followed on the app's event loop, resumed with
``Last-Event-ID`` after a drop. Stream events become bus events under the call id: ``task.routed``,
``task.progress`` (trace only), then exactly one of ``task.done``, ``task.failed``, ``task.cancelled`` or
``task.superseded``. A transport error (backend unreachable, request refused or lost, no answer before the
deadline) ends the request as ``task.failed`` with a ``failure`` category; the raw error stays in logs and trace.

A request is worth answering for ``stale_after_s`` after it was asked: that is its deadline on the backend, the
watchdog of its stream, and the expiry of its announcement. Cancelling or correcting a request whose answer has
arrived but was not spoken yet publishes ``task.withdrawn``, which drops the queued announcement.

Requests are stored in SQLite, in the timers' file: a running one is re-attached to its stream after an app
restart (or closed if it went stale meanwhile), and an answer no handler could announce yet (backend restart) is
announced by the next handler (see :meth:`DelegationClient.unannounced`); the dispatcher's ``announce.heard`` or a
final ``announce.dropped`` closes it. Every method runs on the app's event loop.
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
from urllib.parse import quote, urlparse
from collections.abc import Callable, Sequence, Coroutine

import httpx

from reachy_mini_conversation_app.config import DEFAULT_DELEGATE_STALE_AFTER_S, DEFAULT_DELEGATE_CONNECT_BUDGET_S
from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.timers import FINAL_DROP_REASONS
from reachy_mini_conversation_app.mcp_client import is_local_network_host


logger = logging.getLogger(__name__)

SOURCE = "delegate"
DELEGATE_TOOL_NAME = "delegate"
ORIGIN = "reachy"
# running: posted or to post, stream followed; finished: done or failed, to announce;
# closed: announced, dropped, cancelled, superseded or withdrawn.
DelegationState = Literal["running", "finished", "closed"]
Outcome = Literal["done", "failed", "cancelled", "superseded"]
# Why a request failed, as the robot can say it: the raw error goes to logs and trace only.
Failure = Literal["unreachable", "rejected", "lost", "timeout", "error"]
_SCHEMA_VERSION = 1
_KEEP_FINISHED_S = 3600  # finished requests stay visible to task_status for an hour
_RECENT_TURNS = 6
# Once the request is posted, waits before each new attempt after a failed connection or a dropped stream; long
# enough to span a backend restart. Before that, the connect budget applies: the user just heard a lead-in.
DEFAULT_RETRY_DELAYS_S: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 15.0)
# The backend sends a keepalive comment every 15 s while a request runs: three missed means a dead connection.
_TIMEOUT = httpx.Timeout(10.0, connect=2.0, read=45.0)
_POST_RETRY_S = 0.5  # wait between posting attempts, within the connect budget
_WATCHDOG_MARGIN_S = 30.0  # past the deadline, the backend's own deadline cancel had this long to arrive

_SCHEMA = """
CREATE TABLE IF NOT EXISTS delegations (
    task_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    language TEXT NOT NULL,
    replaces TEXT,
    state TEXT NOT NULL,
    outcome TEXT,
    speakable TEXT,
    failure TEXT,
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
    failure: Failure | None
    error: str | None
    posted: int
    last_event_id: int | None
    created_at: float
    updated_at: float


class _BackendRejected(Exception):
    """The backend refused the request or no longer knows it: retrying cannot help."""

    def __init__(self, failure: Failure, message: str) -> None:
        super().__init__(message)
        self.failure: Failure = failure


class _BackendUnavailable(Exception):
    """The backend answered 429 or 5xx: worth another attempt."""


class DelegationClient:
    """Post delegated requests to the decision backend and publish their lifecycle on the app's event bus."""

    def __init__(
        self,
        path: Path | str,
        bus: EventBus,
        base_url: str,
        token: str | None = None,
        *,
        stale_after_s: float = DEFAULT_DELEGATE_STALE_AFTER_S,
        connect_budget_s: float = DEFAULT_DELEGATE_CONNECT_BUDGET_S,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_delays_s: Sequence[float] = DEFAULT_RETRY_DELAYS_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Open (or create) the request store at ``path``; ``:memory:`` keeps requests for this run only."""
        self._bus = bus
        self._base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        if not token:
            logger.warning("DECISION_BACKEND_TOKEN is not set: requests to the decision backend are unauthenticated")
        parsed = urlparse(self._base_url)
        if parsed.scheme == "http" and not is_local_network_host((parsed.hostname or "").lower()):
            logger.warning("The decision backend at %s is reached over plain HTTP outside the local network", base_url)
        self.stale_after_s = stale_after_s
        self.connect_budget_s = connect_budget_s
        self._transport = transport
        self._retry_delays_s = tuple(retry_delays_s)
        self._clock = clock
        # Created on the main thread, then used only from the event loop's thread.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        with self._db:
            # PRAGMA user_version would be shared with the timers' table: each table keeps its own version.
            self._db.execute("CREATE TABLE IF NOT EXISTS schema_versions (name TEXT PRIMARY KEY, version INTEGER)")
            row = self._db.execute("SELECT version FROM schema_versions WHERE name = 'delegations'").fetchone()
            if row is not None and row["version"] != _SCHEMA_VERSION:
                raise sqlite3.DatabaseError(f"delegations table has schema version {row['version']}")
            self._db.execute(_SCHEMA)
            self._db.execute(
                "INSERT OR IGNORE INTO schema_versions (name, version) VALUES ('delegations', ?)", (_SCHEMA_VERSION,)
            )
            self._db.execute(
                "DELETE FROM delegations WHERE state != 'running' AND updated_at < ?",
                (clock() - _KEEP_FINISHED_S,),
            )
        self._followers: dict[str, asyncio.Task[None]] = {}
        self._background: set[asyncio.Task[None]] = set()
        self._recent_turns: deque[dict[str, str]] = deque(maxlen=_RECENT_TURNS)
        self._unsubscribe = bus.subscribe(self._on_announcement, {"announce.heard", "announce.dropped"})

    def start(self) -> None:
        """Re-attach to the streams of the requests still running (after an app restart); idempotent.

        A request that went stale meanwhile is closed as ``task.cancelled`` (reason ``stale``), not announced.
        """
        for delegation in self._in_state("running"):
            remaining = self.seconds_until_stale(delegation)
            if remaining is None or remaining > 0:
                self._follow(delegation.task_id)
            elif self._finish(delegation.task_id, "cancelled", reason="stale") and delegation.posted:
                self._spawn(self._delete(delegation.task_id))

    def close(self) -> None:
        """Stop following the streams and close the store; running requests are re-attached on the next start.

        The app calls this once its event loop has ended, which has already cancelled and awaited these tasks.
        """
        for task in (*self._followers.values(), *self._background):
            if not task.done():
                task.cancel()
        self._unsubscribe()
        self._db.close()

    def note_turn(self, role: Literal["user", "assistant"], text: str) -> None:
        """Remember a finished turn, sent with the next requests as context."""
        if text.strip():
            self._recent_turns.append({"role": role, "text": text.strip()})

    def seconds_until_stale(self, delegation: Delegation) -> float | None:
        """Seconds left before ``delegation`` is too old to answer; None when requests never go stale."""
        if not self.stale_after_s:
            return None
        return self.stale_after_s - (self._clock() - delegation.created_at)

    def submit(self, task_id: str, text: str, language: str, *, replaces: str | None = None) -> Delegation | None:
        """Store and post a request that corrects ``replaces`` if that one is still pending; return the corrected one.

        The backend supersedes a running request named in ``replaces``, so it is sent only once that request was
        posted. An answer already arrived for it but not spoken yet is withdrawn.
        """
        now = self._clock()
        old = self.get(replaces) if replaces else None
        if old is not None and old.state == "closed":
            old = None
        sent_replaces = old.task_id if old is not None and old.state == "running" and old.posted else None
        with self._db:
            self._db.execute(
                "INSERT INTO delegations (task_id, text, language, replaces, state, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, 'running', ?, ?)",
                (task_id, text, language, sent_replaces, now, now),
            )
        if old is not None:
            self._stop_following(old.task_id)
            if not self._finish(old.task_id, "superseded", by=task_id):
                self._withdraw(old.task_id, "superseded", by=task_id)
        self._follow(task_id, context=list(self._recent_turns))
        return old

    def cancel(self, task_id: str) -> Delegation | None:
        """Cancel a request that is running, or whose answer is not spoken yet; return it, or None if closed.

        A running request is closed here at once (an answer arriving later is ignored) and the backend is asked
        to cancel it in the background.
        """
        delegation = self.get(task_id)
        if delegation is None or delegation.state == "closed":
            return None
        if self._finish(task_id, "cancelled", reason="client"):
            self._stop_following(task_id)
            self._spawn(self._delete(task_id))  # even unposted: a post may be on its way
        else:
            self._withdraw(task_id, "cancelled")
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

    def _spawn(self, coroutine: Coroutine[Any, Any, None]) -> None:
        task = asyncio.get_running_loop().create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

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
        """Follow the request to its terminal event; past its deadline, give up on the backend (watchdog)."""
        try:
            delegation = self.get(task_id)
            remaining = self.seconds_until_stale(delegation) if delegation is not None else None
            if remaining is None:
                await self._follow_to_the_end(task_id, context)
            else:
                await asyncio.wait_for(self._follow_to_the_end(task_id, context), remaining + _WATCHDOG_MARGIN_S)
        except TimeoutError:
            logger.warning("Delegated request %s: no answer before its deadline; cancelling it", task_id)
            if self._finish(task_id, "failed", failure="timeout", error="no answer before the deadline"):
                self._spawn(self._delete(task_id))
        except Exception as exc:  # whatever goes wrong, the request still ends with one terminal event
            logger.exception("Delegated request %s: follower failed", task_id)
            try:
                self._finish(task_id, "failed", failure="error", error=f"{type(exc).__name__}: {exc}")
            except sqlite3.Error as store_error:
                logger.warning("Delegated request %s: could not close it: %s", task_id, store_error)

    async def _follow_to_the_end(self, task_id: str, context: list[dict[str, str]]) -> None:
        """Post the request if needed, then follow its stream to the terminal event, retrying transport errors.

        Posting gets ``connect_budget_s`` in all, so an unreachable backend is reported within seconds of the
        lead-in; the longer retry budget applies only once the backend has the request.
        """
        failures = 0
        error = "could not reach the decision backend"
        loop = asyncio.get_running_loop()
        post_deadline = loop.time() + self.connect_budget_s
        async with self._client() as client:
            while True:
                delegation = self.get(task_id)
                if delegation is None or delegation.state != "running":
                    return
                posted = bool(delegation.posted)
                try:
                    if not posted:
                        await self._post(client, delegation, context, max(post_deadline - loop.time(), 0.1))
                        posted = True
                    if await self._stream(client, task_id):
                        return
                    failures = 0  # the stream was alive before it dropped: a new run of attempts
                    error = "the stream ended without a result"
                except _BackendRejected as exc:
                    logger.warning("Delegated request %s: %s", task_id, exc)
                    self._finish(task_id, "failed", failure=exc.failure, error=str(exc))
                    return
                except (httpx.HTTPError, _BackendUnavailable) as exc:
                    logger.warning("Delegated request %s: transport error: %s", task_id, exc)
                    error = f"{type(exc).__name__}: {exc}"
                if not posted:
                    if loop.time() + _POST_RETRY_S >= post_deadline:
                        self._finish(task_id, "failed", failure="unreachable", error=error)
                        return
                    await asyncio.sleep(_POST_RETRY_S)
                    continue
                if failures >= len(self._retry_delays_s):
                    self._finish(task_id, "failed", failure="unreachable", error=error)
                    return
                await asyncio.sleep(self._retry_delays_s[failures])
                failures += 1

    async def _post(
        self, client: httpx.AsyncClient, delegation: Delegation, context: list[dict[str, str]], timeout_s: float
    ) -> None:
        body: dict[str, Any] = {
            "task_id": delegation.task_id,
            "text": delegation.text,
            "language": delegation.language,
            "context": {"recent_turns": context},
            "origin": ORIGIN,
            "deadline_s": self.stale_after_s or None,
            "replaces": delegation.replaces,
        }
        connect_s = min(timeout_s, _TIMEOUT.connect or timeout_s)
        response = await client.post("/tasks", json=body, timeout=httpx.Timeout(timeout_s, connect=connect_s))
        _raise_for_unavailable(response)
        # 409: an earlier post got through before the app restarted or its answer was lost.
        if response.status_code not in (202, 409):
            raise _BackendRejected("rejected", f"POST /tasks answered {response.status_code}: {response.text[:200]}")
        with self._db:
            self._db.execute("UPDATE delegations SET posted = 1 WHERE task_id = ?", (delegation.task_id,))

    async def _stream(self, client: httpx.AsyncClient, task_id: str) -> bool:
        """Follow the stream from the last event seen; return True once the request is closed, False on a drop.

        Raises ``httpx.HTTPError`` when the stream gave nothing, not even a keepalive.
        """
        delegation = self.get(task_id)
        headers = {"Accept": "text/event-stream"}
        if delegation is not None and delegation.last_event_id is not None:
            headers["Last-Event-ID"] = str(delegation.last_event_id)
        alive = False
        async with client.stream("GET", f"/tasks/{quote(task_id, safe='')}/events", headers=headers) as response:
            _raise_for_unavailable(response)
            if response.status_code == 404:
                raise _BackendRejected("lost", "the decision backend no longer knows this request")
            if response.status_code != 200:
                raise _BackendRejected("rejected", f"GET events answered {response.status_code}")
            kind, event_id, data = "message", None, []
            try:
                async for line in response.aiter_lines():
                    alive = True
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
                    kind, event_id, data = "message", None, []
            except httpx.HTTPError:
                if not alive:
                    raise
                logger.info("Stream of delegated request %s dropped; resuming", task_id)
        if not alive:
            raise httpx.RemoteProtocolError("stream ended without an event")
        return False

    def _on_stream_event(self, task_id: str, kind: str, event_id: str | None, raw: str) -> bool:
        """Publish one stream event; return True if it ended the request."""
        try:
            payload = json.loads(raw)
        except ValueError:
            logger.warning("Delegated request %s: unreadable %s event: %r", task_id, kind, raw[:200])
            payload = None
        if event_id is not None and event_id.isascii() and event_id.isdigit():
            with self._db:
                self._db.execute(
                    "UPDATE delegations SET last_event_id = ? WHERE task_id = ?", (int(event_id), task_id)
                )
        if not isinstance(payload, dict):
            return False
        if kind == "routed":
            self._publish("task.routed", task_id, **{key: payload.get(key) for key in ("backend", "target", "reason")})
        elif kind == "progress":
            self._publish("task.progress", task_id, **{key: payload.get(key) for key in ("message", "fraction")})
        elif kind == "done":
            result = payload.get("result")
            result = result if isinstance(result, dict) else {}
            speakable = result.get("speakable")
            self._finish(
                task_id,
                "done",
                speakable=speakable if isinstance(speakable, str) and speakable.strip() else None,
                details=result.get("details"),
            )
            return True
        elif kind == "failed":
            speakable = payload.get("speakable")
            self._finish(
                task_id,
                "failed",
                failure="error",
                error=str(payload.get("error") or "failed"),
                speakable=speakable if isinstance(speakable, str) and speakable.strip() else None,
            )
            return True
        elif kind == "cancelled":
            reason = str(payload.get("reason") or "client")
            self._finish(task_id, "superseded" if reason == "superseded" else "cancelled", reason=reason)
            return True
        else:
            logger.debug("Delegated request %s: ignoring %s event", task_id, kind)
        return False

    async def _delete(self, task_id: str) -> None:
        """Ask the backend to cancel ``task_id``, best effort."""
        try:
            async with self._client() as client:
                response = await client.delete(f"/tasks/{quote(task_id, safe='')}")
        except httpx.HTTPError as exc:
            logger.warning("Could not cancel delegated request %s on the backend: %s", task_id, exc)
            return
        if response.status_code != 202:
            logger.info("Cancelling delegated request %s answered %s", task_id, response.status_code)

    def _finish(
        self,
        task_id: str,
        outcome: Outcome,
        *,
        speakable: str | None = None,
        failure: Failure | None = None,
        error: str | None = None,
        **payload: Any,
    ) -> bool:
        """Close a running request once and publish its terminal event; return False if it was not running."""
        state: DelegationState = "finished" if outcome in ("done", "failed") else "closed"
        with self._db:
            cursor = self._db.execute(
                "UPDATE delegations SET state = ?, outcome = ?, speakable = ?, failure = ?, error = ?, updated_at = ?"
                " WHERE task_id = ? AND state = 'running'",
                (state, outcome, speakable, failure, error, self._clock(), task_id),
            )
        if cursor.rowcount != 1:
            return False
        if outcome == "done":
            payload["result"] = {"speakable": speakable, "details": payload.pop("details", None)}
        elif outcome == "failed":
            payload.update(failure=failure, error=error, speakable=speakable)
        elif outcome == "superseded":
            payload.pop("reason", None)
        self._publish(f"task.{outcome}", task_id, **payload)
        return True

    def _withdraw(self, task_id: str, reason: Literal["cancelled", "superseded"], **payload: Any) -> None:
        """Close an answer not spoken yet; ``task.withdrawn`` (not a terminal event) drops its announcement."""
        with self._db:
            cursor = self._db.execute(
                "UPDATE delegations SET state = 'closed', updated_at = ? WHERE task_id = ? AND state = 'finished'",
                (self._clock(), task_id),
            )
        if cursor.rowcount == 1:
            self._publish("task.withdrawn", task_id, reason=reason, **payload)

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
        # long_running False, as in the call's tool.accepted: the call itself returns at once, handed off.
        self._bus.publish(
            kind,
            SOURCE,
            {"call_id": task_id, "task_id": task_id, "name": DELEGATE_TOOL_NAME, "long_running": False, **payload},
            correlation_id=task_id,
        )


def _raise_for_unavailable(response: httpx.Response) -> None:
    if response.status_code == 429 or response.status_code >= 500:
        raise _BackendUnavailable(
            f"{response.request.method} {response.request.url.path} answered {response.status_code}"
        )
