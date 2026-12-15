"""Delegated requests, run on the task backend the task manager chose and followed outside the realtime session.

The task manager hands a ``delegate`` call here with its backend (see :mod:`tasks.backends.config`): a ``local`` reply,
one chat completion on an ``openai`` backend, or a ``task-api`` service. On a task-API backend the request is
posted (``POST /tasks``, task id = the tool call id, with the rule's ``profile`` and ``repo`` and the Talker's
``kind``), and its server-sent event stream is followed on the app's event loop, resumed with ``Last-Event-ID``
after a drop or an end without a terminal event (a service restarting). Events go on the bus under the call id:
``task.assigned`` (the task manager's choice), ``task.routed`` (the service's), ``task.progress`` (with
``milestone``; never spoken), ``task.input_required`` (a question for the user, answered with :meth:`answer`) and
``task.input_resolved`` (answered, or no longer asked), then exactly one of
``task.done``, ``task.failed``, ``task.cancelled`` or ``task.superseded``. A transport error (backend unreachable,
request refused or lost, no answer before the deadline) ends the request as ``task.failed`` with a ``failure``
category; the raw error stays in logs and trace.

A request is worth answering for ``stale_after_s`` after it was asked: that is its deadline on the service, the
watchdog of its stream, and the expiry of its announcement. A task the service routes as ``long`` has no deadline
here: its answer is worth announcing for ``stale_after_s`` after it arrives. Cancelling or correcting a request
whose answer has arrived but was not spoken yet publishes ``task.withdrawn``, which drops the queued announcement.

Requests are stored in SQLite, in the timers' file: a running one is re-attached to its stream after an app
restart (or closed if it went stale meanwhile), tasks a task-API service runs but the store lost are adopted
(``GET /tasks?state=running``), and an answer no handler could announce yet (backend restart) is announced by the
next handler (see :meth:`DelegationClient.unannounced`); the announcer's ``announce.heard`` or a final
``announce.dropped`` closes it. Every method runs on the app's event loop.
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
from reachy_mini_conversation_app.mcp_client import is_local_network_host
from reachy_mini_conversation_app.tasks.backends.config import (
    Backend,
    LocalBackend,
    OpenAIBackend,
    TaskApiBackend,
    backend_type,
)
from reachy_mini_conversation_app.tasks.backends.openai import ChatError, to_speakable, answer_prompt, chat_completion
from reachy_mini_conversation_app.tasks.backends.timers import FINAL_DROP_REASONS


logger = logging.getLogger(__name__)

SOURCE = "delegate"
DELEGATE_TOOL_NAME = "delegate"
ANSWER_TASK_TOOL_NAME = "answer_task"
ORIGIN = "reachy"
# running: posted or to post, stream followed; finished: done or failed, to announce;
# closed: announced, dropped, cancelled, superseded or withdrawn.
DelegationState = Literal["running", "finished", "closed"]
Outcome = Literal["done", "failed", "cancelled", "superseded"]
# Why a request failed, as the robot can say it: the raw error goes to logs and trace only.
Failure = Literal["unreachable", "rejected", "lost", "timeout", "error"]
TaskClass = Literal["quick", "long"]
# sent: the service took the answer; answered: it was answered already; unknown: the service does not know it.
AnswerStatus = Literal["sent", "answered", "unknown", "failed"]
_SCHEMA_VERSION = 2
_MAX_MILESTONES = 3
_KEEP_FINISHED_S = 3600  # finished requests stay visible to task_status for an hour
_RECENT_TURNS = 6
# Once the request is posted, waits before each new attempt after a failed connection or a dropped stream; long
# enough to span a backend restart. Before that, the connect budget applies: the user just heard a lead-in.
DEFAULT_RETRY_DELAYS_S: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 15.0)
# The backend sends a keepalive comment every 15 s while a request runs: three missed means a dead connection.
_TIMEOUT = httpx.Timeout(10.0, connect=2.0, read=45.0)
_POST_RETRY_S = 0.5  # wait between posting attempts, within the connect budget
DEFAULT_LONG_RETRY_S = 60.0  # past the retry delays, a long task's stream is tried again this often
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
    updated_at REAL NOT NULL,
    kind TEXT,
    task_backend TEXT,
    profile TEXT,
    repo TEXT,
    task_class TEXT,
    milestones TEXT NOT NULL DEFAULT '[]',
    question TEXT,
    question_id TEXT
)
"""
# Added by version 2: the backend, the service's class, the last milestones and the pending question.
_V2_COLUMNS = (
    "kind TEXT",
    "task_backend TEXT",
    "profile TEXT",
    "repo TEXT",
    "task_class TEXT",
    "milestones TEXT NOT NULL DEFAULT '[]'",
    "question TEXT",
    "question_id TEXT",
)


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
    kind: str | None = None  # the Talker's hint: question, research, coding or other
    task_backend: str | None = None  # the name of its backend in tasks.toml
    profile: str | None = None
    repo: str | None = None
    task_class: TaskClass | None = None
    milestones: tuple[str, ...] = ()  # the last few, oldest first
    question: str | None = None  # asked by the service, not answered yet
    question_id: str | None = None


def _delegation(row: sqlite3.Row) -> Delegation:
    return Delegation(**{**dict(row), "milestones": tuple(json.loads(row["milestones"]))})


class _BackendRejected(Exception):
    """The backend refused the request or no longer knows it: retrying cannot help."""

    def __init__(self, failure: Failure, message: str) -> None:
        super().__init__(message)
        self.failure: Failure = failure


class _BackendUnavailable(Exception):
    """The backend answered 429 or 5xx: worth another attempt."""


class DelegationClient:
    """Run delegated requests on their task backend and publish their lifecycle on the app's event bus."""

    def __init__(
        self,
        path: Path | str,
        bus: EventBus,
        backends: dict[str, Backend],
        *,
        stale_after_s: float = DEFAULT_DELEGATE_STALE_AFTER_S,
        connect_budget_s: float = DEFAULT_DELEGATE_CONNECT_BUDGET_S,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_delays_s: Sequence[float] = DEFAULT_RETRY_DELAYS_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Open (or create) the request store at ``path``; ``:memory:`` keeps requests for this run only."""
        self._bus = bus
        self._backends = backends
        for backend in backends.values():
            if isinstance(backend, LocalBackend):
                continue
            if isinstance(backend, TaskApiBackend) and not backend.token:
                logger.warning("Backend %s has no token: its requests are unauthenticated", backend.name)
            parsed = urlparse(backend.url)
            if parsed.scheme == "http" and not is_local_network_host((parsed.hostname or "").lower()):
                logger.warning(
                    "Backend %s at %s is reached over plain HTTP outside the local network", backend.name, backend.url
                )
        self.stale_after_s = stale_after_s
        self.connect_budget_s = connect_budget_s
        self.long_retry_s = DEFAULT_LONG_RETRY_S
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
            if row is not None and row["version"] not in (1, _SCHEMA_VERSION):
                raise sqlite3.DatabaseError(f"delegations table has schema version {row['version']}")
            # Each ALTER commits on its own: add only the columns missing, so an interrupted migration resumes.
            existing = {column["name"] for column in self._db.execute("PRAGMA table_info(delegations)")}
            if existing:
                for column in _V2_COLUMNS:
                    if column.split()[0] not in existing:
                        self._db.execute(f"ALTER TABLE delegations ADD COLUMN {column}")
            self._db.execute(_SCHEMA)
            self._db.execute(
                "INSERT OR REPLACE INTO schema_versions (name, version) VALUES ('delegations', ?)", (_SCHEMA_VERSION,)
            )
            self._db.execute(
                "DELETE FROM delegations WHERE state != 'running' AND updated_at < ?",
                (clock() - _KEEP_FINISHED_S,),
            )
        self._followers: dict[str, asyncio.Task[None]] = {}
        self._watchdogs: dict[str, asyncio.Timeout] = {}
        self._background: set[asyncio.Task[None]] = set()
        self._reconciled = False
        self._recent_turns: deque[dict[str, str]] = deque(maxlen=_RECENT_TURNS)
        self._unsubscribe = bus.subscribe(self._on_announcement, {"announce.heard", "announce.dropped"})

    def start(self) -> None:
        """Re-attach to the streams of the requests still running (after an app restart); idempotent.

        A request that went stale meanwhile is closed as ``task.cancelled`` (reason ``stale``), not announced. On
        the first start, the tasks each task-API backend still runs are reconciled with the store.
        """
        for delegation in self._in_state("running"):
            remaining = self.seconds_until_stale(delegation)
            if remaining is None or remaining > 0:
                self._follow(delegation.task_id)
            elif self._finish(delegation.task_id, "cancelled", reason="stale") and delegation.posted:
                self._spawn(self._delete(delegation))
        if not self._reconciled:
            self._reconciled = True
            for backend in self._backends.values():
                if isinstance(backend, TaskApiBackend):
                    self._spawn(self._reconcile(backend))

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
        """Seconds left before ``delegation`` is too old to answer; None when it does not go stale.

        A long task never goes stale while it runs; its answer, from when it arrived.
        """
        if not self.stale_after_s:
            return None
        if delegation.task_class == "long":
            if delegation.state == "running":
                return None
            return self.stale_after_s - (self._clock() - delegation.updated_at)
        return self.stale_after_s - (self._clock() - delegation.created_at)

    def submit(
        self,
        task_id: str,
        text: str,
        language: str,
        *,
        backend: str,
        profile: str | None = None,
        reason: str = "default",
        kind: str | None = None,
        repo: str | None = None,
        replaces: str | None = None,
    ) -> Delegation | None:
        """Store and run on ``backend`` a request that corrects ``replaces`` if pending; return the corrected one.

        The service supersedes a running request named in ``replaces``, so it is sent only once that request was
        posted. An answer already arrived for it but not spoken yet is withdrawn. ``reason`` says why the task
        manager chose ``backend``.
        """
        chosen = self._backends[backend]
        direct = not isinstance(chosen, TaskApiBackend)  # answered here: quick by nature
        now = self._clock()
        old = self.get(replaces) if replaces else None
        if old is not None and old.state == "closed":
            old = None
        sent_replaces = old.task_id if old is not None and old.state == "running" and old.posted else None
        with self._db:
            self._db.execute(
                "INSERT INTO delegations (task_id, text, language, replaces, state, created_at, updated_at, kind,"
                " task_backend, profile, repo, task_class) VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, ?, ?)",
                (
                    task_id,
                    text,
                    language,
                    sent_replaces,
                    now,
                    now,
                    kind,
                    backend,
                    profile,
                    repo,
                    "quick" if direct else None,
                ),
            )
        self._publish(
            "task.assigned",
            task_id,
            task_backend=backend,
            profile=profile,
            reason=reason,
            type=backend_type(chosen),
            model=chosen.model if isinstance(chosen, OpenAIBackend) else None,
            **{"class": "quick" if direct else None},
        )
        if old is not None:
            self._stop_following(old.task_id)
            if not self._finish(old.task_id, "superseded", by=task_id):
                self._withdraw(old.task_id, "superseded", by=task_id)
        self._follow(task_id, context=list(self._recent_turns))
        return old

    def cancel(self, task_id: str) -> Delegation | None:
        """Cancel a request that is running, or whose answer is not spoken yet; return it, or None if closed.

        A running request is closed here at once (an answer arriving later is ignored) and its task-API service is
        asked to cancel it in the background.
        """
        delegation = self.get(task_id)
        if delegation is None or delegation.state == "closed":
            return None
        if self._finish(task_id, "cancelled", reason="client"):
            self._stop_following(task_id)
            self._spawn(self._delete(delegation))  # even unposted: a post may be on its way
        else:
            self._withdraw(task_id, "cancelled")
        return delegation

    def get(self, task_id: str) -> Delegation | None:
        """Return the request with this id, in whatever state."""
        row = self._db.execute("SELECT * FROM delegations WHERE task_id = ?", (task_id,)).fetchone()
        return None if row is None else _delegation(row)

    def recent(self) -> list[Delegation]:
        """Return the requests still running or to announce, and those closed in the last hour, newest first."""
        rows = self._db.execute(
            "SELECT * FROM delegations WHERE state != 'closed' OR updated_at >= ? ORDER BY created_at DESC",
            (self._clock() - _KEEP_FINISHED_S,),
        ).fetchall()
        return [_delegation(row) for row in rows]

    def unannounced(self) -> list[Delegation]:
        """Return the requests that finished but were not announced yet, oldest first."""
        return self._in_state("finished")

    def pending_questions(self) -> list[Delegation]:
        """Return the running requests whose service waits for the user's answer."""
        return [delegation for delegation in self._in_state("running") if delegation.question is not None]

    async def answer(self, task_id: str, text: str) -> AnswerStatus:
        """Post the user's answer to the pending question of ``task_id``.

        Return ``answered`` when it was answered already (in the agent's own terminal), ``unknown`` when the
        service does not know that question, ``failed`` when it could not be reached; the question is cleared
        unless ``failed``.
        """
        delegation = self.get(task_id)
        backend = self._backend_of(delegation) if delegation is not None else None
        if delegation is None or delegation.question_id is None or not isinstance(backend, TaskApiBackend):
            return "unknown"
        body = {"request_id": delegation.question_id, "text": text}
        try:
            async with self._client(backend) as client:
                response = await client.post(f"/tasks/{quote(task_id, safe='')}/input", json=body)
        except httpx.HTTPError as exc:
            logger.warning("Could not answer the question of delegated request %s: %s", task_id, exc)
            return "failed"
        if response.status_code not in (202, 404, 409):
            logger.warning("Answering delegated request %s answered %s", task_id, response.status_code)
            return "failed"
        statuses: dict[int, AnswerStatus] = {202: "sent", 404: "unknown", 409: "answered"}
        status = statuses[response.status_code]
        self._resolve_question(task_id, delegation.question_id, status)
        return status

    def _resolve_question(self, task_id: str, request_id: str, via: str) -> None:
        """Clear the question ``request_id`` if it is still the pending one; its queued announcement drops."""
        with self._db:
            cursor = self._db.execute(
                "UPDATE delegations SET question = NULL, question_id = NULL WHERE task_id = ? AND question_id = ?",
                (task_id, request_id),
            )
        if cursor.rowcount == 1:
            self._publish("task.input_resolved", task_id, request_id=request_id, via=via)

    def _backend_of(self, delegation: Delegation) -> Backend | None:
        """Return the backend of ``delegation``; one stored before backends had names goes to the only task-API one."""
        backend = self._backends.get(delegation.task_backend or "")
        if backend is not None:
            return backend
        task_apis = [backend for backend in self._backends.values() if isinstance(backend, TaskApiBackend)]
        return task_apis[0] if len(task_apis) == 1 else None

    def _in_state(self, state: DelegationState) -> list[Delegation]:
        rows = self._db.execute("SELECT * FROM delegations WHERE state = ? ORDER BY updated_at", (state,)).fetchall()
        return [_delegation(row) for row in rows]

    def _client(self, backend: TaskApiBackend) -> httpx.AsyncClient:
        headers = {"Authorization": f"Bearer {backend.token}"} if backend.token else {}
        return httpx.AsyncClient(base_url=backend.url, headers=headers, timeout=_TIMEOUT, transport=self._transport)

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
        """Run the request on its backend to its terminal event; past its deadline, give up (watchdog)."""
        try:
            delegation = self.get(task_id)
            remaining = self.seconds_until_stale(delegation) if delegation is not None else None
            async with asyncio.timeout(None if remaining is None else remaining + _WATCHDOG_MARGIN_S) as watchdog:
                self._watchdogs[task_id] = watchdog
                await self._run_on_backend(task_id, context)
        except TimeoutError:
            logger.warning("Delegated request %s: no answer before its deadline; cancelling it", task_id)
            if self._finish(task_id, "failed", failure="timeout", error="no answer before the deadline"):
                delegation = self.get(task_id)
                if delegation is not None:
                    self._spawn(self._delete(delegation))
        except Exception as exc:  # whatever goes wrong, the request still ends with one terminal event
            logger.exception("Delegated request %s: follower failed", task_id)
            try:
                self._finish(task_id, "failed", failure="error", error=f"{type(exc).__name__}: {exc}")
            except sqlite3.Error as store_error:
                logger.warning("Delegated request %s: could not close it: %s", task_id, store_error)
        finally:
            self._watchdogs.pop(task_id, None)

    async def _run_on_backend(self, task_id: str, context: list[dict[str, str]]) -> None:
        delegation = self.get(task_id)
        if delegation is None or delegation.state != "running":
            return
        backend = self._backend_of(delegation)
        if backend is None:
            error = f"backend {delegation.task_backend!r} is not configured"
            self._finish(task_id, "failed", failure="error", error=error)
        elif isinstance(backend, LocalBackend):
            self._finish(task_id, "done", speakable=backend.reply)
        elif isinstance(backend, OpenAIBackend):
            await self._ask(delegation, backend)
        else:
            await self._follow_to_the_end(task_id, backend, context)

    async def _ask(self, delegation: Delegation, backend: OpenAIBackend) -> None:
        """Ask an OpenAI-compatible backend for a short spoken answer."""
        task_id = delegation.task_id
        failure: Failure
        try:
            answer = await chat_completion(
                backend, answer_prompt(delegation.language), delegation.text, transport=self._transport
            )
        except ChatError as exc:
            failure = "rejected" if exc.rejected else "error"
            error = str(exc)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            failure, error = "unreachable", f"{type(exc).__name__}: {exc}"
        except httpx.TimeoutException as exc:
            failure, error = "timeout", f"{type(exc).__name__}: {exc}"
        except httpx.HTTPError as exc:
            failure, error = "unreachable", f"{type(exc).__name__}: {exc}"
        else:
            speakable = to_speakable(answer)
            if speakable:
                self._finish(task_id, "done", speakable=speakable)
                return
            failure, error = "error", "the answer had nothing to say aloud"
        logger.warning("Delegated request %s on %s: %s", task_id, backend.name, error)
        self._finish(task_id, "failed", failure=failure, error=error)

    async def _follow_to_the_end(self, task_id: str, backend: TaskApiBackend, context: list[dict[str, str]]) -> None:
        """Post the request if needed, then follow its stream to the terminal event, retrying transport errors.

        Posting gets ``connect_budget_s`` in all, so an unreachable service is reported within seconds of the
        lead-in; the longer retry budget applies only once the service has the request.
        """
        failures = 0
        error = "could not reach the task API"
        loop = asyncio.get_running_loop()
        post_deadline = loop.time() + self.connect_budget_s
        async with self._client(backend) as client:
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
                    if delegation.task_class != "long":
                        self._finish(task_id, "failed", failure="unreachable", error=error)
                        return
                    # A long task outlives an outage of its service (a laptop asleep): only a 404 or its end stop it.
                    await asyncio.sleep(self.long_retry_s)
                    continue
                await asyncio.sleep(self._retry_delays_s[failures])
                failures += 1

    async def _post(
        self, client: httpx.AsyncClient, delegation: Delegation, context: list[dict[str, str]], timeout_s: float
    ) -> None:
        body: dict[str, Any] = {
            "task_id": delegation.task_id,
            "text": delegation.text,
            "language": delegation.language,
            "context": {"recent_turns": context, **({"repo": delegation.repo} if delegation.repo else {})},
            "origin": ORIGIN,
            "deadline_s": self.stale_after_s or None,
            "replaces": delegation.replaces,
            "profile": delegation.profile,
            "kind": delegation.kind,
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
                raise _BackendRejected("lost", "the task API no longer knows this request")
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
            self._on_routed(task_id, payload)
        elif kind == "progress":
            message, milestone = payload.get("message"), payload.get("milestone") is True
            if milestone and isinstance(message, str) and message.strip():
                self._add_milestone(task_id, message.strip())
            fields = {key: payload.get(key) for key in ("message", "fraction")}
            self._publish("task.progress", task_id, **fields, milestone=milestone)
        elif kind == "input_required":
            question, request_id = payload.get("question"), payload.get("request_id")
            if not isinstance(question, str) or not question.strip() or not isinstance(request_id, str):
                logger.warning("Delegated request %s: input_required without a question or request id", task_id)
                return False
            with self._db:
                self._db.execute(
                    "UPDATE delegations SET question = ?, question_id = ? WHERE task_id = ? AND state = 'running'",
                    (question.strip(), request_id, task_id),
                )
            timeout_s = payload.get("timeout_s")
            self._publish(
                "task.input_required",
                task_id,
                request_id=request_id,
                question=question.strip(),
                timeout_s=timeout_s if isinstance(timeout_s, (int, float)) and timeout_s > 0 else None,
            )
        elif kind == "input_resolved":
            request_id = payload.get("request_id")
            if isinstance(request_id, str):
                self._resolve_question(task_id, request_id, str(payload.get("via") or "service"))
        elif kind == "done":
            result = payload.get("result")
            result = result if isinstance(result, dict) else {}
            speakable = result.get("speakable")
            self._finish(
                task_id,
                "done",
                speakable=speakable if isinstance(speakable, str) and speakable.strip() else None,
                details=result.get("details"),
                details_url=result.get("details_url"),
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

    def _on_routed(self, task_id: str, payload: dict[str, Any]) -> None:
        """Publish the service's routing; a long task loses its deadline here."""
        task_class = payload.get("class")
        if task_class in ("quick", "long"):
            with self._db:
                self._db.execute("UPDATE delegations SET task_class = ? WHERE task_id = ?", (task_class, task_id))
            watchdog = self._watchdogs.get(task_id)
            if task_class == "long" and watchdog is not None:
                watchdog.reschedule(None)
        delegation = self.get(task_id)
        self._publish(
            "task.routed",
            task_id,
            task_backend=delegation.task_backend if delegation is not None else None,
            profile=delegation.profile if delegation is not None else None,
            **{key: payload.get(key) for key in ("backend", "target", "reason", "class", "eta_s")},
        )

    def _add_milestone(self, task_id: str, message: str) -> None:
        delegation = self.get(task_id)
        if delegation is None:
            return
        milestones = [*delegation.milestones, message][-_MAX_MILESTONES:]
        with self._db:
            self._db.execute(
                "UPDATE delegations SET milestones = ? WHERE task_id = ?",
                (json.dumps(milestones, ensure_ascii=False), task_id),
            )

    async def _reconcile(self, backend: TaskApiBackend) -> None:
        """Adopt the tasks ``backend`` still runs that the store does not know (lost, or kept in memory only)."""
        try:
            async with self._client(backend) as client:
                response = await client.get("/tasks", params={"state": "running"})
            listed = response.json().get("tasks") if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            logger.warning("Could not list the running tasks of %s: %s", backend.name, exc)
            return
        if not isinstance(listed, list):
            logger.warning("Listing the running tasks of %s answered %s", backend.name, response.status_code)
            return
        now = self._clock()
        for item in listed:
            task_id = item.get("task_id") if isinstance(item, dict) else None
            if not isinstance(task_id, str) or self.get(task_id) is not None:
                continue
            if item.get("origin", ORIGIN) != ORIGIN:
                continue  # another client's task
            # No deadline unless known quick: the watchdog would cancel a live task.
            task_class = "quick" if item.get("class") == "quick" else "long"
            with self._db:
                self._db.execute(
                    "INSERT INTO delegations (task_id, text, language, state, posted, created_at, updated_at, kind,"
                    " task_backend, profile, task_class) VALUES (?, ?, ?, 'running', 1, ?, ?, ?, ?, ?, ?)",
                    (
                        task_id,
                        str(item.get("text") or ""),
                        str(item.get("language") or "und"),
                        now,
                        now,
                        item.get("kind") if isinstance(item.get("kind"), str) else None,
                        backend.name,
                        item.get("profile") if isinstance(item.get("profile"), str) else None,
                        task_class,
                    ),
                )
            logger.info("Adopted task %s still running on %s", task_id, backend.name)
            self._follow(task_id)

    async def _delete(self, delegation: Delegation) -> None:
        """Ask the task-API service of ``delegation`` to cancel it, best effort."""
        backend = self._backend_of(delegation)
        if not isinstance(backend, TaskApiBackend):
            return
        task_id = delegation.task_id
        try:
            async with self._client(backend) as client:
                response = await client.delete(f"/tasks/{quote(task_id, safe='')}")
        except httpx.HTTPError as exc:
            logger.warning("Could not cancel delegated request %s on %s: %s", task_id, backend.name, exc)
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
                "UPDATE delegations SET state = ?, outcome = ?, speakable = ?, failure = ?, error = ?, updated_at = ?,"
                " question = NULL, question_id = NULL WHERE task_id = ? AND state = 'running'",
                (state, outcome, speakable, failure, error, self._clock(), task_id),
            )
        if cursor.rowcount != 1:
            return False
        if outcome == "done":
            payload["result"] = {
                "speakable": speakable,
                "details": payload.pop("details", None),
                "details_url": payload.pop("details_url", None),
            }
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
        # A question's announcement carries its request id as task id: only the answer's closes the request.
        if event.correlation_id is None or event.payload.get("task_id", event.correlation_id) != event.correlation_id:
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
