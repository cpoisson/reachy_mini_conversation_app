"""Timers kept by the app, outside the realtime session, so a backend or app restart does not lose them.

Timers are stored in SQLite and fired on the app's event loop. Their events carry the ``set_timer`` call id
as correlation: ``task.scheduled``, then one of ``task.done``, ``task.cancelled`` or ``task.superseded``.
On ``task.done`` the handler queues the announcement; the dispatcher's ``announce.heard`` (announced) or a
final ``announce.dropped`` (dropped) closes the timer. A timer that rang while no handler could announce
it stays ``fired`` and is announced by the next handler (see :meth:`TimerScheduler.unannounced`).

Deadlines run on the monotonic clock, so a wall-clock jump (an NTP sync on a robot without a real-time
clock) neither rings a timer early nor makes it look late. Wall time is only stored, to rebuild the
deadlines after an app restart; a jump while running shifts the stored times by the same amount.
Every method runs on the app's event loop.
"""

import time
import uuid
import asyncio
import logging
import sqlite3
from typing import Any, Literal
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Callable

from reachy_mini_conversation_app.events import Event, EventBus


logger = logging.getLogger(__name__)

SOURCE = "timers"
TIMER_TOOL_NAME = "set_timer"
TimerState = Literal["scheduled", "fired", "announced", "dropped", "cancelled", "superseded"]
_KEEP_FINISHED_S = 3600  # finished timers stay visible to task_status for an hour
_MAX_SLEEP_S = 30.0  # recheck at least this often, which also notices wall-clock jumps
_WALL_JUMP_S = 1.0  # a change of the wall-minus-monotonic offset larger than this is a clock jump
# Drops after which nobody will announce the timer; others (restart, shutdown) leave it for the next handler.
_FINAL_DROP_REASONS = {"stale", "expired", "retries_exhausted"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS timers (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    seconds INTEGER NOT NULL,
    due_at REAL NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    state TEXT NOT NULL,
    call_id TEXT,
    superseded_by TEXT
)
"""


@dataclass(frozen=True)
class Timer:
    """One timer; ``due_at``, ``created_at`` and ``updated_at`` are wall-clock times."""

    id: str
    label: str
    seconds: int
    due_at: float
    created_at: float
    updated_at: float
    state: TimerState
    call_id: str | None = None
    superseded_by: str | None = None

    @property
    def correlation_id(self) -> str:
        """The id its events and announcement carry: the set_timer call's, else the timer's own."""
        return self.call_id or self.id

    def result(self) -> dict[str, Any]:
        """Return what the timer reports when it rings, as the baseline set_timer does."""
        return {"done": True, "seconds": self.seconds, "label": self.label}


class TimerScheduler:
    """Store timers in SQLite and publish their lifecycle on the app's event bus."""

    def __init__(
        self,
        path: Path | str,
        bus: EventBus,
        *,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """Open (or create) the timer database at ``path``; ``:memory:`` keeps timers for this run only."""
        self._bus = bus
        self._clock = clock
        self._monotonic = monotonic
        # Created on the main thread, then used only from the event loop's thread.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        # Commits run on the event loop: WAL with NORMAL sync skips the fsync of each one.
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        with self._db:
            self._db.execute(_SCHEMA)
            self._db.execute(
                "DELETE FROM timers WHERE state NOT IN ('scheduled', 'fired') AND updated_at < ?",
                (clock() - _KEEP_FINISHED_S,),
            )
        self._offset = clock() - monotonic()  # wall minus monotonic
        self._deadlines: dict[str, float] = {}  # timer id -> monotonic due time
        rows = self._db.execute("SELECT id, due_at FROM timers WHERE state IN ('scheduled', 'fired')").fetchall()
        for row in rows:
            self._deadlines[row["id"]] = row["due_at"] - self._offset
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._unsubscribe = bus.subscribe(self._on_announcement, {"announce.heard", "announce.dropped"})

    def start(self) -> None:
        """Fire timers as they fall due, on the running loop; does nothing if already started."""
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.get_running_loop().create_task(self._run(), name="timer-scheduler")

    def close(self) -> None:
        """Stop firing and close the database."""
        if self._task is not None:
            self._task.cancel()
        self._unsubscribe()
        self._db.close()

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            try:
                self.fire_due()
                deadlines = [self._deadline(timer) for timer in self._in_state("scheduled")]
                delay = min([*deadlines, self._monotonic() + _MAX_SLEEP_S]) - self._monotonic()
            except sqlite3.Error as exc:
                logger.warning("Timer scheduler failed: %s", exc)
                delay = _MAX_SLEEP_S
            try:
                await asyncio.wait_for(self._wake.wait(), max(delay, 0.0))
            except asyncio.TimeoutError:
                pass

    def schedule(
        self, seconds: int, label: str, *, call_id: str | None = None, replaces: str | None = None
    ) -> tuple[Timer, Timer | None]:
        """Add a timer; ``replaces`` (an active timer's id or label) supersedes that timer. Return both."""
        self._follow_wall_clock()
        now = self._clock()
        old = self.find_active(replaces) if replaces else None
        timer = Timer(
            id=f"timer-{uuid.uuid4().hex[:8]}",
            label=label,
            seconds=seconds,
            due_at=now + seconds,
            created_at=now,
            updated_at=now,
            state="scheduled",
            call_id=call_id,
        )
        with self._db:
            self._db.execute(
                "INSERT INTO timers (id, label, seconds, due_at, created_at, updated_at, state, call_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (timer.id, label, seconds, timer.due_at, now, now, timer.state, call_id),
            )
            if old is not None:
                cursor = self._db.execute(
                    "UPDATE timers SET state = 'superseded', superseded_by = ?, updated_at = ?"
                    " WHERE id = ? AND state = 'scheduled'",
                    (timer.id, now, old.id),
                )
                if cursor.rowcount != 1:
                    old = None
        self._deadlines[timer.id] = self._monotonic() + seconds
        self._publish("task.scheduled", timer, label=label, seconds=seconds, due_at=timer.due_at)
        if old is not None:
            self._publish("task.superseded", old, by=timer.id)
        self._wake.set()
        return timer, old

    def cancel(self, timer_id: str, reason: str = "user") -> Timer | None:
        """Cancel a scheduled timer; return it, or None if it is not scheduled."""
        timer = self.get(timer_id)
        if timer is None or not self._move(timer, "scheduled", "cancelled"):
            return None
        self._publish("task.cancelled", timer, reason=reason)
        self._wake.set()
        return timer

    def fire_due(self) -> list[Timer]:
        """Fire every scheduled timer whose time has come, publishing ``task.done`` for each."""
        self._follow_wall_clock()
        fired: list[Timer] = []
        for timer in self._in_state("scheduled"):
            late_s = self.seconds_past_due(timer)
            if late_s < 0 or not self._move(timer, "scheduled", "fired"):
                continue
            if late_s > 1:
                logger.info("Timer %s fired %.0f s late", timer.id, late_s)
            self._publish("task.done", timer, result=timer.result(), due_at=timer.due_at, late_s=round(late_s, 1))
            fired.append(timer)
        return fired

    def seconds_past_due(self, timer: Timer) -> float:
        """Seconds since ``timer`` was due, on the monotonic clock; negative while it is still running."""
        return self._monotonic() - self._deadline(timer)

    def get(self, timer_id: str) -> Timer | None:
        """Return the timer with this id, in whatever state."""
        row = self._db.execute("SELECT * FROM timers WHERE id = ?", (timer_id,)).fetchone()
        return None if row is None else _timer(row)

    def find_active(self, key: str) -> Timer | None:
        """Return the scheduled timer with id ``key``, else the latest one labelled ``key`` (any case)."""
        active = sorted(self._in_state("scheduled"), key=lambda timer: timer.created_at, reverse=True)
        label = key.strip().casefold()
        return next((t for t in active if t.id == key), None) or next(
            (t for t in active if t.label.casefold() == label), None
        )

    def recent(self) -> list[Timer]:
        """Return the timers still pending and those finished in the last hour, newest first."""
        rows = self._db.execute(
            "SELECT * FROM timers WHERE state IN ('scheduled', 'fired') OR updated_at >= ? ORDER BY created_at DESC",
            (self._clock() - _KEEP_FINISHED_S,),
        ).fetchall()
        return [_timer(row) for row in rows]

    def unannounced(self) -> list[Timer]:
        """Return the timers that rang but were not announced yet, oldest first."""
        return self._in_state("fired")

    def _in_state(self, state: TimerState) -> list[Timer]:
        rows = self._db.execute("SELECT * FROM timers WHERE state = ? ORDER BY due_at", (state,)).fetchall()
        return [_timer(row) for row in rows]

    def _deadline(self, timer: Timer) -> float:
        deadline = self._deadlines.get(timer.id)
        if deadline is None:
            deadline = self._deadlines[timer.id] = timer.due_at - self._offset
        return deadline

    def _follow_wall_clock(self) -> None:
        """After a wall-clock jump, shift the stored due times so a reload after an app restart stays right."""
        offset = self._clock() - self._monotonic()
        jump = offset - self._offset
        if abs(jump) <= _WALL_JUMP_S:
            return
        logger.info("Wall clock jumped by %.0f s; timers keep their monotonic deadlines", jump)
        self._offset = offset
        with self._db:
            self._db.execute(
                "UPDATE timers SET due_at = due_at + ? WHERE state IN ('scheduled', 'fired')",
                (jump,),
            )

    def _move(self, timer: Timer, from_state: TimerState, to_state: TimerState) -> bool:
        """Change the state only if it still is ``from_state``, so a timer fires or closes once."""
        with self._db:
            cursor = self._db.execute(
                "UPDATE timers SET state = ?, updated_at = ? WHERE id = ? AND state = ?",
                (to_state, self._clock(), timer.id, from_state),
            )
        return cursor.rowcount == 1

    def _on_announcement(self, event: Event) -> None:
        if event.correlation_id is None:
            return
        if event.kind == "announce.dropped" and event.payload.get("reason") not in _FINAL_DROP_REASONS:
            return
        row = self._db.execute(
            "SELECT * FROM timers WHERE state = 'fired' AND (call_id = ? OR id = ?)",
            (event.correlation_id, event.correlation_id),
        ).fetchone()
        if row is not None:
            self._move(_timer(row), "fired", "announced" if event.kind == "announce.heard" else "dropped")

    def _publish(self, kind: str, timer: Timer, **payload: Any) -> None:
        self._bus.publish(
            kind,
            SOURCE,
            {
                "call_id": timer.call_id,
                "task_id": timer.id,
                "timer_id": timer.id,
                "name": TIMER_TOOL_NAME,
                "long_running": True,
                **payload,
            },
            correlation_id=timer.correlation_id,
        )


def _timer(row: sqlite3.Row) -> Timer:
    return Timer(**{key: row[key] for key in row.keys()})
