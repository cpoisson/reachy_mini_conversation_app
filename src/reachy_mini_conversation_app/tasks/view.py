"""The tasks the web UI lists: timers, delegated requests and long-running tools, followed on the event bus.

A task is keyed by its correlation id (the tool call's id). It is in progress until its terminal ``task.*``
event, then done; the ``announce.*`` events that follow set its outcome. Done tasks stay for an hour, at most
``MAX_DONE`` of them. The deletion of an unheard announcement's item from the conversation (``conv.item_*``)
joins its task's timeline. The task manager seeds the timers and delegated requests its backends still hold, so
the list survives an app restart; long tools the background tool manager runs are known from their events only. Events arrive on the bus loop and snapshots are read from the /rpc thread, hence the lock.
"""

import time
import threading
from typing import Any, Literal
from dataclasses import field, asdict, dataclass
from collections.abc import Callable

from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.tasks.manager import TaskManager
from reachy_mini_conversation_app.tasks.backends.timers import SOURCE as TIMERS_SOURCE
from reachy_mini_conversation_app.tasks.backends.timers import TIMER_TOOL_NAME, Timer
from reachy_mini_conversation_app.tasks.backends.task_api import SOURCE as DELEGATE_SOURCE
from reachy_mini_conversation_app.tasks.backends.task_api import DELEGATE_TOOL_NAME, Delegation


TaskKind = Literal["timer", "delegate", "tool"]
TaskState = Literal["running", "sent", "routed"]
# "done": finished with no announcement to follow (dispatcher off), or one a store does not say was heard.
Outcome = Literal["queued", "announcing", "cut_off", "heard", "dropped", "cancelled", "failed", "done"]

MAX_DONE = 20
_KEEP_DONE_S = 3600  # 1 hour
_MAX_TIMELINE = 40
_MAX_REQUESTED = 50  # calls requested but not accepted yet, whose arguments name the task
_MAX_ANNOUNCEMENTS = 100  # announcement item ids remembered, to place the deletion of their conversation items
_ITEM_EVENTS = {"conv.item_deleted", "conv.item_delete_failed"}
_FINAL_OUTCOMES = {"cancelled", "failed"}  # what the announcement events that follow do not change


@dataclass
class Task:
    """One task as the panel shows it; times are wall-clock seconds."""

    id: str
    kind: TaskKind
    name: str
    label: str
    task_id: str
    started_at: float
    state: TaskState = "running"
    due_at: float | None = None
    backend: str | None = None
    target: str | None = None
    task_backend: str | None = None  # the backend a delegated request went to, and its profile
    profile: str | None = None
    task_class: str | None = None  # quick or long, as routed
    progress: str | None = None
    milestone: str | None = None  # the last one
    question: str | None = None  # waiting for the user's answer
    finished_at: float | None = None
    outcome: Outcome | None = None
    reason: str | None = None
    result: str | None = None
    timeline: list[dict[str, Any]] = field(default_factory=list)


class TaskView:
    """Keep the tasks in progress and those done in the last hour, from the event bus."""

    def __init__(
        self,
        bus: EventBus,
        *,
        tasks: TaskManager | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Seed the tasks from the task manager's backends, then follow ``bus``."""
        self._clock = clock
        self._lock = threading.Lock()
        self._tasks: dict[str, Task] = {}
        self._requested: dict[str, dict[str, Any]] = {}
        self._announcements: dict[str, str] = {}  # announcement item id -> correlation id
        # Called after each change, from the thread that published the event.
        self.on_change: Callable[[], None] | None = None
        for stored in reversed(tasks.recent() if tasks is not None else []):
            self._add(_timer_task(stored) if isinstance(stored, Timer) else _delegation_task(stored))
        self._prune()
        bus.subscribe(self._on_event)

    def snapshot(self) -> dict[str, Any]:
        """Return ``now`` (wall clock) and the tasks, in progress first, each group newest first."""
        with self._lock:
            self._prune()
            tasks = sorted(
                self._tasks.values(),
                key=lambda task: (task.finished_at is None, task.finished_at or task.started_at),
                reverse=True,
            )
            return {"now": self._clock(), "tasks": [asdict(task) for task in tasks]}

    def _on_event(self, event: Event) -> None:
        with self._lock:
            if event.kind in _ITEM_EVENTS:
                correlation_id = self._announcements.get(str(event.payload.get("announce_item_id")))
            elif event.kind.startswith(("tool.", "task.", "announce.")):
                correlation_id = event.correlation_id
            else:
                return
            changed = correlation_id is not None and self._apply(event, correlation_id)
        if changed and self.on_change is not None:
            self.on_change()

    def _add(self, task: Task) -> None:
        self._tasks[task.id] = task

    def _apply(self, event: Event, correlation_id: str) -> bool:
        kind, payload = event.kind, event.payload
        if kind == "tool.requested":
            args = payload.get("args")
            self._requested[correlation_id] = args if isinstance(args, dict) else {}
            while len(self._requested) > _MAX_REQUESTED:
                self._requested.pop(next(iter(self._requested)))
            return False
        if kind.startswith("announce.") and isinstance(payload.get("item_id"), str):
            self._announcements[payload["item_id"]] = correlation_id
            while len(self._announcements) > _MAX_ANNOUNCEMENTS:
                self._announcements.pop(next(iter(self._announcements)))
        task = self._tasks.get(correlation_id)
        if task is None:
            task = self._new_task(event, correlation_id)
            if task is None:
                return False
            self._add(task)
        task.timeline = [*task.timeline[-(_MAX_TIMELINE - 1) :], {"kind": kind, "at": event.ts_wall}]
        if kind == "task.scheduled":
            task.task_id = str(payload.get("timer_id") or task.task_id)
            task.label = str(payload.get("label") or task.label)
            task.due_at = _number(payload.get("due_at"))
        elif kind in ("task.assigned", "task.routed"):
            # The task manager's choice of backend, then the task-API service's routing.
            task.state = "routed"
            if kind == "task.routed":
                task.backend = _text(payload.get("backend")) or task.backend
                task.target = _text(payload.get("target")) or task.target
            task.task_backend = _text(payload.get("task_backend")) or task.task_backend
            task.profile = _text(payload.get("profile")) or task.profile
            task.task_class = _text(payload.get("class")) or task.task_class
        elif kind == "task.progress":
            if payload.get("milestone"):
                task.milestone = _text(payload.get("message")) or task.milestone
            else:
                task.progress = _text(payload.get("message")) or task.progress
        elif kind == "task.input_required":
            task.question = _text(payload.get("question"))
        elif kind == "task.input_resolved":
            task.question = None
        elif kind in ("task.done", "task.failed", "task.cancelled", "task.superseded"):
            if task.finished_at is not None:
                return True
            task.finished_at = event.ts_wall
            task.question = None
            self._finish(task, event)
            self._prune()
        elif kind == "task.withdrawn":
            superseded = payload.get("reason") == "superseded"
            task.outcome, task.reason = ("dropped", "superseded") if superseded else ("cancelled", None)
        elif kind.startswith("announce.") and task.finished_at is not None and task.outcome not in _FINAL_OUTCOMES:
            # A delegated request's question is announced under its own id: it says nothing of the answer's fate.
            if task.kind != "delegate" or payload.get("task_id") in (None, task.task_id):
                self._announce(task, kind, payload)
        return True

    def _new_task(self, event: Event, correlation_id: str) -> Task | None:
        """Return a task for the first event of a call: its acceptance, or a timer scheduled without one."""
        payload = event.payload
        name = str(payload.get("name") or "")
        if event.kind == "tool.accepted":
            args = self._requested.pop(correlation_id, {})
            kind = _kind(name)
            if kind == "tool" and not payload.get("long_running"):
                return None
            task = Task(
                id=correlation_id,
                kind=kind,
                name=name,
                label=str(args.get("task" if kind == "delegate" else "label") or ""),
                task_id=str(payload.get("task_id") or correlation_id),
                started_at=event.ts_wall,
                state="sent" if kind == "delegate" else "running",
            )
            seconds = _number(args.get("seconds"))
            if kind == "timer" and seconds is not None:
                task.due_at = event.ts_wall + seconds  # the baseline set_timer sleeps; the scheduler sets its own
            return task
        if event.kind == "task.scheduled":
            return Task(id=correlation_id, kind="timer", name=name, label="", task_id="", started_at=event.ts_wall)
        return None

    def _finish(self, task: Task, event: Event) -> None:
        payload = event.payload
        # The scheduler and the delegation client hand their results to the dispatcher.
        announced = event.source in (TIMERS_SOURCE, DELEGATE_SOURCE)
        if event.kind == "task.done":
            task.outcome = "queued" if announced else "done"
            result = payload.get("result")
            if task.kind == "delegate" and isinstance(result, dict):
                task.result = _text(result.get("speakable"))
        elif event.kind == "task.failed":
            task.outcome, task.reason = "failed", _text(payload.get("failure")) or "error"
            task.result = _text(payload.get("speakable"))
        elif event.kind == "task.cancelled":
            task.outcome = "cancelled"
        else:
            task.outcome, task.reason = "dropped", "superseded"

    def _announce(self, task: Task, kind: str, payload: dict[str, Any]) -> None:
        if kind == "announce.queued":
            task.outcome, task.reason = "queued", None
        elif kind == "announce.sent":
            task.outcome = "announcing"
        elif kind == "announce.heard":
            task.outcome = "heard"
        elif kind == "announce.interrupted" and payload.get("requeued"):
            task.outcome = "cut_off"
        elif kind == "announce.dropped":
            task.outcome, task.reason = "dropped", _text(payload.get("reason"))

    def _prune(self) -> None:
        """Forget the tasks done over an hour ago, and all but the newest ``MAX_DONE`` done ones."""
        done = sorted(
            (task for task in self._tasks.values() if task.finished_at is not None),
            key=lambda task: task.finished_at or 0.0,
            reverse=True,
        )
        oldest = self._clock() - _KEEP_DONE_S
        for index, task in enumerate(done):
            if index >= MAX_DONE or (task.finished_at or 0.0) < oldest:
                del self._tasks[task.id]


def _kind(name: str) -> TaskKind:
    if name == TIMER_TOOL_NAME:
        return "timer"
    return "delegate" if name == DELEGATE_TOOL_NAME else "tool"


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _timer_task(timer: Timer) -> Task:
    task = Task(
        id=timer.correlation_id,
        kind="timer",
        name=TIMER_TOOL_NAME,
        label=timer.label,
        task_id=timer.id,
        started_at=timer.created_at,
        due_at=timer.due_at,
    )
    if timer.state == "scheduled":
        return task
    task.finished_at = timer.due_at if timer.state in ("fired", "announced", "dropped") else timer.updated_at
    if timer.state == "fired":
        task.outcome = "queued"
    elif timer.state == "announced":
        task.outcome = "heard"
    elif timer.state == "cancelled":
        task.outcome = "cancelled"
    else:
        task.outcome = "dropped"
        task.reason = "superseded" if timer.state == "superseded" else None
    return task


def _delegation_task(delegation: Delegation) -> Task:
    task = Task(
        id=delegation.task_id,
        kind="delegate",
        name=DELEGATE_TOOL_NAME,
        label=delegation.text,
        task_id=delegation.task_id,
        started_at=delegation.created_at,
        state="routed" if delegation.task_backend else "sent",
        task_backend=delegation.task_backend,
        profile=delegation.profile,
        task_class=delegation.task_class,
        milestone=delegation.milestones[-1] if delegation.milestones else None,
        question=delegation.question,
    )
    if delegation.state == "running":
        return task
    task.finished_at = delegation.updated_at
    task.result = delegation.speakable
    if delegation.outcome == "failed":
        task.outcome, task.reason = "failed", delegation.failure or "error"
    elif delegation.outcome == "cancelled":
        task.outcome = "cancelled"
    elif delegation.outcome == "superseded":
        task.outcome, task.reason = "dropped", "superseded"
    else:
        # A closed answer was heard, dropped or withdrawn: the store does not say which.
        task.outcome = "queued" if delegation.state == "finished" else "done"
    return task
