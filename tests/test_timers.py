"""The app-level timer scheduler: firing, reload from its database, cancel, replace, and announcement outcomes."""

import time
import asyncio
from pathlib import Path

import pytest

from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.timers import TimerScheduler


class Clock:
    """A wall clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at a fixed time."""
        self.now = 1_000_000.0

    def __call__(self) -> float:
        """Return the current time."""
        return self.now


def _bus() -> tuple[EventBus, list[Event]]:
    bus = EventBus()
    seen: list[Event] = []
    bus.subscribe(seen.append)
    return bus, seen


def _kinds(events: list[Event]) -> list[str]:
    return [e.kind for e in events]


def test_timer_fires_once_at_its_due_time_with_the_call_correlation() -> None:
    """task.done is published once, when due, correlated with the set_timer call."""
    bus, seen = _bus()
    clock = Clock()
    timers = TimerScheduler(":memory:", bus, clock=clock)
    timer, replaced = timers.schedule(120, "pasta", call_id="call-1")
    assert replaced is None
    assert timers.fire_due() == []

    clock.now += 120
    assert [t.id for t in timers.fire_due()] == [timer.id]
    assert timers.fire_due() == []

    assert _kinds(seen) == ["task.scheduled", "task.done"]
    done = seen[1]
    assert done.correlation_id == "call-1"
    assert done.payload["task_id"] == timer.id
    assert done.payload["result"] == {"done": True, "seconds": 120, "label": "pasta"}
    assert done.payload["late_s"] == 0
    assert [t.id for t in timers.unannounced()] == [timer.id]


def test_a_new_scheduler_on_the_same_database_reloads_pending_timers(tmp_path: Path) -> None:
    """After an app restart, a timer that fell due while the app was down fires at once, with its lateness."""
    path = tmp_path / "timers.sqlite3"
    clock = Clock()
    first = TimerScheduler(path, EventBus(), clock=clock)
    pending, _ = first.schedule(60, "tea", call_id="call-1")
    rang, _ = first.schedule(10, "eggs", call_id="call-2")
    clock.now += 10
    first.fire_due()
    first.close()

    clock.now += 70
    bus, seen = _bus()
    second = TimerScheduler(path, bus, clock=clock)
    assert [t.id for t in second.unannounced()] == [rang.id]
    assert [t.id for t in second.fire_due()] == [pending.id]
    assert seen[-1].payload["late_s"] == 20
    assert {t.id for t in second.unannounced()} == {rang.id, pending.id}


def test_announcement_outcomes_close_the_timer_only_when_final() -> None:
    """Heard: announced. Dropped by a restart: still waiting for the next handler. Dropped as stale: dropped."""
    bus = EventBus()
    clock = Clock()
    timers = TimerScheduler(":memory:", bus, clock=clock)
    heard, _ = timers.schedule(1, "a", call_id="call-1")
    stale, _ = timers.schedule(1, "b", call_id="call-2")
    clock.now += 1
    timers.fire_due()

    bus.publish("announce.heard", "dispatcher", correlation_id="call-1")
    bus.publish("announce.dropped", "dispatcher", {"reason": "restart"}, correlation_id="call-2")
    assert timers.get(heard.id).state == "announced"
    assert timers.get(stale.id).state == "fired"

    bus.publish("announce.dropped", "dispatcher", {"reason": "stale"}, correlation_id="call-2")
    assert timers.get(stale.id).state == "dropped"
    assert timers.unannounced() == []


def test_cancel_publishes_task_cancelled_and_the_timer_never_fires() -> None:
    """A cancelled timer is closed once; cancelling it again finds nothing to cancel."""
    bus, seen = _bus()
    clock = Clock()
    timers = TimerScheduler(":memory:", bus, clock=clock)
    timer, _ = timers.schedule(30, "pasta", call_id="call-1")

    assert timers.cancel(timer.id) is not None
    assert timers.cancel(timer.id) is None
    clock.now += 60
    assert timers.fire_due() == []
    cancelled = seen[-1]
    assert cancelled.kind == "task.cancelled"
    assert cancelled.correlation_id == "call-1"
    assert cancelled.payload["reason"] == "user"


def test_replacing_a_timer_by_label_supersedes_it() -> None:
    """'Make it 5 minutes instead': the old timer is superseded by the new one and never fires."""
    bus, seen = _bus()
    clock = Clock()
    timers = TimerScheduler(":memory:", bus, clock=clock)
    old, _ = timers.schedule(120, "Pasta", call_id="call-1")

    new, replaced = timers.schedule(300, "pasta", call_id="call-2", replaces="pasta")

    assert replaced is not None and replaced.id == old.id
    superseded = seen[-1]
    assert superseded.kind == "task.superseded"
    assert superseded.correlation_id == "call-1"
    assert superseded.payload["by"] == new.id
    assert timers.get(old.id).superseded_by == new.id
    clock.now += 300
    assert [t.id for t in timers.fire_due()] == [new.id]


def test_replacing_by_id_and_an_unknown_replaces() -> None:
    """An exact timer id wins; a replaces matching no running timer adds a timer and supersedes nothing."""
    timers = TimerScheduler(":memory:", EventBus())
    first, _ = timers.schedule(60, "tea")
    second, _ = timers.schedule(60, "tea")

    _, replaced = timers.schedule(90, "tea", replaces=first.id)
    assert replaced is not None and replaced.id == first.id
    _, replaced = timers.schedule(90, "", replaces="timer-nope")
    assert replaced is None
    assert timers.get(second.id).state == "scheduled"


@pytest.mark.asyncio
async def test_started_scheduler_fires_on_the_event_loop() -> None:
    """Once started, the scheduler fires a timer at its due time without being polled."""
    bus, seen = _bus()
    timers = TimerScheduler(":memory:", bus)
    timers.start()
    timer, _ = timers.schedule(1, "short")
    deadline = time.monotonic() + 3
    while "task.done" not in _kinds(seen):
        assert time.monotonic() < deadline, "timer did not fire"
        await asyncio.sleep(0.05)
    assert seen[-1].payload["task_id"] == timer.id
    timers.close()
