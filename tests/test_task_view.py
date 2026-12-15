"""The tasks the web UI lists, built from event-bus lifecycles and seeded from the stores after a restart."""

import asyncio
from typing import Any
from pathlib import Path
from collections.abc import Callable

import pytest

from tests.fake_decision_backend import FakeDecisionBackend
from reachy_mini_conversation_app.events import EventBus
from reachy_mini_conversation_app.timers import TimerScheduler
from reachy_mini_conversation_app.task_view import MAX_DONE, TaskView
from reachy_mini_conversation_app.delegation import DelegationClient
from reachy_mini_conversation_app.task_manager import TaskManager


class Clock:
    """Wall and monotonic clocks the test moves by hand."""

    def __init__(self) -> None:
        """Start at fixed times."""
        self.wall = 1_000_000.0
        self.mono = 500.0

    def __call__(self) -> float:
        """Return the wall time."""
        return self.wall

    def monotonic(self) -> float:
        """Return the monotonic time."""
        return self.mono

    def advance(self, seconds: float) -> None:
        """Let time pass."""
        self.wall += seconds
        self.mono += seconds


@pytest.fixture
def clock() -> Clock:
    """Provide the test clock."""
    return Clock()


@pytest.fixture
def bus(clock: Clock) -> EventBus:
    """Provide a bus stamping events with the test clock."""
    return EventBus(clock=clock.monotonic, wall_clock=clock)


def _call(bus: EventBus, call_id: str, name: str, args: dict[str, Any], *, long_running: bool) -> None:
    """Publish what the handler and the tool manager publish when a tool call starts."""
    bus.publish("tool.requested", "handler", {"call_id": call_id, "name": name, "args": args}, correlation_id=call_id)
    payload = {"call_id": call_id, "task_id": call_id, "name": name, "long_running": long_running}
    bus.publish("tool.accepted", "tool_manager", payload, correlation_id=call_id)


def _announce(bus: EventBus, call_id: str, kind: str, **payload: Any) -> None:
    bus.publish(f"announce.{kind}", "dispatcher", payload, correlation_id=call_id)


def _tasks(view: TaskView) -> list[dict[str, Any]]:
    return list(view.snapshot()["tasks"])


def _only(view: TaskView) -> dict[str, Any]:
    tasks = _tasks(view)
    assert len(tasks) == 1
    return tasks[0]


def test_scheduled_timer_counts_down_then_its_announcement_is_cut_off_and_heard(bus: EventBus, clock: Clock) -> None:
    """With the scheduler: in progress with its due time, then queued, announcing, cut off and heard."""
    timers = TimerScheduler(":memory:", bus, clock=clock, monotonic=clock.monotonic)
    view = TaskView(bus, tasks=TaskManager(timers=timers), clock=clock)
    _call(bus, "call-1", "set_timer", {"seconds": 300, "label": "pasta"}, long_running=False)
    timer, _ = timers.schedule(300, "pasta", call_id="call-1")

    task = _only(view)
    assert task["kind"] == "timer" and task["label"] == "pasta" and task["state"] == "running"
    assert task["task_id"] == timer.id and task["due_at"] == clock.wall + 300 and task["finished_at"] is None

    clock.advance(300)
    timers.fire_due()
    assert _only(view)["outcome"] == "queued" and _only(view)["finished_at"] == clock.wall
    _announce(bus, "call-1", "queued")
    _announce(bus, "call-1", "sent")
    assert _only(view)["outcome"] == "announcing"
    _announce(bus, "call-1", "interrupted", reason="playback_interrupted", requeued=True)
    assert _only(view)["outcome"] == "cut_off"
    _announce(bus, "call-1", "sent")
    _announce(bus, "call-1", "heard")

    task = _only(view)
    assert task["outcome"] == "heard"
    assert [entry["kind"] for entry in task["timeline"]] == [
        "tool.accepted",
        "task.scheduled",
        "task.done",
        "announce.queued",
        "announce.sent",
        "announce.interrupted",
        "announce.sent",
        "announce.heard",
    ]
    assert task["timeline"][2]["at"] - task["timeline"][0]["at"] == 300


def test_announcement_cut_unheard_then_settled_by_a_reply_is_heard_with_its_item_deletion(
    bus: EventBus, clock: Clock
) -> None:
    """Cut before heard, its item deleted from the conversation, then told in a reply: Heard, deletion in the timeline."""
    view = TaskView(bus, clock=clock)
    _call(bus, "call-1", "delegate", {"task": "Capital of Australia?"}, long_running=False)
    bus.publish("task.done", "delegate", {"result": {"speakable": "Canberra."}}, correlation_id="call-1")
    _announce(bus, "call-1", "queued", item_id="ann-1")
    _announce(bus, "call-1", "sent", item_id="ann-1")
    _announce(bus, "call-1", "interrupted", item_id="ann-1", reason="cut_before_heard", requeued=True)
    bus.publish("conv.item_deleted", "handler", {"item_id": "item-9", "announce_item_id": "ann-1"})
    bus.publish("conv.item_deleted", "handler", {"item_id": "item-8", "announce_item_id": "unknown"})
    assert _only(view)["outcome"] == "cut_off"
    _announce(bus, "call-1", "heard", item_id="ann-1", via="user_turn", by="resp-2")

    task = _only(view)
    assert task["outcome"] == "heard"
    assert [entry["kind"] for entry in task["timeline"]][-3:] == [
        "announce.interrupted",
        "conv.item_deleted",
        "announce.heard",
    ]


def test_timer_with_the_dispatcher_off_is_a_long_running_tool_that_ends_done(bus: EventBus, clock: Clock) -> None:
    """The baseline set_timer: due time from its arguments, then Done, as no announcement follows."""
    view = TaskView(bus, clock=clock)
    _call(bus, "call-1", "set_timer", {"seconds": 60, "label": "tea"}, long_running=True)
    assert _only(view)["due_at"] == clock.wall + 60
    clock.advance(60)
    bus.publish("task.done", "tool_manager", {"result": {"done": True}}, correlation_id="call-1")

    task = _only(view)
    assert (task["kind"], task["label"], task["outcome"]) == ("timer", "tea", "done")


def test_tools_that_return_at_once_are_not_tasks(bus: EventBus, clock: Clock) -> None:
    """A tool answered in the same turn (move_head) is not listed and changes nothing."""
    changes: list[None] = []
    view = TaskView(bus, clock=clock)
    view.on_change = lambda: changes.append(None)
    _call(bus, "call-1", "move_head", {"direction": "left"}, long_running=False)
    bus.publish("task.done", "tool_manager", {"result": {}}, correlation_id="call-1")
    assert _tasks(view) == [] and changes == []


def test_long_running_tool_is_listed_by_name_and_can_fail(bus: EventBus, clock: Clock) -> None:
    """Another long-running tool: its name as label, Failed with the error category."""
    view = TaskView(bus, clock=clock)
    _call(bus, "call-1", "search_web", {"query": "x"}, long_running=True)
    assert _only(view)["kind"] == "tool" and _only(view)["label"] == ""
    bus.publish("task.failed", "tool_manager", {"error": "boom"}, correlation_id="call-1")
    assert (_only(view)["outcome"], _only(view)["reason"]) == ("failed", "error")


def test_delegate_without_a_decision_backend_fails(bus: EventBus, clock: Clock) -> None:
    """The delegate tool's own error (no backend configured) ends the task as Failed."""
    view = TaskView(bus, clock=clock)
    _call(bus, "call-1", "delegate", {"task": "Weather in Paris?"}, long_running=False)
    bus.publish(
        "task.failed", "tool_manager", {"error": "No decision backend is configured."}, correlation_id="call-1"
    )
    task = _only(view)
    assert (task["kind"], task["label"], task["outcome"], task["reason"]) == (
        "delegate",
        "Weather in Paris?",
        "failed",
        "error",
    )


async def _until(condition: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "condition not met in time"
        await asyncio.sleep(0.01)


def _client(path: Path | str, bus: EventBus, backend: FakeDecisionBackend) -> DelegationClient:
    return DelegationClient(path, bus, backend.backends(), transport=backend.transport, retry_delays_s=(0.0,))


@pytest.mark.asyncio
async def test_delegated_request_is_routed_reports_progress_then_its_answer_is_dropped_stale(tmp_path: Path) -> None:
    """Routed to its backend, then with the service's, the last progress message, the answer, Dropped · stale."""
    backend = FakeDecisionBackend()
    bus = EventBus()
    bus.bind_loop(asyncio.get_running_loop())
    client = _client(tmp_path / "timers.sqlite3", bus, backend)
    view = TaskView(bus, tasks=TaskManager(delegation=client))
    _call(bus, "call-1", "delegate", {"task": "Capital of Australia?"}, long_running=False)
    client.submit("call-1", "Capital of Australia?", "en", backend="task-api")
    assert (_only(view)["state"], _only(view)["task_backend"]) == ("routed", "task-api")
    await _until(lambda: "call-1" in backend.tasks)

    backend.emit("call-1", "routed", backend="stub", target="echo", reason="test")
    backend.emit("call-1", "progress", message="looking it up", fraction=None)
    await _until(lambda: _only(view)["progress"] == "looking it up")
    task = _only(view)
    assert (task["state"], task["backend"], task["target"]) == ("routed", "stub", "echo")

    backend.emit("call-1", "done", result={"speakable": "Canberra.", "details": None})
    await _until(lambda: _only(view)["finished_at"] is not None)
    assert (_only(view)["outcome"], _only(view)["result"]) == ("queued", "Canberra.")
    _announce(bus, "call-1", "dropped", reason="stale")
    assert (_only(view)["outcome"], _only(view)["reason"]) == ("dropped", "stale")
    client.close()


def test_failed_or_withdrawn_request_keeps_its_outcome_through_the_announcement(bus: EventBus, clock: Clock) -> None:
    """Failed with its category stays Failed once announced; an answer withdrawn before it is spoken is Cancelled."""
    view = TaskView(bus, clock=clock)
    _call(bus, "call-1", "delegate", {"task": "a"}, long_running=False)
    bus.publish(
        "task.failed",
        "delegate",
        {"failure": "unreachable", "speakable": "I can't reach it."},
        correlation_id="call-1",
    )
    _announce(bus, "call-1", "heard")
    _call(bus, "call-2", "delegate", {"task": "b"}, long_running=False)
    bus.publish("task.done", "delegate", {"result": {"speakable": "B."}}, correlation_id="call-2")
    bus.publish("task.withdrawn", "delegate", {"reason": "cancelled"}, correlation_id="call-2")
    _announce(bus, "call-2", "dropped", reason="cancelled")

    by_id = {task["id"]: task for task in _tasks(view)}
    assert (by_id["call-1"]["outcome"], by_id["call-1"]["reason"]) == ("failed", "unreachable")
    assert by_id["call-1"]["result"] == "I can't reach it."
    assert by_id["call-2"]["outcome"] == "cancelled"


def test_replaced_timer_is_dropped_as_superseded(bus: EventBus, clock: Clock) -> None:
    """The timer a correction replaces moves to Done as Dropped · superseded."""
    timers = TimerScheduler(":memory:", bus, clock=clock, monotonic=clock.monotonic)
    view = TaskView(bus, tasks=TaskManager(timers=timers), clock=clock)
    _call(bus, "call-1", "set_timer", {"seconds": 300, "label": "pasta"}, long_running=False)
    timers.schedule(300, "pasta", call_id="call-1")
    clock.advance(1)
    _call(bus, "call-2", "set_timer", {"seconds": 600, "label": "pasta"}, long_running=False)
    timers.schedule(600, "pasta", call_id="call-2", replaces="pasta")

    in_progress, done = _tasks(view)
    assert in_progress["id"] == "call-2" and in_progress["finished_at"] is None
    assert (done["id"], done["outcome"], done["reason"]) == ("call-1", "dropped", "superseded")


@pytest.mark.asyncio
async def test_an_app_restart_lists_the_tasks_the_stores_still_hold(tmp_path: Path, clock: Clock) -> None:
    """Timers (running, rung, heard) and a request awaiting its announcement come back from the stores."""
    path = tmp_path / "timers.sqlite3"
    bus = EventBus(clock=clock.monotonic, wall_clock=clock)
    bus.bind_loop(asyncio.get_running_loop())
    timers = TimerScheduler(path, bus, clock=clock, monotonic=clock.monotonic)
    timers.schedule(60, "heard", call_id="call-1")
    timers.schedule(120, "rung", call_id="call-2")
    timers.schedule(900, "running", call_id="call-3")
    clock.advance(60)
    timers.fire_due()
    _announce(bus, "call-1", "heard")
    clock.advance(60)
    timers.fire_due()
    backend = FakeDecisionBackend()
    client = _client(path, bus, backend)
    client.submit("call-4", "Capital of Australia?", "en", backend="task-api")
    await _until(lambda: "call-4" in backend.tasks)
    backend.emit("call-4", "done", result={"speakable": "Canberra.", "details": None})
    await _until(lambda: (request := client.get("call-4")) is not None and request.state == "finished")
    client.close()
    timers.close()

    restarted = EventBus(clock=clock.monotonic, wall_clock=clock)
    view = TaskView(
        restarted,
        tasks=TaskManager(
            timers=TimerScheduler(path, restarted, clock=clock, monotonic=clock.monotonic),
            delegation=_client(path, restarted, backend),
        ),
        clock=clock,
    )

    by_id = {task["id"]: task for task in _tasks(view)}
    assert by_id["call-3"]["finished_at"] is None and by_id["call-3"]["label"] == "running"
    assert by_id["call-1"]["outcome"] == "heard"
    assert by_id["call-2"]["outcome"] == "queued"
    assert (by_id["call-4"]["kind"], by_id["call-4"]["outcome"], by_id["call-4"]["result"]) == (
        "delegate",
        "queued",
        "Canberra.",
    )
    assert [task["id"] for task in _tasks(view)][0] == "call-3"  # in progress first


def test_done_keeps_the_newest_twenty_for_an_hour(bus: EventBus, clock: Clock) -> None:
    """Done is capped at MAX_DONE, newest first, and forgets tasks finished over an hour ago."""
    view = TaskView(bus, clock=clock)
    for index in range(MAX_DONE + 5):
        _call(bus, f"call-{index}", "search_web", {}, long_running=True)
        clock.advance(1)
        bus.publish("task.done", "tool_manager", {"result": {}}, correlation_id=f"call-{index}")

    ids = [task["id"] for task in _tasks(view)]
    assert ids == [f"call-{index}" for index in range(MAX_DONE + 4, 4, -1)]
    clock.advance(3601)
    assert _tasks(view) == []


def test_delegated_request_shows_its_backend_and_question_and_a_dropped_question_leaves_its_outcome(
    bus: EventBus, clock: Clock
) -> None:
    """task.assigned names the backend; a question shows until resolved; its own announcement's fate is not the task's."""
    view = TaskView(bus, clock=clock)
    _call(bus, "call-1", "delegate", {"task": "Book a table"}, long_running=False)
    payload = {"call_id": "call-1", "task_id": "call-1", "name": "delegate"}
    bus.publish(
        "task.assigned",
        "delegate",
        {**payload, "task_backend": "gateway", "profile": "research", "type": "task-api", "class": None},
        correlation_id="call-1",
    )
    bus.publish("task.input_required", "delegate", {**payload, "question": "How many?"}, correlation_id="call-1")
    task = _only(view)
    assert (task["state"], task["task_backend"], task["profile"], task["question"]) == (
        "routed",
        "gateway",
        "research",
        "How many?",
    )
    bus.publish("task.input_resolved", "delegate", {**payload, "request_id": "q1"}, correlation_id="call-1")
    assert _only(view)["question"] is None

    bus.publish("task.done", "delegate", {**payload, "result": {"speakable": "Booked."}}, correlation_id="call-1")
    _announce(bus, "call-1", "dropped", task_id="q1", reason="invalid")
    assert _only(view)["outcome"] == "queued"
    _announce(bus, "call-1", "heard", task_id="call-1")
    assert _only(view)["outcome"] == "heard"
