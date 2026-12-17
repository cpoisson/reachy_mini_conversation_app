import asyncio
from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.tasks.manager import TaskManager
from reachy_mini_conversation_app.tools.set_timer import SetTimer
from reachy_mini_conversation_app.tools.core_tools import CURRENT_TOOL_CALL, ToolCall, ToolDependencies
from reachy_mini_conversation_app.tasks.backends.timers import TimerScheduler


def _deps() -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


@pytest.mark.asyncio
async def test_set_timer_waits_then_reports_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """The timer sleeps for the requested time and returns its label."""
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    result = await SetTimer()(_deps(), seconds=90, label="pasta")
    assert slept == [90]
    assert result == {"done": True, "seconds": 90, "label": "pasta"}


@pytest.mark.parametrize("seconds", [0, 3601, "soon", None])
@pytest.mark.asyncio
async def test_set_timer_rejects_bad_durations(seconds: object) -> None:
    """Out-of-range or non-numeric durations return an error at once."""
    result = await SetTimer()(_deps(), seconds=seconds)
    assert "error" in result


def test_set_timer_is_long_running() -> None:
    """Without the app's scheduler the call is answered at once and the result comes back later."""
    assert SetTimer.long_running
    assert SetTimer().runs_in_background(_deps())


@pytest.mark.asyncio
async def test_set_timer_with_the_scheduler_returns_at_once_and_can_replace(monkeypatch: pytest.MonkeyPatch) -> None:
    """The timer goes to the app's scheduler, tied to the tool call; a second call can replace it by label."""
    bus = EventBus()
    seen: list[Event] = []
    bus.subscribe(seen.append)
    timers = TimerScheduler(":memory:", bus)
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), tasks=TaskManager(timers=timers))

    async def no_sleep(_seconds: float) -> None:
        raise AssertionError("set_timer must not wait with the scheduler")

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    first_call, second_call = ToolCall("call-1"), ToolCall("call-2")
    CURRENT_TOOL_CALL.set(first_call)
    first = await SetTimer()(deps, seconds=120, label="pasta")
    CURRENT_TOOL_CALL.set(second_call)
    second = await SetTimer()(deps, seconds=300, label="pasta", replaces="pasta")
    unmatched = await SetTimer()(deps, seconds=60, replaces="eggs")

    assert not SetTimer().runs_in_background(deps)
    assert first_call.handed_off and second_call.handed_off  # the scheduler publishes these calls' outcomes
    assert first["status"] == "scheduled" and first["timer_id"].startswith("timer-")
    assert second["replaced"] == first["timer_id"]
    assert "No running timer matched" in unmatched["note"]
    assert [(e.kind, e.correlation_id) for e in seen[:3]] == [
        ("task.scheduled", "call-1"),
        ("task.scheduled", "call-2"),
        ("task.superseded", "call-1"),
    ]


def test_set_timer_offers_replaces_only_with_the_scheduler() -> None:
    """Without the app's scheduler the model sees the baseline tool; with it, replaces, its hint and the alarm caveat."""
    baseline = SetTimer().spec(_deps())
    deps = ToolDependencies(
        reachy_mini=MagicMock(),
        movement_manager=MagicMock(),
        tasks=TaskManager(timers=TimerScheduler(":memory:", EventBus())),
    )
    with_scheduler = SetTimer().spec(deps)

    assert "replaces" not in baseline["parameters"]["properties"]
    assert baseline["description"] == SetTimer.description
    assert "replaces" in with_scheduler["parameters"]["properties"]
    assert "make it 5 minutes instead" in with_scheduler["description"]
    assert "not an alarm clock" in with_scheduler["description"]
    assert "replaces" not in SetTimer.parameters_schema["properties"]
