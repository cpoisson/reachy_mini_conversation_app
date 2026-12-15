"""In-process event bus and JSONL trace."""

import json
import asyncio
import threading
from pathlib import Path

import pytest

from reachy_mini_conversation_app.events import Event, EventBus, JsonlTrace


def test_subscribers_get_the_kinds_they_asked_for() -> None:
    """A kind filter limits delivery; no filter means every event."""
    bus = EventBus(clock=lambda: 5.0, wall_clock=lambda: 1700000000.0)
    everything: list[Event] = []
    tools: list[Event] = []
    bus.subscribe(everything.append)
    unsubscribe = bus.subscribe(tools.append, {"tool.requested"})

    bus.publish("tool.requested", "handler", {"call_id": "c1"}, correlation_id="c1")
    bus.publish("conv.user_speaking", "handler", {"on": True})
    unsubscribe()
    bus.publish("tool.requested", "handler", {"call_id": "c2"})

    assert [e.kind for e in everything] == ["tool.requested", "conv.user_speaking", "tool.requested"]
    assert [e.payload["call_id"] for e in tools] == ["c1"]
    assert (tools[0].ts_mono, tools[0].ts_wall, tools[0].correlation_id) == (5.0, 1700000000.0, "c1")


def test_a_failing_subscriber_does_not_stop_the_others() -> None:
    """One broken subscriber is logged and skipped."""
    bus = EventBus()
    seen: list[Event] = []

    def broken(event: Event) -> None:
        raise ValueError("boom")

    bus.subscribe(broken)
    bus.subscribe(seen.append)
    bus.publish("task.done", "tool_manager")
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_publishing_from_another_thread_delivers_on_the_loop() -> None:
    """Events published off the loop thread are handed to subscribers on the loop thread."""
    bus = EventBus()
    bus.bind_loop(asyncio.get_running_loop())
    delivered_on: list[int] = []
    received = asyncio.Event()

    def on_event(event: Event) -> None:
        delivered_on.append(threading.get_ident())
        received.set()

    bus.subscribe(on_event)
    worker = threading.Thread(target=lambda: bus.publish("notification", "rpc", {"title": "hi"}))
    worker.start()
    worker.join()
    await asyncio.wait_for(received.wait(), 1.0)
    assert delivered_on == [threading.get_ident()]


def test_trace_writes_one_event_per_line(tmp_path: Path) -> None:
    """The trace holds the contract shape, one JSON object per line."""
    bus = EventBus(clock=lambda: 12.5, wall_clock=lambda: 1700000000.0)
    trace = JsonlTrace(tmp_path / "trace" / "events.jsonl")
    bus.subscribe(trace)
    bus.publish("tool.requested", "handler", {"call_id": "c1", "args": {"seconds": 5}}, correlation_id="c1")
    bus.publish("announce.queued", "dispatcher", {"item_id": "i1"}, priority="high", expires_at=20.0)
    trace.close()

    lines = (tmp_path / "trace" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    first, second = (json.loads(line) for line in lines)
    assert set(first) == {"id", "kind", "source", "ts", "correlation_id", "priority", "expires_at", "payload"}
    assert first["ts"] == {"mono": 12.5, "wall": 1700000000.0}
    assert (first["kind"], first["payload"]["args"], first["priority"]) == ("tool.requested", {"seconds": 5}, "normal")
    assert (second["priority"], second["expires_at"]) == ("high", 20.0)
