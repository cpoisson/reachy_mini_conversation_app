"""The announcement dispatcher wired to the real handler and response sender, against a scripted server."""

import json
import time
import base64
import asyncio
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock
from collections.abc import Callable, AsyncIterator

import numpy as np
import pytest

from tests.fake_decision_backend import FakeDecisionBackend
import reachy_mini_conversation_app.console as console_mod
import reachy_mini_conversation_app.huggingface_realtime as hf_mod
from reachy_mini_conversation_app.tools import core_tools
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.events import Event, EventBus, JsonlTrace
from reachy_mini_conversation_app.timers import TimerScheduler
from reachy_mini_conversation_app.console import LocalStream
from reachy_mini_conversation_app.delegation import DelegationClient
from reachy_mini_conversation_app.task_manager import TaskManager
from reachy_mini_conversation_app.task_backends import Rule, TasksConfig
from reachy_mini_conversation_app.tools.delegate import Delegate
from reachy_mini_conversation_app.tools.set_timer import SetTimer
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies
from reachy_mini_conversation_app.tools.task_status import TaskStatus
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tools.background_tool_manager import (
    ToolState,
    ToolNotification,
    BackgroundToolManager,
)


class ScriptedServer:
    """A realtime connection whose server events the test scripts; it answers response.create like s2s does."""

    def __init__(self) -> None:
        """Start with no response active."""
        self._events: asyncio.Queue[SimpleNamespace | None] = asyncio.Queue()
        self.creates: list[dict[str, Any]] = []
        self.active: SimpleNamespace | None = None
        self.before_create: Callable[[], None] | None = None
        self.deleted: list[str] = []
        self.delete_error: str | None = None
        self._count = 0
        self.session = SimpleNamespace(update=AsyncMock())
        self.input_audio_buffer = SimpleNamespace(append=AsyncMock())
        self.conversation = SimpleNamespace(item=SimpleNamespace(create=AsyncMock(), delete=self._delete))
        self.response = SimpleNamespace(create=self._create, cancel=AsyncMock())

    async def _create(self, **kwargs: Any) -> None:
        self.creates.append(kwargs)
        if self.before_create is not None:
            self.before_create()
            self.before_create = None
        if self.active is not None:
            self.push("error", error=SimpleNamespace(code="conversation_already_has_active_response", message="busy"))
            return
        self.start_response((kwargs.get("response") or {}).get("metadata"))

    async def _delete(self, *, item_id: str, event_id: str) -> None:
        if self.delete_error is not None:
            error = SimpleNamespace(code=self.delete_error, message="not found", event_id=event_id)
            self.push("error", error=error)
            return
        self.deleted.append(item_id)
        self.push("conversation.item.deleted", item_id=item_id)

    def push(self, event_type: str, **fields: Any) -> None:
        """Send one server event to the handler."""
        self._events.put_nowait(SimpleNamespace(type=event_type, **fields))

    def start_response(self, metadata: dict[str, str] | None = None) -> str:
        """Start a response, as the server does for a user turn or an accepted create."""
        self._count += 1
        self.active = SimpleNamespace(id=f"resp-{self._count}", metadata=metadata, status="in_progress")
        self.push("response.created", response=self.active)
        return str(self.active.id)

    def finish_response(self, status: str = "completed") -> None:
        """End the active response."""
        assert self.active is not None
        response = SimpleNamespace(id=self.active.id, metadata=self.active.metadata, status=status)
        self.active = None
        self.push("response.done", response=response)

    def user_turn_starts(self) -> None:
        """Start a user turn; with interrupt_response on, the server cancels its response."""
        self.push("input_audio_buffer.speech_started")
        if self.active is not None:
            self.finish_response("cancelled")

    def user_turn_ends(self, transcript: str = "what time is it") -> None:
        """End the user turn and deliver its transcript."""
        self.push("input_audio_buffer.speech_stopped")
        self.push("conversation.item.input_audio_transcription.completed", transcript=transcript, item_id="turn")

    def close(self) -> "asyncio.Future[None]":
        """End the session; awaitable, like the connection's close."""
        self._events.put_nowait(None)
        closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        closed.set_result(None)
        return closed

    def __aiter__(self) -> "ScriptedServer":
        """Iterate over the scripted events."""
        return self

    async def __anext__(self) -> SimpleNamespace:
        """Return the next scripted event."""
        event = await self._events.get()
        if event is None:
            raise StopAsyncIteration
        return event


def _client(server: ScriptedServer) -> Any:
    @asynccontextmanager
    async def connect(**_kwargs: Any) -> AsyncIterator[ScriptedServer]:
        yield server

    return SimpleNamespace(realtime=SimpleNamespace(connect=connect))


def _configure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dispatcher on with a 50 ms quiet gap, in a conversation too; no instructions, tools specs, greeting or gestures."""
    monkeypatch.setattr(config, "ANNOUNCEMENT_DISPATCHER_ENABLED", True)
    monkeypatch.setattr(config, "ANNOUNCEMENT_QUIET_GAP_MS", 50)
    monkeypatch.setattr(config, "ANNOUNCEMENT_CONVERSATION_GAP_MS", 50)
    monkeypatch.setattr(config, "GESTURES_ENABLED", False)
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda **_kwargs: [])
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "")
    # The tool manager's listener would answer tool calls on the scripted server; these tests do not need it.
    monkeypatch.setattr(BackgroundToolManager, "start_up", MagicMock())


@pytest.fixture
def handler(monkeypatch: pytest.MonkeyPatch) -> HuggingFaceRealtimeHandler:
    """Build a handler with the dispatcher on and a 50 ms quiet gap, ready to run sessions."""
    _configure(monkeypatch)
    built = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(type(built.tool_manager), "shutdown", AsyncMock())
    return built


@pytest.fixture
def events(handler: HuggingFaceRealtimeHandler) -> list[Event]:
    """Record every event on the handler's bus."""
    seen: list[Event] = []
    handler.events.subscribe(seen.append)
    return seen


async def _until(condition: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "condition not met in time"
        await asyncio.sleep(0.01)


async def _start(handler: HuggingFaceRealtimeHandler, server: ScriptedServer) -> "asyncio.Task[None]":
    handler.client = _client(server)
    session = asyncio.create_task(handler._run_realtime_session())
    await _until(lambda: handler.connection is server)
    return session


async def _timer_done(handler: HuggingFaceRealtimeHandler) -> None:
    await handler._handle_tool_result(
        ToolNotification(
            id="call-1",
            tool_name="set_timer",
            is_idle_tool_call=False,
            status=ToolState.COMPLETED,
            is_long_running=True,
            result={"label": "pasta"},
        )
    )


def _kinds(events: list[Event]) -> list[str]:
    return [e.kind for e in events if e.kind.startswith("announce.")]


def _is_announcement(create: dict[str, Any]) -> bool:
    return hf_mod.ANNOUNCE_METADATA_KEY in ((create.get("response") or {}).get("metadata") or {})


def _announcement_creates(server: ScriptedServer) -> list[dict[str, Any]]:
    return [create for create in server.creates if _is_announcement(create)]


async def _play_announcement(server: ScriptedServer, events: list[Event]) -> None:
    await _until(lambda: server.active is not None and server.active.metadata is not None)
    server.finish_response()
    await _until(lambda: "announce.heard" in _kinds(events))


@pytest.mark.asyncio
async def test_user_turn_awaiting_its_reply_is_not_taken_for_the_announcement(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """The user's reply comes first; the announcement follows with its own single create."""
    server = ScriptedServer()
    session = await _start(handler, server)
    server.user_turn_starts()
    server.user_turn_ends()
    await _timer_done(handler)
    await asyncio.sleep(0.3)  # well past the quiet gap: the turn is still waiting for its reply
    assert server.creates == []

    server.start_response()
    server.finish_response()
    await _play_announcement(server, events)

    assert len(server.creates) == 1 and len(_announcement_creates(server)) == 1
    assert _kinds(events) == ["announce.queued", "announce.sent", "announce.heard"]
    sent = next(e for e in events if e.kind == "announce.sent")
    assert sent.payload["response_id"] == "resp-2"
    server.close()
    await session


@pytest.mark.asyncio
async def test_create_refused_because_a_reply_started_first_is_retried_after_it(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """A server response starting just before the create: refused, then sent again once that reply is done."""
    server = ScriptedServer()
    session = await _start(handler, server)
    server.before_create = lambda: server.start_response()
    await _timer_done(handler)
    await _until(lambda: "announce.interrupted" in _kinds(events))
    server.finish_response()
    await _play_announcement(server, events)

    assert len(_announcement_creates(server)) == 2
    assert _kinds(events) == ["announce.queued", "announce.interrupted", "announce.sent", "announce.heard"]
    interrupted = next(e for e in events if e.kind == "announce.interrupted")
    assert interrupted.payload["reason"] == "rejected:conversation_already_has_active_response"
    server.close()
    await session


@pytest.mark.asyncio
async def test_local_vad_ducking_during_the_announcement_is_not_a_barge_in(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """Local speech detection alone does not stop the robot, so the announcement is heard, once."""
    server = ScriptedServer()
    session = await _start(handler, server)
    await _timer_done(handler)
    await _until(lambda: "announce.sent" in _kinds(events))
    handler._set_listening(local=True)
    await asyncio.sleep(0.05)
    handler._set_listening(local=False)
    await _play_announcement(server, events)

    assert len(server.creates) == 1
    assert _kinds(events) == ["announce.queued", "announce.sent", "announce.heard"]
    server.close()
    await session


@pytest.mark.asyncio
async def test_barge_in_with_a_tool_follow_up_queued_resends_the_announcement_alone(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """The user cuts the announcement off while a tool follow-up waits: each gets its own create, in order."""
    server = ScriptedServer()
    session = await _start(handler, server)
    await _timer_done(handler)
    await _until(lambda: "announce.sent" in _kinds(events))
    server.user_turn_starts()
    server.user_turn_ends()
    await _until(lambda: "announce.interrupted" in _kinds(events))
    await handler._safe_response_create()  # a tool result asks for a follow-up meanwhile
    await _until(lambda: len(server.creates) == 2)
    assert server.active is not None and server.active.metadata is None
    server.finish_response()
    await _play_announcement(server, events)

    assert [_is_announcement(create) for create in server.creates] == [True, False, True]
    assert _kinds(events) == [
        "announce.queued",
        "announce.sent",
        "announce.interrupted",
        "announce.sent",
        "announce.heard",
    ]
    server.close()
    await session


@pytest.mark.asyncio
async def test_reconnect_with_the_announcement_in_flight_resends_it_in_the_new_session(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """A session closing mid-announcement re-queues it, drops the old session's queued creates, and resends."""
    first = ScriptedServer()
    session = await _start(handler, first)
    await _timer_done(handler)
    await _until(lambda: "announce.sent" in _kinds(events))
    handler._pending_responses.put_nowait({})  # waits behind the active announcement
    first.close()
    await session
    assert handler._pending_responses.empty()
    assert _kinds(events)[-1] == "announce.interrupted"

    second = ScriptedServer()
    session = await _start(handler, second)
    await _play_announcement(second, events)

    assert len(first.creates) == 1 and len(second.creates) == 1
    assert _kinds(events) == [
        "announce.queued",
        "announce.sent",
        "announce.interrupted",
        "announce.sent",
        "announce.heard",
    ]
    second.close()
    await session


def _push_audio(server: ScriptedServer, seconds: float) -> None:
    assert server.active is not None
    pcm = np.zeros(int(HuggingFaceRealtimeHandler.SAMPLE_RATE * seconds), dtype=np.int16)
    server.push(
        "response.output_audio.delta", response_id=server.active.id, delta=base64.b64encode(pcm.tobytes()).decode()
    )


@pytest.mark.asyncio
async def test_user_speaking_before_the_accepted_response_starts_then_cancelling_it_requeues(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """Accepted create, the user speaks, response.created, then cancelled: re-queued, then heard after the reply."""
    server = ScriptedServer()
    session = await _start(handler, server)
    server.before_create = lambda: server.push("input_audio_buffer.speech_started")
    await _timer_done(handler)
    await _until(lambda: "announce.sent" in _kinds(events))
    server.finish_response("cancelled")
    await _until(lambda: "announce.interrupted" in _kinds(events))
    server.user_turn_ends()
    await asyncio.sleep(0.3)  # the cancelled announcement did not answer the user's turn
    assert len(_announcement_creates(server)) == 1
    server.start_response()  # the reply to the user
    server.finish_response()
    await _play_announcement(server, events)

    assert len(_announcement_creates(server)) == 2
    assert _kinds(events) == [
        "announce.queued",
        "announce.sent",
        "announce.interrupted",
        "announce.sent",
        "announce.heard",
    ]
    interrupted = next(e for e in events if e.kind == "announce.interrupted")
    assert (interrupted.payload["reason"], interrupted.payload["counted"]) == ("cut_before_heard", False)
    server.close()
    await session


@pytest.mark.asyncio
async def test_announcement_audio_holds_heard_until_played_and_a_cut_off_requeues(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """With audio deltas, heard waits for the estimated playback end; speech cutting the audio re-queues.

    The cut-off comes once the audio has played for longer than the heard threshold, so it counts.
    """
    assert handler.dispatcher is not None
    handler.dispatcher.heard_after_s = 0.2
    server = ScriptedServer()
    session = await _start(handler, server)
    await _timer_done(handler)
    await _until(lambda: "announce.sent" in _kinds(events))
    _push_audio(server, 2.0)
    server.push("response.output_audio.done", response_id=server.active.id if server.active else "")
    server.finish_response()
    await asyncio.sleep(0.3)
    assert "announce.heard" not in _kinds(events)  # about 1.7 s of audio still to play

    server.user_turn_starts()  # the robot's playback is cut off
    await _until(lambda: "announce.interrupted" in _kinds(events))
    interrupted = next(e for e in events if e.kind == "announce.interrupted")
    assert (interrupted.payload["reason"], interrupted.payload["counted"]) == ("playback_interrupted", True)
    assert interrupted.payload["played_s"] >= 0.2
    assert any(e.kind == "conv.playback" and e.payload.get("interrupted") for e in events)

    server.user_turn_ends()
    server.start_response()
    server.finish_response()
    await _until(lambda: len(_announcement_creates(server)) == 2)
    _push_audio(server, 0.2)
    server.finish_response()
    await _until(lambda: "announce.heard" in _kinds(events))
    heard_at = next(e for e in events if e.kind == "announce.heard").ts_mono
    last_playback = [e for e in events if e.kind == "conv.playback"][-1].payload["until"]
    assert heard_at >= last_playback
    server.close()
    await session


class SlowTool(Tool):
    """A long-running tool that never finishes on its own."""

    name = "slow"
    description = "Runs until cancelled."
    parameters_schema: dict[str, Any] = {"type": "object", "properties": {}}
    long_running = True

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Wait until cancelled."""
        await asyncio.sleep(3600)
        return {}


class App:
    """What outlives a backend restart: the event bus, its JSONL trace, the timer store and the delegate client."""

    def __init__(
        self,
        path: Path,
        clock: Callable[[], float] = time.time,
        backend: FakeDecisionBackend | None = None,
        stale_after_s: float = 300.0,
    ) -> None:
        """Open the trace and the timer database under ``path``, and a delegate client when given a backend."""
        self.bus = EventBus()
        self.events: list[Event] = []
        self.bus.subscribe(self.events.append)
        self.trace_path = path / "events.jsonl"
        self.trace = JsonlTrace(self.trace_path)
        self.bus.subscribe(self.trace)
        self.timers = TimerScheduler(path / "timers.sqlite3", self.bus, clock=clock)
        self.delegation: DelegationClient | None = None
        self.tasks_config: TasksConfig | None = None
        if backend is not None:
            self.tasks_config = TasksConfig(backend.backends(), Rule("task-api"))
            self.delegation = DelegationClient(
                path / "timers.sqlite3",
                self.bus,
                backend.backends(),
                transport=backend.transport,
                retry_delays_s=(0.0, 0.01),
                connect_budget_s=0.5,
                stale_after_s=stale_after_s,
                clock=clock,
            )

    def handler(self) -> HuggingFaceRealtimeHandler:
        """Build a handler on the app's bus, as the console does on every backend restart."""
        deps = ToolDependencies(
            reachy_mini=MagicMock(),
            movement_manager=MagicMock(),
            tasks=TaskManager(timers=self.timers, delegation=self.delegation, config=self.tasks_config),
        )
        return HuggingFaceRealtimeHandler(deps, events=self.bus)

    def traced(self) -> list[dict[str, Any]]:
        """Close the trace and return what it holds."""
        self.trace.close()
        return [json.loads(line) for line in self.trace_path.read_text().splitlines()]

    def announced(self) -> list[str]:
        """Return the kinds of the announcement events, in order."""
        return [e.kind for e in self.events if e.kind.startswith("announce.")]


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> App:
    """Provide the app-level bus, trace and timers, with set_timer and a never-ending tool registered."""
    _configure(monkeypatch)
    tools: dict[str, Tool] = {"set_timer": SetTimer(), "slow": SlowTool()}
    monkeypatch.setattr(core_tools, "get_tools", lambda: tools)
    return App(tmp_path)


def _terminal_kinds(trace: list[dict[str, Any]], correlation_id: str) -> list[str]:
    """Return the events that end a correlation's task; there must be exactly one."""
    terminal = {"task.done", "task.failed", "task.cancelled", "task.superseded"}
    return [e["kind"] for e in trace if e["correlation_id"] == correlation_id and e["kind"] in terminal]


def _call_tool(server: ScriptedServer, name: str, call_id: str, **arguments: Any) -> None:
    server.push("response.function_call_arguments.done", name=name, arguments=json.dumps(arguments), call_id=call_id)


@pytest.mark.asyncio
async def test_timer_survives_a_backend_restart_and_restart_cancels_are_traced(app: App) -> None:
    """A language change rebuilds the handler; a timer ringing meanwhile is announced in the new session, once.

    The long-running tool the restart cancels, and the session it closes, are in the trace.
    """
    first_handler = app.handler()
    first = ScriptedServer()
    session = await _start(first_handler, first)
    _call_tool(first, "set_timer", "call-1", seconds=1, label="pasta")
    _call_tool(first, "slow", "call-2")
    await _until(lambda: len(app.timers.recent()) == 1)
    await _until(lambda: any(e.kind == "tool.accepted" and e.correlation_id == "call-2" for e in app.events))

    await first_handler.shutdown("language_changed")
    await session
    await _until(lambda: app.timers.unannounced() != [])  # rings while no handler is listening

    second_handler = app.handler()
    second = ScriptedServer()
    session = await _start(second_handler, second)
    await _play_announcement(second, app.events)
    second.close()
    await session

    timer = app.timers.recent()[0]
    assert timer.state == "announced" and timer.call_id == "call-1"
    assert _announcement_creates(first) == [] and len(_announcement_creates(second)) == 1
    assert app.announced() == ["announce.queued", "announce.sent", "announce.heard"]
    trace = app.traced()
    cancelled = [e for e in trace if e["kind"] == "task.cancelled"]
    assert [(e["correlation_id"], e["payload"]["reason"]) for e in cancelled] == [("call-2", "restart")]
    sessions = [e["payload"] for e in trace if e["kind"] == "conv.session"]
    assert sessions[1] == {"state": "closed", "reason": "restart", "cause": "language_changed"}
    assert [
        e["kind"] for e in trace if e["correlation_id"] == "call-1" and e["kind"].startswith(("tool.", "task."))
    ] == [
        "tool.requested",
        "tool.accepted",
        "task.scheduled",
        "task.done",
    ]
    assert _terminal_kinds(trace, "call-1") == ["task.done"]
    assert _terminal_kinds(trace, "call-2") == ["task.cancelled"]
    app.timers.close()


@pytest.mark.asyncio
async def test_correcting_a_timer_announces_only_the_new_one(app: App) -> None:
    """Correcting a timer ('make it 2 seconds instead') supersedes the first one, which never rings."""
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "set_timer", "call-1", seconds=1, label="pasta")
    await _until(lambda: len(app.timers.recent()) == 1)
    _call_tool(server, "set_timer", "call-2", seconds=2, label="pasta", replaces="pasta")
    await _play_announcement(server, app.events)
    server.close()
    await session

    old, new = sorted(app.timers.recent(), key=lambda timer: timer.created_at)
    assert (old.state, old.superseded_by, new.state) == ("superseded", new.id, "announced")
    assert [e.correlation_id for e in app.events if e.kind == "announce.queued"] == ["call-2"]
    trace = app.traced()
    assert _terminal_kinds(trace, "call-1") == ["task.superseded"]
    assert _terminal_kinds(trace, "call-2") == ["task.done"]
    app.timers.close()


async def _cut_off_by_the_user(server: ScriptedServer, events: list[Event], *, after_s: float, audio_s: float) -> None:
    """Wait for the next announcement, push ``audio_s`` of its audio, then have the user go on talking after ``after_s``.

    The server cancels the announcement, the user's turn ends and the robot answers it.
    """
    sent = _kinds(events).count("announce.sent")
    await _until(lambda: _kinds(events).count("announce.sent") > sent)
    await _until(lambda: server.active is not None and server.active.metadata is not None)
    if audio_s:
        _push_audio(server, audio_s)
    await asyncio.sleep(after_s)
    interrupted = _kinds(events).count("announce.interrupted")
    server.user_turn_starts()
    await _until(lambda: _kinds(events).count("announce.interrupted") > interrupted)
    server.user_turn_ends("and another thing")
    server.start_response()
    server.finish_response()


@pytest.mark.asyncio
async def test_timer_cut_off_before_it_is_heard_again_and_again_is_heard_in_the_end(app: App) -> None:
    """The robot's pattern: the user goes on 0.1-1 s after each send, before or just after the audio starts.

    None of these counts as an attempt: the timer is never dropped and is heard once the user lets it through.
    """
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "set_timer", "call-1", seconds=1, label="pasta")
    for after_s, audio_s in [(0.1, 0.0), (0.03, 0.0), (0.5, 0.0), (1.0, 0.0), (0.3, 2.0), (0.8, 2.0)]:
        await _cut_off_by_the_user(server, app.events, after_s=after_s, audio_s=audio_s)
    await _play_announcement(server, app.events)
    server.close()
    await session

    interrupted = [e.payload for e in app.events if e.kind == "announce.interrupted"]
    assert [(p["reason"], p["counted"], p["attempt"]) for p in interrupted] == [("cut_before_heard", False, 0)] * 6
    assert "announce.dropped" not in app.announced() and "announce.cue" not in app.announced()
    assert app.announced().count("announce.heard") == 1
    assert {e.priority for e in app.events if e.kind.startswith("announce.")} == {"high"}
    assert app.timers.recent()[0].state == "announced"
    assert _terminal_kinds(app.traced(), "call-1") == ["task.done"]
    app.timers.close()


@pytest.mark.asyncio
async def test_timer_heard_then_cut_off_cues_once_and_is_never_dropped(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cut off after the heard threshold three times: the robot plays the cue once, and the timer is still heard."""
    monkeypatch.setattr(config, "ANNOUNCEMENT_HEARD_MS", 100)
    monkeypatch.setattr(hf_mod, "emotions_library", MagicMock())
    handler = app.handler()
    assert handler.dispatcher is not None
    handler.dispatcher.cued_gap_s = 0.1
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "set_timer", "call-1", seconds=1, label="pasta")
    for _ in range(3):
        await _cut_off_by_the_user(server, app.events, after_s=0.15, audio_s=2.0)
    await _play_announcement(server, app.events)
    server.close()
    await session

    interrupted = [e.payload for e in app.events if e.kind == "announce.interrupted"]
    assert [(p["reason"], p["counted"]) for p in interrupted] == [("playback_interrupted", True)] * 3
    assert app.announced().count("announce.cue") == 1 and "announce.dropped" not in app.announced()
    await _until(lambda: handler.deps.movement_manager.play_gesture.call_count == 1)
    move = handler.deps.movement_manager.play_gesture.call_args.args[0]
    assert move.emotion_name == hf_mod._ANNOUNCEMENT_CUE_MOVE
    assert app.timers.recent()[0].state == "announced"
    app.timers.close()


@pytest.mark.asyncio
async def test_normal_result_heard_then_cut_off_is_still_dropped_after_its_retries(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """A long-running tool's result, cut off after the heard threshold three times, is dropped without a cue."""
    assert handler.dispatcher is not None
    handler.dispatcher.heard_after_s = 0.1
    server = ScriptedServer()
    session = await _start(handler, server)
    await _timer_done(handler)
    for _ in range(3):
        await _cut_off_by_the_user(server, events, after_s=0.15, audio_s=2.0)
    await _until(lambda: "announce.dropped" in _kinds(events))
    server.close()
    await session

    dropped = next(e for e in events if e.kind == "announce.dropped")
    assert dropped.payload["reason"] == "retries_exhausted"
    assert "announce.cue" not in _kinds(events)


@pytest.mark.asyncio
async def test_quiet_gap_is_longer_after_a_conversation_turn_than_when_idle(
    monkeypatch: pytest.MonkeyPatch, handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """A result waits the conversation gap after the robot's reply to the user, and only the quiet gap when idle."""
    monkeypatch.setattr(config, "ANNOUNCEMENT_CONVERSATION_GAP_MS", 400)
    handler = HuggingFaceRealtimeHandler(handler.deps, events=handler.events)
    server = ScriptedServer()
    session = await _start(handler, server)
    server.user_turn_starts()
    server.user_turn_ends()
    server.start_response()
    await _timer_done(handler)
    server.finish_response()
    await _play_announcement(server, events)
    reply_done = next(e for e in events if e.kind == "conv.response" and e.payload["state"] == "done")
    first = next(e for e in events if e.kind == "announce.sent")
    assert first.ts_mono - reply_done.ts_mono >= 0.4

    assert handler.dispatcher is not None
    handler.dispatcher.conversation_window_s = 0.0  # as if the conversation ended long ago
    await _timer_done(handler)
    await _until(lambda: _kinds(events).count("announce.sent") == 2)
    queued, second = [e for e in events if e.kind in ("announce.queued", "announce.sent")][-2:]
    assert second.ts_mono - queued.ts_mono < 0.3
    server.close()
    await session


async def _timer_cut_off_before_heard_mid_conversation(
    app: App, monkeypatch: pytest.MonkeyPatch, delete_error: str | None = None
) -> tuple[HuggingFaceRealtimeHandler, ScriptedServer, "asyncio.Task[None]"]:
    """Ring a timer mid-conversation and have the user go on talking before any of its announcement played.

    As seen on a robot: it goes out after the conversation gap, and the user's next turn cancels it unheard.
    """
    monkeypatch.setattr(config, "ANNOUNCEMENT_CONVERSATION_GAP_MS", 1000)
    handler = app.handler()
    server = ScriptedServer()
    server.delete_error = delete_error
    session = await _start(handler, server)
    _call_tool(server, "set_timer", "call-1", seconds=1, label="pasta")
    server.user_turn_starts()
    await _until(lambda: "announce.queued" in app.announced())
    server.user_turn_ends("je te raconte ma journée")
    server.start_response()
    server.finish_response()
    await _until(lambda: server.active is not None and server.active.metadata is not None)
    server.user_turn_starts()  # "D'accord. Et donc, tu penses me dire autre chose ?"
    await _until(lambda: "announce.interrupted" in app.announced())
    server.user_turn_ends("d'accord, et donc, tu penses me dire autre chose ?")
    return handler, server, session


def _announcement_input_ids(server: ScriptedServer) -> list[str]:
    return [create["response"]["input"][0]["id"] for create in _announcement_creates(server)]


@pytest.mark.asyncio
async def test_timer_cut_off_unheard_is_taken_out_of_the_history_and_retried_after_the_reply(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its input item is deleted, so the model does not know about it; it goes at the first quiet gap after the reply.

    The first attempt waited the conversation gap; the retry waits only the quiet gap.
    """
    handler, server, session = await _timer_cut_off_before_heard_mid_conversation(app, monkeypatch)
    await _until(lambda: any(e.kind == "conv.item_deleted" for e in app.events))
    assert server.deleted == _announcement_input_ids(server)[:1]
    interrupted = next(e for e in app.events if e.kind == "announce.interrupted")
    assert (interrupted.payload["reason"], interrupted.payload["counted"]) == ("cut_before_heard", False)

    server.start_response()  # "Je suis là pour répondre à vos questions…"
    server.push(
        "response.output_audio_transcript.done",
        response_id=server.active.id if server.active else "",
        transcript="Je suis là pour répondre à vos questions.",
    )
    server.finish_response()
    await _play_announcement(server, app.events)
    server.close()
    await session

    replies_done = [
        e
        for e in app.events
        if e.kind == "conv.response" and e.payload["state"] == "done" and not e.payload["announce_item_id"]
    ]
    first, second = [e for e in app.events if e.kind == "announce.sent"]
    assert first.ts_mono - replies_done[0].ts_mono >= 1.0
    assert second.ts_mono - replies_done[-1].ts_mono < 0.5
    assert app.announced().count("announce.heard") == 1
    assert len(set(_announcement_input_ids(server))) == 2
    assert _terminal_kinds(app.traced(), "call-1") == ["task.done"]
    app.timers.close()


@pytest.mark.asyncio
async def test_reply_saying_the_timer_rang_after_a_cut_off_stands_for_its_announcement(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user asks about the timer and the reply says it rang: heard via the user's turn, not announced again."""
    handler, server, session = await _timer_cut_off_before_heard_mid_conversation(app, monkeypatch)
    server.start_response()
    server.push(
        "response.output_audio_transcript.done",
        response_id=server.active.id if server.active else "",
        transcript="Le minuteur a sonné il y a 14 secondes.",
    )
    server.finish_response()
    await _until(lambda: "announce.heard" in app.announced())
    await asyncio.sleep(0.3)  # past the quiet gap: nothing is sent again
    server.close()
    await session

    heard = next(e for e in app.events if e.kind == "announce.heard")
    assert (heard.payload["via"], heard.payload["by"], heard.correlation_id) == ("user_turn", "transcript", "call-1")
    assert len(_announcement_creates(server)) == 1
    app.timers.close()


@pytest.mark.asyncio
async def test_task_status_reporting_the_timer_after_a_cut_off_stands_for_its_announcement(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model calls task_status about the timer before replying: heard via the user's turn, not announced again."""
    handler, server, session = await _timer_cut_off_before_heard_mid_conversation(app, monkeypatch)
    status = await TaskStatus()(handler.deps, tool_manager=handler.tool_manager)
    await handler._handle_tool_result(
        ToolNotification(
            id="call-2",
            tool_name="task_status",
            is_idle_tool_call=False,
            status=ToolState.COMPLETED,
            is_long_running=False,
            result=status,
        )
    )
    await _until(lambda: "announce.heard" in app.announced())
    server.start_response()
    server.finish_response()
    await asyncio.sleep(0.3)
    server.close()
    await session

    heard = next(e for e in app.events if e.kind == "announce.heard")
    assert (heard.payload["via"], heard.payload["by"]) == ("user_turn", "task_status")
    assert len(_announcement_creates(server)) == 1
    app.timers.close()


@pytest.mark.asyncio
async def test_failed_delete_of_the_unheard_item_is_traced_and_the_timer_still_retried(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server refuses the delete: the trace says so, and the error is not taken for a refused create."""
    handler, server, session = await _timer_cut_off_before_heard_mid_conversation(
        app, monkeypatch, delete_error="conversation_item_not_found"
    )
    await _until(lambda: any(e.kind == "conv.item_delete_failed" for e in app.events))
    server.start_response()
    server.finish_response()
    await _play_announcement(server, app.events)
    server.close()
    await session

    failed = next(e for e in app.events if e.kind == "conv.item_delete_failed")
    assert failed.payload["item_id"] == _announcement_input_ids(server)[0]
    assert failed.payload["error"] == "conversation_item_not_found"
    reasons = [e.payload["reason"] for e in app.events if e.kind == "announce.interrupted"]
    assert reasons == ["cut_before_heard"]
    app.timers.close()


async def _app_restart_with_a_timer_due(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ago_s: float) -> App:
    """Set a 2 min timer in one app run, then start the next run once it has been due for ``ago_s``."""
    _configure(monkeypatch)
    previous = App(tmp_path, clock=lambda: time.time() - 120 - ago_s)
    previous.timers.schedule(120, "pasta", call_id="call-1")
    previous.timers.close()
    previous.trace.close()
    return App(tmp_path)


@pytest.mark.asyncio
async def test_timer_due_during_an_app_restart_is_announced_late_saying_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reloaded after an app restart, a timer 20 s overdue rings at once and the robot says how late it is."""
    app = await _app_restart_with_a_timer_due(tmp_path, monkeypatch, ago_s=20)
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    await _play_announcement(server, app.events)
    server.close()
    await session

    queued = next(e for e in app.events if e.kind == "announce.queued")
    assert "It rang 20 s ago" in queued.payload["text"]
    done = next(e for e in app.events if e.kind == "task.done")
    assert 20 <= done.payload["late_s"] < 21
    assert app.timers.recent()[0].state == "announced"
    app.timers.close()


@pytest.mark.asyncio
async def test_timer_overdue_past_the_stale_limit_is_dropped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A timer due 15 minutes ago (limit 10) is not announced: announce.dropped stale, and the timer is closed."""
    app = await _app_restart_with_a_timer_due(tmp_path, monkeypatch, ago_s=15 * 60)
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    await _until(lambda: "announce.dropped" in app.announced())
    await asyncio.sleep(0.2)
    server.close()
    await session

    dropped = next(e for e in app.events if e.kind == "announce.dropped")
    assert dropped.payload["reason"] == "stale" and dropped.correlation_id == "call-1"
    assert app.announced() == ["announce.queued", "announce.dropped"]
    assert server.creates == []
    assert app.timers.recent()[0].state == "dropped"
    app.timers.close()


@pytest.mark.asyncio
async def test_with_no_stale_limit_a_long_overdue_timer_is_still_announced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TIMER_STALE_AFTER_S=0 means never stale: a timer 15 minutes overdue is announced, saying so."""
    app = await _app_restart_with_a_timer_due(tmp_path, monkeypatch, ago_s=15 * 60)
    monkeypatch.setattr(config, "TIMER_STALE_AFTER_S", 0.0)
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    await _play_announcement(server, app.events)
    server.close()
    await session

    sent = next(e for e in app.events if e.kind == "announce.sent")
    assert "It rang 15 min ago" in sent.payload["text"]
    app.timers.close()


def _stream(app: App, monkeypatch: pytest.MonkeyPatch, servers: list[ScriptedServer]) -> LocalStream:
    """Return a LocalStream that builds handlers on the app's bus, each connecting to the next scripted server."""

    async def connect_next(_handler: HuggingFaceRealtimeHandler) -> Any:
        return _client(servers.pop(0))

    monkeypatch.setattr(HuggingFaceRealtimeHandler, "_build_realtime_client", connect_next)
    monkeypatch.setattr(config, "LOCAL_VAD_ENABLED", False)
    monkeypatch.setattr(console_mod, "has_hf_realtime_target", lambda: True)
    robot = SimpleNamespace(media=SimpleNamespace(audio=None, backend=None))
    return LocalStream(app.handler(), robot, handler_factory=app.handler)


async def _run_stream(stream: LocalStream) -> "asyncio.Task[None]":
    """Run the backend startup loop as LocalStream.launch does, on this loop."""
    stream._asyncio_loop = asyncio.get_running_loop()
    stream._backend_retry_delay = 0.01
    task = asyncio.create_task(stream._run_handler_startup_loop())
    stream._tasks = [task]
    return task


@pytest.mark.parametrize("phase", ["queued", "in_flight"])
@pytest.mark.asyncio
async def test_language_change_through_the_console_reannounces_a_timer_cut_by_the_restart(
    app: App, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """request_backend_restart, then the startup loop's second shutdown: the timer heard once, in the new session.

    The announcement queued or being spoken when the restart comes is dropped with reason restart and said again.
    """
    first, second = ScriptedServer(), ScriptedServer()
    stream = _stream(app, monkeypatch, [first, second])
    first_handler = stream.handler
    loop_task = await _run_stream(stream)
    await _until(lambda: first_handler.connection is first)
    _call_tool(first, "set_timer", "call-1", seconds=1, label="pasta")
    _call_tool(first, "slow", "call-2")
    if phase == "queued":
        first.user_turn_starts()  # the user talks: the announcement waits in the queue
        await _until(lambda: "announce.queued" in app.announced())
    else:
        await _until(lambda: "announce.sent" in app.announced())

    await stream.request_backend_restart("language_changed")
    await _until(lambda: stream.handler is not first_handler and stream.handler.connection is second)
    await _play_announcement(second, app.events)

    stream.close()
    with pytest.raises(asyncio.CancelledError):
        await loop_task
    await stream.handler.shutdown()

    assert app.timers.recent()[0].state == "announced"
    assert app.announced()[-3:] == ["announce.queued", "announce.sent", "announce.heard"]
    assert app.announced().count("announce.heard") == 1
    trace = app.traced()
    dropped = [e["payload"]["reason"] for e in trace if e["kind"] == "announce.dropped"]
    assert dropped == ["restart"]
    sessions = [e["payload"] for e in trace if e["kind"] == "conv.session" and e["payload"]["state"] == "closed"]
    assert sessions == [
        {"state": "closed", "reason": "restart", "cause": "language_changed"},
        {"state": "closed", "reason": "shutdown"},
    ]
    cancelled = [(e["correlation_id"], e["payload"]["reason"]) for e in trace if e["kind"] == "task.cancelled"]
    assert cancelled == [("call-2", "restart")]
    assert _terminal_kinds(trace, "call-1") == ["task.done"]


@pytest.mark.asyncio
async def test_app_stop_traces_the_session_close_and_tool_cancels_as_shutdown(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LocalStream.close cancels the backend task: the trace says shutdown, not connection_lost or restart."""
    server = ScriptedServer()
    stream = _stream(app, monkeypatch, [server])
    loop_task = await _run_stream(stream)
    await _until(lambda: stream.handler.connection is server)
    _call_tool(server, "slow", "call-1")
    await _until(lambda: any(e.kind == "tool.accepted" and e.correlation_id == "call-1" for e in app.events))

    stream.close()
    with pytest.raises(asyncio.CancelledError):
        await loop_task
    await stream.handler.shutdown()  # the runner's finally

    trace = app.traced()
    sessions = [e["payload"] for e in trace if e["kind"] == "conv.session"]
    assert sessions == [{"state": "open"}, {"state": "closed", "reason": "shutdown"}]
    cancelled = [(e["correlation_id"], e["payload"]["reason"]) for e in trace if e["kind"] == "task.cancelled"]
    assert cancelled == [("call-1", "shutdown")]


@pytest.fixture
def backend() -> FakeDecisionBackend:
    """Provide a decision backend knowing no task."""
    return FakeDecisionBackend()


@pytest.fixture
def delegating_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend: FakeDecisionBackend) -> App:
    """Provide the app with a delegate client on the fake decision backend, and the delegate tool registered."""
    _configure(monkeypatch)
    tools: dict[str, Tool] = {"delegate": Delegate()}
    monkeypatch.setattr(core_tools, "get_tools", lambda: tools)
    return App(tmp_path, backend=backend)


def _announcement_texts(server: ScriptedServer) -> list[str]:
    return [create["response"]["input"][0]["content"][0]["text"] for create in _announcement_creates(server)]


def _close_app(app: App) -> None:
    assert app.delegation is not None
    app.delegation.close()
    app.timers.close()


@pytest.mark.asyncio
async def test_delegated_answer_is_announced_once(delegating_app: App, backend: FakeDecisionBackend) -> None:
    """The backend's answer is spoken once; the call's trace is requested, accepted, assigned, routed, done."""
    app = delegating_app
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "delegate", "call-1", task="What is the capital of Australia?")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="stub", target="echo", reason="test")
    backend.emit("call-1", "done", result={"speakable": "It is Canberra.", "details": None})
    await _play_announcement(server, app.events)
    await asyncio.sleep(0.2)
    server.close()
    await session

    texts = _announcement_texts(server)
    assert len(texts) == 1 and "It is Canberra." in texts[0]
    assert app.announced() == ["announce.queued", "announce.sent", "announce.heard"]
    assert app.delegation is not None and app.delegation.unannounced() == []
    trace = app.traced()
    assert [
        e["kind"] for e in trace if e["correlation_id"] == "call-1" and e["kind"].startswith(("tool.", "task."))
    ] == ["tool.requested", "tool.accepted", "task.assigned", "task.routed", "task.done"]
    _close_app(app)


@pytest.mark.asyncio
async def test_question_from_the_service_is_spoken_at_high_priority_and_leaves_the_request_running(
    delegating_app: App, backend: FakeDecisionBackend
) -> None:
    """input_required is asked aloud under the call id, but hearing it does not close the request."""
    app = delegating_app
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "delegate", "call-1", task="Book a table for tonight")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "input_required", request_id="q1", question="For how many people?", timeout_s=120)
    await _play_announcement(server, app.events)
    server.close()
    await session

    texts = _announcement_texts(server)
    assert len(texts) == 1 and "For how many people?" in texts[0] and "answer_task" in texts[0]
    queued = next(e for e in app.events if e.kind == "announce.queued")
    assert (queued.priority, queued.correlation_id, queued.payload["task_id"]) == ("high", "call-1", "q1")
    assert app.delegation is not None
    delegation = app.delegation.get("call-1")
    assert delegation is not None and (delegation.state, delegation.question) == ("running", "For how many people?")
    _close_app(app)


@pytest.mark.asyncio
async def test_question_is_dropped_once_replaced_resolved_or_its_task_ended(
    delegating_app: App, backend: FakeDecisionBackend
) -> None:
    """Held while the user speaks: a newer question, input_resolved, then the task's end each drop the queued one."""
    app = delegating_app
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "delegate", "call-1", task="Book a table for tonight")
    await _until(lambda: "call-1" in backend.tasks)
    server.user_turn_starts()

    def dropped(request_id: str) -> str | None:
        return next(
            (
                e.payload["reason"]
                for e in app.events
                if e.kind == "announce.dropped" and e.payload["task_id"] == request_id
            ),
            None,
        )

    backend.emit("call-1", "input_required", request_id="q1", question="For how many people?", timeout_s=None)
    await _until(lambda: any(e.kind == "announce.queued" and e.payload["task_id"] == "q1" for e in app.events))
    backend.emit("call-1", "input_required", request_id="q2", question="At what time?", timeout_s=None)
    await _until(lambda: dropped("q1") == "invalid")
    backend.emit("call-1", "input_resolved", request_id="q2", via="terminal")
    await _until(lambda: dropped("q2") == "invalid")
    backend.emit("call-1", "input_required", request_id="q3", question="Indoors?", timeout_s=None)
    await _until(lambda: any(e.kind == "announce.queued" and e.payload["task_id"] == "q3" for e in app.events))
    backend.emit("call-1", "done", result={"speakable": "Booked for four at eight.", "details": None})
    await _until(lambda: dropped("q3") == "invalid")
    server.close()
    await session

    assert app.delegation is not None
    delegation = app.delegation.get("call-1")
    assert delegation is not None and (delegation.state, delegation.question) == ("finished", None)
    assert [e.payload["via"] for e in app.events if e.kind == "task.input_resolved"] == ["terminal"]
    assert _announcement_texts(server) == []
    _close_app(app)


@pytest.mark.asyncio
async def test_pending_question_is_asked_again_by_the_next_handler(
    delegating_app: App, backend: FakeDecisionBackend
) -> None:
    """A backend restart drops the queued question; the next handler queues it again while it is still asked."""
    app = delegating_app
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "delegate", "call-1", task="Book a table for tonight")
    await _until(lambda: "call-1" in backend.tasks)
    server.user_turn_starts()
    backend.emit("call-1", "input_required", request_id="q1", question="For how many people?", timeout_s=None)
    await _until(lambda: any(e.kind == "announce.queued" for e in app.events))
    server.close()
    await session

    app.handler()
    queued = [e.payload["task_id"] for e in app.events if e.kind == "announce.queued"]
    assert queued == ["q1", "q1"]
    _close_app(app)


@pytest.mark.asyncio
async def test_answer_arriving_after_the_user_changed_subject_waits_for_the_next_gap(
    delegating_app: App, backend: FakeDecisionBackend
) -> None:
    """The user talks about something else when the answer comes: it is spoken after their reply, not over it."""
    app = delegating_app
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "delegate", "call-1", task="What is the capital of Australia?")
    await _until(lambda: "call-1" in backend.tasks)
    server.user_turn_starts()
    server.user_turn_ends("anyway, tell me a joke")
    backend.emit("call-1", "done", result={"speakable": "It is Canberra.", "details": None})
    await _until(lambda: "announce.queued" in app.announced())
    await asyncio.sleep(0.3)
    assert server.creates == []

    server.start_response()  # the reply to the joke
    server.finish_response()
    await _play_announcement(server, app.events)
    server.close()
    await session

    assert len(_announcement_creates(server)) == 1
    assert app.announced() == ["announce.queued", "announce.sent", "announce.heard"]
    _close_app(app)


@pytest.mark.asyncio
async def test_corrected_request_announces_only_the_new_answer(
    delegating_app: App, backend: FakeDecisionBackend
) -> None:
    """replaces: the first request ends superseded (by the backend too), only the corrected one is announced."""
    app = delegating_app
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "delegate", "call-1", task="Weather in Paris tomorrow")
    await _until(lambda: "call-1" in backend.tasks)
    _call_tool(server, "delegate", "call-2", task="Weather in Lyon tomorrow", replaces="call-1")
    await _until(lambda: "call-2" in backend.tasks)
    backend.emit("call-2", "done", result={"speakable": "Sunny in Lyon.", "details": None})
    await _play_announcement(server, app.events)
    server.close()
    await session

    assert backend.posts[1]["replaces"] == "call-1"
    assert [e.correlation_id for e in app.events if e.kind == "announce.queued"] == ["call-2"]
    trace = app.traced()
    assert _terminal_kinds(trace, "call-1") == ["task.superseded"]
    assert _terminal_kinds(trace, "call-2") == ["task.done"]
    _close_app(app)


@pytest.mark.parametrize("cause", ["failed", "unreachable"])
@pytest.mark.asyncio
async def test_failed_request_is_announced_in_one_sentence(
    delegating_app: App, backend: FakeDecisionBackend, cause: str
) -> None:
    """A failure without a spoken note, or a backend that cannot be reached, is announced in one sentence, once."""
    app = delegating_app
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    backend.down = cause == "unreachable"
    _call_tool(server, "delegate", "call-1", task="Book a table for two")
    if cause == "failed":
        await _until(lambda: "call-1" in backend.tasks)
        backend.emit("call-1", "failed", error="no booking tool", speakable=None)
    await _play_announcement(server, app.events)
    server.close()
    await session

    texts = _announcement_texts(server)
    assert len(texts) == 1 and "Tell the user in one sentence." in texts[0]
    assert ("could not be done" if cause == "failed" else "could not reach your backend") in texts[0]
    assert "no booking tool" not in texts[0] and "ConnectError" not in texts[0]  # raw errors stay in the trace
    assert _terminal_kinds(app.traced(), "call-1") == ["task.failed"]
    _close_app(app)


@pytest.mark.asyncio
async def test_answer_arriving_during_a_backend_restart_is_announced_by_the_next_handler(
    delegating_app: App, backend: FakeDecisionBackend
) -> None:
    """The request outlives the handler: an answer arriving while none listens is spoken in the next session."""
    app = delegating_app
    first_handler = app.handler()
    first = ScriptedServer()
    session = await _start(first_handler, first)
    _call_tool(first, "delegate", "call-1", task="What is the capital of Australia?")
    await _until(lambda: "call-1" in backend.tasks)
    await first_handler.shutdown("language_changed")
    await session
    backend.emit("call-1", "done", result={"speakable": "It is Canberra.", "details": None})
    assert app.delegation is not None
    await _until(lambda: app.delegation is not None and app.delegation.unannounced() != [])

    second = ScriptedServer()
    session = await _start(app.handler(), second)
    await _play_announcement(second, app.events)
    second.close()
    await session

    assert _announcement_creates(first) == [] and len(_announcement_creates(second)) == 1
    assert app.delegation.unannounced() == []
    assert _terminal_kinds(app.traced(), "call-1") == ["task.done"]
    _close_app(app)


@pytest.mark.asyncio
async def test_cancelling_an_answer_not_spoken_yet_drops_its_announcement(
    delegating_app: App, backend: FakeDecisionBackend
) -> None:
    """The answer waits for the user to finish; they say 'never mind' (task_cancel): it is never spoken."""
    app = delegating_app
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "delegate", "call-1", task="What is the capital of Australia?")
    await _until(lambda: "call-1" in backend.tasks)
    server.user_turn_starts()
    backend.emit("call-1", "done", result={"speakable": "It is Canberra.", "details": None})
    await _until(lambda: "announce.queued" in app.announced())
    assert app.delegation is not None and app.delegation.cancel("call-1") is not None
    server.user_turn_ends("never mind")
    server.start_response()
    server.finish_response()
    await _until(lambda: "announce.dropped" in app.announced())
    await asyncio.sleep(0.2)
    server.close()
    await session

    assert _announcement_creates(server) == []
    assert [e.payload["reason"] for e in app.events if e.kind == "announce.dropped"] == ["cancelled"]
    assert _terminal_kinds(app.traced(), "call-1") == ["task.done"]
    _close_app(app)


@pytest.mark.asyncio
async def test_answer_left_unspoken_past_the_stale_limit_is_dropped_and_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: FakeDecisionBackend
) -> None:
    """An answer the user kept talking over until the request was 5 min old is dropped (expired), not kept."""
    _configure(monkeypatch)
    monkeypatch.setattr(core_tools, "get_tools", lambda: {"delegate": Delegate()})
    app = App(tmp_path, backend=backend, stale_after_s=0.5)
    handler = app.handler()
    server = ScriptedServer()
    session = await _start(handler, server)
    _call_tool(server, "delegate", "call-1", task="What is the capital of Australia?")
    await _until(lambda: "call-1" in backend.tasks)
    server.user_turn_starts()
    backend.emit("call-1", "done", result={"speakable": "It is Canberra.", "details": None})
    await _until(lambda: "announce.dropped" in app.announced())
    server.close()
    await session

    assert [e.payload["reason"] for e in app.events if e.kind == "announce.dropped"] == ["expired"]
    assert app.delegation is not None and app.delegation.unannounced() == []
    _close_app(app)


@pytest.mark.asyncio
async def test_answer_to_a_request_asked_a_while_ago_recalls_the_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: FakeDecisionBackend
) -> None:
    """Asked 2 min before the app restarted, answered after: the robot is told to recall what was asked."""
    _configure(monkeypatch)
    previous = App(tmp_path, clock=lambda: time.time() - 120, backend=backend)
    assert previous.delegation is not None
    previous.delegation.submit("call-1", "What is the capital of Australia?", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    previous.delegation.close()
    previous.trace.close()
    backend.emit("call-1", "done", result={"speakable": "It is Canberra.", "details": None})

    app = App(tmp_path, backend=backend)
    server = ScriptedServer()
    session = await _start(app.handler(), server)
    await _play_announcement(server, app.events)
    server.close()
    await session

    texts = _announcement_texts(server)
    assert len(texts) == 1 and "Earlier (2 min ago) the user asked" in texts[0] and "It is Canberra." in texts[0]
    _close_app(app)
