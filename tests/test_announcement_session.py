"""The announcement dispatcher wired to the real handler and response sender, against a scripted server."""

import base64
import asyncio
from types import SimpleNamespace
from typing import Any
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock
from collections.abc import Callable, AsyncIterator

import numpy as np
import pytest

import reachy_mini_conversation_app.huggingface_realtime as hf_mod
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.events import Event
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tools.background_tool_manager import ToolState, ToolNotification


class ScriptedServer:
    """A realtime connection whose server events the test scripts; it answers response.create like s2s does."""

    def __init__(self) -> None:
        """Start with no response active."""
        self._events: asyncio.Queue[SimpleNamespace | None] = asyncio.Queue()
        self.creates: list[dict[str, Any]] = []
        self.active: SimpleNamespace | None = None
        self.before_create: Callable[[], None] | None = None
        self._count = 0
        self.session = SimpleNamespace(update=AsyncMock())
        self.input_audio_buffer = SimpleNamespace(append=AsyncMock())
        self.conversation = SimpleNamespace(item=SimpleNamespace(create=AsyncMock()))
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

    def close(self) -> None:
        """End the session."""
        self._events.put_nowait(None)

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


@pytest.fixture
def handler(monkeypatch: pytest.MonkeyPatch) -> HuggingFaceRealtimeHandler:
    """Build a handler with the dispatcher on and a 50 ms quiet gap, ready to run sessions."""
    monkeypatch.setattr(config, "ANNOUNCEMENT_DISPATCHER_ENABLED", True)
    monkeypatch.setattr(config, "ANNOUNCEMENT_QUIET_GAP_MS", 50)
    monkeypatch.setattr(config, "GESTURES_ENABLED", False)
    monkeypatch.setattr(hf_mod, "get_session_instructions", lambda _instance_path=None: "test")
    monkeypatch.setattr(hf_mod, "get_tool_specs", lambda: [])
    monkeypatch.setattr(hf_mod, "get_session_greeting_prompt", lambda: "")
    built = HuggingFaceRealtimeHandler(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()))
    monkeypatch.setattr(type(built.tool_manager), "start_up", MagicMock())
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
    assert (interrupted.payload["reason"], interrupted.payload["counted"]) == ("response_cancelled", True)
    server.close()
    await session


@pytest.mark.asyncio
async def test_announcement_audio_holds_heard_until_played_and_a_cut_off_requeues(
    handler: HuggingFaceRealtimeHandler, events: list[Event]
) -> None:
    """With audio deltas, heard waits for the estimated playback end; speech cutting the audio re-queues."""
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
    assert interrupted.payload["reason"] == "playback_interrupted"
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
