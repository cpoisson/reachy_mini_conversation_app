"""Announcement dispatcher timing, driven by a fake clock and a fake handler (timer scenarios)."""

import pytest

from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.dispatcher import InjectMode, AnnouncementDispatcher


class FakeClock:
    """Monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        """Start at an arbitrary monotonic time."""
        self.now = 100.0

    def __call__(self) -> float:
        """Return the current time."""
        return self.now

    def advance(self, seconds: float) -> None:
        """Move time forward."""
        self.now += seconds


class FakeHandler:
    """Records injections and publishes the conversation-state events a real handler would."""

    def __init__(self, bus: EventBus) -> None:
        """Publish on ``bus``."""
        self.bus = bus
        self.injected: list[tuple[str, InjectMode]] = []
        self._responses = 0

    async def inject(self, text: str, mode: InjectMode) -> None:
        """Record what the dispatcher sent."""
        self.injected.append((text, mode))

    def user_speaking(self, on: bool) -> None:
        """Report the user starting or stopping speech."""
        self.bus.publish("conv.user_speaking", "handler", {"on": on})

    def response_created(self) -> str:
        """Report a new response and return its id."""
        self._responses += 1
        response_id = f"resp-{self._responses}"
        self.bus.publish("conv.response", "handler", {"state": "created", "response_id": response_id})
        return response_id

    def response_done(self, response_id: str, *, cancelled: bool = False, playback_s: float = 0.0) -> None:
        """Report a response ending, with its audio playing for ``playback_s`` more."""
        self.bus.publish("conv.playback", "handler", {"until": self.bus.clock() + playback_s})
        state = "cancelled" if cancelled else "done"
        self.bus.publish("conv.response", "handler", {"state": state, "response_id": response_id})


@pytest.fixture
def clock() -> FakeClock:
    """Provide a fake clock."""
    return FakeClock()


@pytest.fixture
def bus(clock: FakeClock) -> EventBus:
    """Provide a bus on the fake clock."""
    return EventBus(clock=clock)


@pytest.fixture
def events(bus: EventBus) -> list[Event]:
    """Record every event on the bus."""
    seen: list[Event] = []
    bus.subscribe(seen.append)
    return seen


@pytest.fixture
def robot(bus: EventBus) -> FakeHandler:
    """Provide the fake handler."""
    return FakeHandler(bus)


@pytest.fixture
def dispatcher(bus: EventBus, robot: FakeHandler) -> AnnouncementDispatcher:
    """Provide a dispatcher with a 600 ms quiet gap and two retries."""
    return AnnouncementDispatcher(bus, robot.inject, quiet_gap_s=0.6, max_retries=2)


def _announce_kinds(events: list[Event]) -> list[str]:
    return [e.kind for e in events if e.kind.startswith("announce.")]


async def _hear(dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock, playback_s: float) -> None:
    """Play the injected announcement to the end."""
    response_id = robot.response_created()
    clock.advance(1.0)
    robot.response_done(response_id, playback_s=playback_s)
    clock.advance(playback_s)
    await dispatcher.pump()


@pytest.mark.asyncio
async def test_timer_in_silence_waits_for_the_quiet_gap_then_is_heard(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """UC1a: after the last speech ends, the announcement waits the quiet gap, then is sent and heard."""
    robot.user_speaking(True)
    clock.advance(1.0)
    robot.user_speaking(False)
    clock.advance(0.3)
    dispatcher.enqueue("pasta timer done", correlation_id="call-1")

    await dispatcher.pump()
    assert robot.injected == []

    clock.advance(0.4)
    await dispatcher.pump()
    assert robot.injected == [("pasta timer done", "speak")]

    await _hear(dispatcher, robot, clock, playback_s=2.0)
    assert _announce_kinds(events) == ["announce.queued", "announce.sent", "announce.heard"]
    assert all(e.correlation_id == "call-1" for e in events if e.kind.startswith("announce."))


@pytest.mark.asyncio
async def test_timer_firing_while_the_user_speaks_waits_for_silence(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock
) -> None:
    """UC1b: nothing is sent while the user speaks, however long; it goes out a quiet gap after they stop."""
    robot.user_speaking(True)
    dispatcher.enqueue("pasta timer done", correlation_id="call-1")
    for _ in range(10):
        clock.advance(1.0)
        await dispatcher.pump()
    assert robot.injected == []

    robot.user_speaking(False)
    clock.advance(0.5)
    await dispatcher.pump()
    assert robot.injected == []
    clock.advance(0.2)
    await dispatcher.pump()
    assert robot.injected == [("pasta timer done", "speak")]


@pytest.mark.asyncio
async def test_timer_firing_while_the_robot_speaks_waits_for_playback_to_end(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock
) -> None:
    """UC1c: an active response, then audio still playing after response.done, both hold the announcement."""
    response_id = robot.response_created()
    dispatcher.enqueue("pasta timer done", correlation_id="call-1")
    clock.advance(5.0)
    await dispatcher.pump()
    assert robot.injected == []

    robot.response_done(response_id, playback_s=3.0)
    clock.advance(3.5)  # playback ended 0.5 s ago, less than the gap
    await dispatcher.pump()
    assert robot.injected == []

    clock.advance(0.2)
    await dispatcher.pump()
    assert robot.injected == [("pasta timer done", "speak")]


@pytest.mark.asyncio
async def test_live_playback_estimate_holds_the_announcement(
    bus: EventBus, robot: FakeHandler, clock: FakeClock
) -> None:
    """UC1c: audio still queued for the speaker counts even without a conv.playback event."""
    playback_until = clock.now + 4.0
    dispatcher = AnnouncementDispatcher(bus, robot.inject, playback_estimate=lambda: playback_until)
    dispatcher.enqueue("pasta timer done")
    clock.advance(4.5)
    await dispatcher.pump()
    assert robot.injected == []
    clock.advance(0.2)
    await dispatcher.pump()
    assert robot.injected == [("pasta timer done", "speak")]


@pytest.mark.asyncio
async def test_barge_in_during_the_announcement_requeues_it_until_heard(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """UC1d: the user cuts the announcement off; it is sent again after their turn and then heard."""
    dispatcher.enqueue("pasta timer done", correlation_id="call-1")
    clock.advance(1.0)
    await dispatcher.pump()
    first_response = robot.response_created()
    clock.advance(0.5)

    robot.user_speaking(True)  # barge-in: the server cancels the response
    robot.response_done(first_response, cancelled=True)
    assert [item.attempts for item in dispatcher.pending] == [1]

    clock.advance(1.5)
    robot.user_speaking(False)
    reply = robot.response_created()  # the robot answers the user first
    clock.advance(1.0)
    robot.response_done(reply, playback_s=2.0)
    clock.advance(2.5)
    await dispatcher.pump()
    assert len(robot.injected) == 1  # still inside the quiet gap after the reply's playback

    clock.advance(0.2)
    await dispatcher.pump()
    assert len(robot.injected) == 2

    await _hear(dispatcher, robot, clock, playback_s=1.0)
    assert _announce_kinds(events) == [
        "announce.queued",
        "announce.sent",
        "announce.interrupted",
        "announce.sent",
        "announce.heard",
    ]
    interrupted = next(e for e in events if e.kind == "announce.interrupted")
    assert interrupted.payload["reason"] == "barge_in" and interrupted.payload["requeued"] is True


@pytest.mark.asyncio
async def test_speech_after_the_announcement_played_out_is_not_a_barge_in(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """The user answering once playback has ended means the announcement was heard."""
    dispatcher.enqueue("pasta timer done")
    clock.advance(1.0)
    await dispatcher.pump()
    response_id = robot.response_created()
    robot.response_done(response_id, playback_s=1.0)
    clock.advance(1.2)
    robot.user_speaking(True)  # before the next pump
    assert _announce_kinds(events)[-1] == "announce.heard"
    assert dispatcher.pending == []


@pytest.mark.asyncio
async def test_repeated_barge_ins_drop_the_announcement_after_max_retries(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """An announcement cut off more than max_retries times is dropped."""
    dispatcher.enqueue("pasta timer done")
    for _ in range(3):
        clock.advance(1.0)
        await dispatcher.pump()
        response_id = robot.response_created()
        robot.user_speaking(True)
        robot.response_done(response_id, cancelled=True)
        clock.advance(0.5)
        robot.user_speaking(False)
    assert len(robot.injected) == 3
    assert dispatcher.pending == []
    dropped = [e for e in events if e.kind == "announce.dropped"]
    assert [e.payload["reason"] for e in dropped] == ["retries_exhausted"]


@pytest.mark.asyncio
async def test_cancelled_timer_is_never_announced(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, bus: EventBus, clock: FakeClock, events: list[Event]
) -> None:
    """UC1e: a timer cancelled before it ends is dropped, not spoken."""
    bus.publish("task.cancelled", "tool_manager", {"task_id": "t1", "reason": "cancelled"}, correlation_id="call-1")
    dispatcher.enqueue("Task 'set_timer' finished: cancelled", correlation_id="call-1")
    clock.advance(5.0)
    await dispatcher.pump()
    assert robot.injected == []
    assert [e.payload.get("reason") for e in events if e.kind == "announce.dropped"] == ["cancelled"]


@pytest.mark.asyncio
async def test_item_cancelled_while_queued_is_dropped_at_dispatch(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, bus: EventBus, clock: FakeClock, events: list[Event]
) -> None:
    """Revalidation: an item whose call is cancelled or superseded while it waits is not sent."""
    robot.user_speaking(True)
    dispatcher.enqueue("old timer done", correlation_id="call-1")
    dispatcher.enqueue("other timer done", correlation_id="call-2")
    bus.publish("task.superseded", "tool_manager", {"task_id": "t1", "by": "t3"}, correlation_id="call-1")
    robot.user_speaking(False)
    clock.advance(1.0)
    await dispatcher.pump()
    assert robot.injected == [("other timer done", "speak")]
    assert [e.correlation_id for e in events if e.kind == "announce.dropped"] == ["call-1"]


@pytest.mark.asyncio
async def test_expired_item_is_dropped(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """An item past its expires_at when the conversation quiets down is dropped."""
    robot.user_speaking(True)
    dispatcher.enqueue("bus leaves in 2 minutes", expires_at=clock.now + 3.0)
    clock.advance(5.0)
    robot.user_speaking(False)
    clock.advance(1.0)
    await dispatcher.pump()
    assert robot.injected == []
    assert [e.payload.get("reason") for e in events if e.kind == "announce.dropped"] == ["expired"]


@pytest.mark.asyncio
async def test_missing_response_requeues_the_announcement(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """A response.create that never produced a response sends the announcement again."""
    dispatcher.enqueue("pasta timer done")
    clock.advance(1.0)
    await dispatcher.pump()
    clock.advance(dispatcher.response_timeout_s + 0.1)
    await dispatcher.pump()
    assert len(robot.injected) == 2
    assert next(e for e in events if e.kind == "announce.interrupted").payload["reason"] == "no_response"


@pytest.mark.asyncio
async def test_context_is_sent_without_waiting_and_without_a_response(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler
) -> None:
    """Silent context only adds an item, so it does not wait for silence."""
    robot.user_speaking(True)
    dispatcher.enqueue("meeting in 10 minutes", mode="context")
    await dispatcher.pump()
    assert robot.injected == [("meeting in 10 minutes", "context")]


@pytest.mark.asyncio
async def test_higher_priority_goes_first(
    dispatcher: AnnouncementDispatcher, robot: FakeHandler, clock: FakeClock
) -> None:
    """Queued items are sent by priority, then in arrival order."""
    robot.user_speaking(True)
    dispatcher.enqueue("low", priority="low")
    dispatcher.enqueue("normal")
    dispatcher.enqueue("urgent", priority="urgent")
    assert [item.text for item in dispatcher.pending] == ["urgent", "normal", "low"]


@pytest.mark.asyncio
async def test_failed_injection_keeps_the_item(bus: EventBus, clock: FakeClock) -> None:
    """With no session, the item stays queued for the next attempt."""

    async def no_session(text: str, mode: InjectMode) -> None:
        raise RuntimeError("inject: no active session")

    dispatcher = AnnouncementDispatcher(bus, no_session)
    dispatcher.enqueue("pasta timer done")
    clock.advance(1.0)
    await dispatcher.pump()
    assert [item.text for item in dispatcher.pending] == ["pasta timer done"]
