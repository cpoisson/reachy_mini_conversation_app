"""Announcement announcer timing, driven by a fake clock and a fake handler (timer scenarios)."""

from collections.abc import Callable

import pytest

import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.announcer import Announcer, InjectMode, InjectStatus, InjectOutcome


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
        self.next_status: InjectStatus = "created"
        self.during_inject: Callable[[], None] | None = None
        self._responses = 0
        self._announcements: dict[str, str | None] = {}  # response id -> announcement id

    async def inject(self, text: str, mode: InjectMode, item_id: str) -> InjectOutcome:
        """Record what the announcer sent and answer like the server would."""
        self.injected.append((text, mode))
        if self.during_inject is not None:
            self.during_inject()
        if mode == "context":
            return InjectOutcome("added")
        if self.next_status != "created":
            return InjectOutcome(self.next_status)
        return InjectOutcome("created", response_id=self.response_created(item_id))

    def user_speaking(self, on: bool) -> None:
        """Report the user starting or stopping speech; starting opens a turn."""
        self.bus.publish("conv.user_speaking", "handler", {"on": on})
        if on:
            self.bus.publish("conv.turn", "handler", {"state": "open"})

    def response_created(self, item_id: str | None = None) -> str:
        """Report a new response, answering any open turn unless it is an announcement, and return its id."""
        self._responses += 1
        response_id = f"resp-{self._responses}"
        self._announcements[response_id] = item_id
        self.bus.publish(
            "conv.response", "handler", {"state": "created", "response_id": response_id, "announce_item_id": item_id}
        )
        if item_id is None:
            self.bus.publish("conv.turn", "handler", {"state": "answered", "response_id": response_id})
        return response_id

    def audio_started(self, response_id: str) -> None:
        """Report the response's audio starting to play now."""
        self.bus.publish("conv.audio_started", "handler", {"response_id": response_id, "at": self.bus.clock()})

    def response_done(self, response_id: str, *, state: str = "done", playback_s: float = 0.0) -> None:
        """Report a response ending, with its audio playing for ``playback_s`` more."""
        self.bus.publish("conv.playback", "handler", {"until": self.bus.clock() + playback_s})
        self.bus.publish(
            "conv.response",
            "handler",
            {"state": state, "response_id": response_id, "announce_item_id": self._announcements.get(response_id)},
        )

    def user_turn(self, clock: FakeClock, *, speech_s: float = 1.0, playback_s: float = 1.0) -> None:
        """Play a user turn and the robot's answer to it."""
        self.user_speaking(True)
        clock.advance(speech_s)
        self.user_speaking(False)
        clock.advance(0.8)
        reply = self.response_created()
        clock.advance(0.5)
        self.response_done(reply, playback_s=playback_s)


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
def announcer(bus: EventBus, robot: FakeHandler) -> Announcer:
    """Provide a announcer with a 600 ms quiet gap, in a conversation too, and two retries."""
    return Announcer(bus, robot.inject, quiet_gap_s=0.6, conversation_gap_s=0.6, max_retries=2)


def _announce_kinds(events: list[Event]) -> list[str]:
    return [e.kind for e in events if e.kind.startswith("announce.")]


def _last_response_id(events: list[Event]) -> str:
    return str([e for e in events if e.kind == "conv.response"][-1].payload["response_id"])


async def _play_out(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event], playback_s: float
) -> None:
    """Finish the announcement's response and play its audio to the end."""
    clock.advance(1.0)
    robot.response_done(_last_response_id(events), playback_s=playback_s)
    clock.advance(playback_s)
    await announcer.pump()


@pytest.mark.asyncio
async def test_timer_in_silence_waits_for_the_quiet_gap_then_is_heard(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """After the robot's last reply has played, the announcement waits the quiet gap, then is heard."""
    robot.user_turn(clock, playback_s=1.0)
    clock.advance(1.3)  # playback ended 0.3 s ago
    announcer.enqueue("pasta timer done", correlation_id="call-1")

    await announcer.pump()
    assert robot.injected == []

    clock.advance(0.4)
    await announcer.pump()
    assert robot.injected == [("pasta timer done", "speak")]

    await _play_out(announcer, robot, clock, events, playback_s=2.0)
    assert _announce_kinds(events) == ["announce.queued", "announce.sent", "announce.heard"]
    assert all(e.correlation_id == "call-1" for e in events if e.kind.startswith("announce."))


@pytest.mark.asyncio
async def test_timer_firing_while_the_user_speaks_waits_for_their_turn_to_be_answered(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock
) -> None:
    """Nothing goes out while the user speaks, nor while their turn waits for the robot's reply."""
    robot.user_speaking(True)
    announcer.enqueue("pasta timer done", correlation_id="call-1")
    for _ in range(5):
        clock.advance(1.0)
        await announcer.pump()
    robot.user_speaking(False)
    clock.advance(2.0)  # transcription and generation take longer than the quiet gap
    await announcer.pump()
    assert robot.injected == []

    reply = robot.response_created()
    clock.advance(1.0)
    robot.response_done(reply, playback_s=1.0)
    clock.advance(1.5)
    await announcer.pump()
    assert robot.injected == []
    clock.advance(0.2)
    await announcer.pump()
    assert robot.injected == [("pasta timer done", "speak")]


@pytest.mark.asyncio
async def test_unanswered_turn_stops_blocking_after_the_turn_timeout(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock
) -> None:
    """A turn the server never answers does not hold announcements forever."""
    robot.user_speaking(True)
    robot.user_speaking(False)
    announcer.enqueue("pasta timer done")
    clock.advance(announcer.turn_timeout_s - 1)
    await announcer.pump()
    assert robot.injected == []
    clock.advance(1.1)
    await announcer.pump()
    assert len(robot.injected) == 1


@pytest.mark.asyncio
async def test_timer_firing_while_the_robot_speaks_waits_for_playback_to_end(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock
) -> None:
    """An active response, then audio still playing after response.done, both hold the announcement."""
    response_id = robot.response_created()
    announcer.enqueue("pasta timer done", correlation_id="call-1")
    clock.advance(5.0)
    await announcer.pump()
    assert robot.injected == []

    robot.response_done(response_id, playback_s=3.0)
    clock.advance(3.5)  # playback ended 0.5 s ago, less than the gap
    await announcer.pump()
    assert robot.injected == []

    clock.advance(0.2)
    await announcer.pump()
    assert robot.injected == [("pasta timer done", "speak")]


@pytest.mark.asyncio
async def test_playback_estimate_moving_later_holds_the_announcement(
    announcer: Announcer, robot: FakeHandler, bus: EventBus, clock: FakeClock
) -> None:
    """A later conv.playback estimate, as audio keeps arriving, pushes the announcement back."""
    announcer.enqueue("pasta timer done")
    bus.publish("conv.playback", "handler", {"until": clock.now + 2.0})
    clock.advance(1.0)
    bus.publish("conv.playback", "handler", {"until": clock.now + 2.0})
    clock.advance(2.5)
    await announcer.pump()
    assert robot.injected == []
    clock.advance(0.2)
    await announcer.pump()
    assert len(robot.injected) == 1


@pytest.mark.asyncio
async def test_handler_busy_holds_the_announcement(bus: EventBus, robot: FakeHandler, clock: FakeClock) -> None:
    """The handler's own pending response request keeps the announcer from creating one."""
    sender_idle = False
    announcer = Announcer(bus, robot.inject, can_create=lambda: sender_idle)
    announcer.enqueue("pasta timer done")
    clock.advance(5.0)
    await announcer.pump()
    assert robot.injected == []
    sender_idle = True
    await announcer.pump()
    assert len(robot.injected) == 1


@pytest.mark.asyncio
async def test_barge_in_that_cancels_the_announcement_requeues_it_until_heard(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """The user cuts the announcement off; it is sent again after their turn and then heard."""
    announcer.enqueue("pasta timer done", correlation_id="call-1")
    clock.advance(1.0)
    await announcer.pump()
    first_response = _last_response_id(events)
    robot.audio_started(first_response)
    clock.advance(1.5)

    robot.user_speaking(True)  # barge-in: the server cancels the response
    robot.response_done(first_response, state="cancelled")
    assert [item.attempts for item in announcer.pending] == [1]

    clock.advance(1.5)
    robot.user_speaking(False)
    clock.advance(0.8)
    reply = robot.response_created()  # the robot answers the user first
    clock.advance(1.0)
    robot.response_done(reply, playback_s=2.0)
    clock.advance(2.5)
    await announcer.pump()
    assert len(robot.injected) == 1  # still inside the quiet gap after the reply's playback

    clock.advance(0.2)
    await announcer.pump()
    assert len(robot.injected) == 2

    await _play_out(announcer, robot, clock, events, playback_s=1.0)
    assert _announce_kinds(events) == [
        "announce.queued",
        "announce.sent",
        "announce.interrupted",
        "announce.sent",
        "announce.heard",
    ]
    interrupted = next(e for e in events if e.kind == "announce.interrupted")
    assert (interrupted.payload["reason"], interrupted.payload["requeued"]) == ("response_cancelled", True)
    assert interrupted.payload["played_s"] == 1.5


@pytest.mark.asyncio
async def test_speech_that_does_not_stop_the_robot_is_not_a_barge_in(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """Local VAD ducking or a dismissed interruption leaves the robot talking: the announcement is heard once."""
    announcer.enqueue("pasta timer done")
    clock.advance(1.0)
    await announcer.pump()
    robot.bus.publish("conv.user_speaking", "handler", {"on": True, "local": True, "server": False})
    clock.advance(0.3)
    robot.bus.publish("conv.user_speaking", "handler", {"on": False, "local": False, "server": False})
    await _play_out(announcer, robot, clock, events, playback_s=1.0)
    assert len(robot.injected) == 1
    assert _announce_kinds(events) == ["announce.queued", "announce.sent", "announce.heard"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "reason"),
    [("playback", "playback_interrupted"), ("failed", "response_failed")],
)
async def test_interrupted_playback_or_failed_response_requeues(
    announcer: Announcer,
    robot: FakeHandler,
    clock: FakeClock,
    events: list[Event],
    ending: str,
    reason: str,
) -> None:
    """Audio cut off on the robot, or a response that failed, means the announcement was not heard."""
    announcer.enqueue("pasta timer done")
    clock.advance(1.0)
    await announcer.pump()
    response_id = _last_response_id(events)
    robot.audio_started(response_id)
    if ending == "playback":
        robot.response_done(response_id, playback_s=2.0)
        clock.advance(1.0)
        robot.bus.publish("conv.playback", "handler", {"until": clock.now, "interrupted": True})
    else:
        robot.response_done(response_id, state="failed")
    assert [e.payload.get("reason") for e in events if e.kind == "announce.interrupted"] == [reason]
    assert len(announcer.pending) == 1


@pytest.mark.asyncio
async def test_speech_before_the_response_starts_keeps_the_item_in_flight(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """Speech while the create is on its way does not re-queue: the response's outcome decides."""
    announcer.enqueue("pasta timer done")
    robot.during_inject = lambda: robot.bus.publish("conv.playback", "handler", {"until": 0.0, "interrupted": True})
    clock.advance(1.0)
    await announcer.pump()
    await _play_out(announcer, robot, clock, events, playback_s=0.5)
    assert _announce_kinds(events) == ["announce.queued", "announce.sent", "announce.heard"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["rejected", "gave_up"])
async def test_refused_create_is_retried(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event], status: InjectStatus
) -> None:
    """A create the server refused, or never answered, is sent again later."""
    announcer.enqueue("pasta timer done")
    robot.next_status = status
    clock.advance(1.0)
    await announcer.pump()
    assert "announce.sent" not in _announce_kinds(events)
    robot.next_status = "created"
    clock.advance(1.0)
    await announcer.pump()
    assert len(robot.injected) == 2
    assert _announce_kinds(events)[-2:] == ["announce.interrupted", "announce.sent"]


@pytest.mark.asyncio
async def test_create_accepted_after_all_is_followed(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """A response tagged with a queued item's id means the server took it: follow it rather than resend."""
    item = announcer.enqueue("pasta timer done")
    robot.next_status = "gave_up"
    clock.advance(1.0)
    await announcer.pump()
    robot.response_created(item.id)
    await _play_out(announcer, robot, clock, events, playback_s=0.5)
    assert len(robot.injected) == 1
    assert _announce_kinds(events)[-2:] == ["announce.sent", "announce.heard"]


@pytest.mark.asyncio
async def test_busy_handler_keeps_the_item_without_counting_an_attempt(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """The handler declining at the last moment is not a failed attempt."""
    announcer.enqueue("pasta timer done")
    robot.next_status = "busy"
    clock.advance(1.0)
    await announcer.pump()
    assert [item.attempts for item in announcer.pending] == [0]
    assert _announce_kinds(events) == ["announce.queued"]


@pytest.mark.asyncio
async def test_repeated_barge_ins_drop_the_announcement_after_max_retries(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """An announcement cut off more than max_retries times, each time after a second of it, is dropped."""
    announcer.enqueue("pasta timer done")
    for _ in range(3):
        clock.advance(1.0)
        await announcer.pump()
        robot.audio_started(_last_response_id(events))
        clock.advance(1.0)
        robot.response_done(_last_response_id(events), state="cancelled")
    assert len(robot.injected) == 3
    assert announcer.pending == []
    dropped = [e for e in events if e.kind == "announce.dropped"]
    assert [e.payload["reason"] for e in dropped] == ["retries_exhausted"]


@pytest.mark.asyncio
async def test_cancelled_timer_is_never_announced(
    announcer: Announcer, robot: FakeHandler, bus: EventBus, clock: FakeClock, events: list[Event]
) -> None:
    """A timer cancelled before it ends is dropped, not spoken."""
    bus.publish("task.cancelled", "tool_manager", {"task_id": "t1", "reason": "user"}, correlation_id="call-1")
    announcer.enqueue("Task 'set_timer' finished: cancelled", correlation_id="call-1")
    clock.advance(5.0)
    await announcer.pump()
    assert robot.injected == []
    assert [e.payload.get("reason") for e in events if e.kind == "announce.dropped"] == ["cancelled"]


@pytest.mark.asyncio
async def test_item_superseded_by_task_id_while_queued_is_dropped(
    announcer: Announcer, robot: FakeHandler, bus: EventBus, clock: FakeClock, events: list[Event]
) -> None:
    """Revalidation: a task replaced while its result waits is not announced, matched by its task id."""
    bus.publish("tool.accepted", "tool_manager", {"call_id": "call-1", "task_id": "t1"}, correlation_id="call-1")
    robot.user_speaking(True)
    announcer.enqueue("old timer done", correlation_id="call-1")
    announcer.enqueue("other timer done", correlation_id="call-2")
    bus.publish("task.superseded", "router", {"task_id": "t1", "by": "t3"})
    robot.user_speaking(False)
    robot.response_done(robot.response_created())
    clock.advance(1.0)
    await announcer.pump()
    assert robot.injected == [("other timer done", "speak")]
    dropped = [e for e in events if e.kind == "announce.dropped"]
    assert [(e.correlation_id, e.payload["reason"]) for e in dropped] == [("call-1", "superseded")]
    queued = next(e for e in events if e.kind == "announce.queued")
    assert (queued.payload["text"], queued.payload["task_id"]) == ("old timer done", "t1")


@pytest.mark.asyncio
async def test_expired_item_is_dropped(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """An item past its expires_at when the conversation quiets down is dropped."""
    robot.user_speaking(True)
    announcer.enqueue("bus leaves in 2 minutes", expires_at=clock.now + 3.0)
    clock.advance(5.0)
    robot.user_speaking(False)
    robot.response_created()
    clock.advance(1.0)
    await announcer.pump()
    assert robot.injected == []
    assert [e.payload.get("reason") for e in events if e.kind == "announce.dropped"] == ["expired"]


@pytest.mark.asyncio
async def test_item_already_expired_when_queued_is_dropped_as_stale(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """A timer that rang too long ago (past its expires_at on arrival) is dropped at once, with its task id."""
    announcer.enqueue("timer rang 15 min ago", correlation_id="call-1", task_id="timer-1", expires_at=clock.now - 1)
    clock.advance(5.0)
    await announcer.pump()
    assert robot.injected == []
    dropped = [e for e in events if e.kind == "announce.dropped"]
    assert [(e.payload["reason"], e.payload["task_id"]) for e in dropped] == [("stale", "timer-1")]


@pytest.mark.asyncio
async def test_text_is_rendered_when_sent_not_when_queued(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """A timer held by a long user turn says how late it is when it is finally said."""
    queued_at = clock.now
    robot.user_speaking(True)
    announcer.enqueue("rang", render=lambda: f"rang {clock.now - queued_at:.0f} s ago")
    clock.advance(30.0)
    robot.user_speaking(False)
    robot.response_done(robot.response_created())
    clock.advance(1.0)
    await announcer.pump()
    assert robot.injected == [("rang 31 s ago", "speak")]
    sent = next(e for e in events if e.kind == "announce.sent")
    assert sent.payload["text"] == "rang 31 s ago"


@pytest.mark.asyncio
async def test_close_drops_what_is_queued_or_in_flight(
    announcer: Announcer, robot: FakeHandler, bus: EventBus, clock: FakeClock, events: list[Event]
) -> None:
    """A handler replaced by a backend restart closes its announcer, once: every unheard item is reported dropped."""
    announcer.enqueue("first", correlation_id="call-1")
    announcer.enqueue("second", correlation_id="call-2")
    clock.advance(1.0)
    await announcer.pump()
    assert robot.injected == [("first", "speak")]

    announcer.close("restart")
    announcer.close("restart")

    dropped = [e for e in events if e.kind == "announce.dropped"]
    assert [(e.correlation_id, e.payload["reason"]) for e in dropped] == [("call-1", "restart"), ("call-2", "restart")]
    assert announcer.pending == []


@pytest.mark.asyncio
async def test_context_is_sent_without_waiting_and_without_a_response(
    announcer: Announcer, robot: FakeHandler, events: list[Event]
) -> None:
    """Silent context only adds an item, so it does not wait for silence."""
    robot.user_speaking(True)
    announcer.enqueue("meeting in 10 minutes", mode="context")
    await announcer.pump()
    assert robot.injected == [("meeting in 10 minutes", "context")]
    assert _announce_kinds(events) == ["announce.queued", "announce.sent"]


@pytest.mark.asyncio
async def test_higher_priority_goes_first(announcer: Announcer, robot: FakeHandler) -> None:
    """Queued items are sent by priority, then in arrival order."""
    robot.user_speaking(True)
    announcer.enqueue("low", priority="low")
    announcer.enqueue("normal")
    announcer.enqueue("urgent", priority="urgent")
    assert [item.text for item in announcer.pending] == ["urgent", "normal", "low"]


@pytest.mark.asyncio
async def test_failed_injection_keeps_the_item_and_reports_nothing_sent(
    bus: EventBus, clock: FakeClock, events: list[Event]
) -> None:
    """Any error while injecting keeps the item queued, and no announce.sent is published."""

    async def broken(text: str, mode: InjectMode, item_id: str) -> InjectOutcome:
        raise ConnectionError("socket closed")

    announcer = Announcer(bus, broken)
    announcer.enqueue("meeting in 10 minutes", mode="context")
    announcer.enqueue("pasta timer done", priority="high")
    clock.advance(1.0)
    await announcer.pump()
    assert [item.text for item in announcer.pending] == ["pasta timer done", "meeting in 10 minutes"]
    assert "announce.sent" not in _announce_kinds(events)


@pytest.mark.asyncio
async def test_refusals_do_not_spend_retries(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """Three refused creates in a row, then an accepted one: the announcement is still heard."""
    announcer.enqueue("pasta timer done")
    robot.next_status = "rejected"
    for _ in range(3):
        clock.advance(1.0)
        await announcer.pump()
    robot.next_status = "created"
    clock.advance(1.0)
    await announcer.pump()
    await _play_out(announcer, robot, clock, events, playback_s=0.5)

    assert len(robot.injected) == 4
    assert _announce_kinds(events)[-2:] == ["announce.sent", "announce.heard"]
    assert [e.payload["counted"] for e in events if e.kind == "announce.interrupted"] == [False] * 3


@pytest.mark.asyncio
async def test_session_close_does_not_spend_a_retry(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """A response cut short by a closing session is re-queued without counting against the retries."""
    announcer.enqueue("pasta timer done")
    clock.advance(1.0)
    await announcer.pump()
    robot.bus.publish(
        "conv.response",
        "handler",
        {"state": "cancelled", "response_id": _last_response_id(events), "reason": "session_closed"},
    )
    assert [item.attempts for item in announcer.pending] == [0]


@pytest.mark.asyncio
@pytest.mark.parametrize(("played_s", "counted"), [(None, False), (0.9, False), (1.0, True)])
async def test_a_cut_off_counts_only_once_a_second_of_it_was_heard(
    announcer: Announcer,
    robot: FakeHandler,
    clock: FakeClock,
    events: list[Event],
    played_s: float | None,
    counted: bool,
) -> None:
    """Cancelled before its audio started, or within the first second of it, the announcement is sent again freely."""
    announcer.enqueue("pasta timer done")
    clock.advance(1.0)
    await announcer.pump()
    response_id = _last_response_id(events)
    clock.advance(0.3)
    if played_s is not None:
        robot.audio_started(response_id)
        clock.advance(played_s)
    robot.user_speaking(True)
    robot.response_done(response_id, state="cancelled")

    interrupted = next(e for e in events if e.kind == "announce.interrupted")
    reason = "response_cancelled" if counted else "cut_before_heard"
    assert (interrupted.payload["reason"], interrupted.payload["counted"]) == (reason, counted)
    assert [item.attempts for item in announcer.pending] == [int(counted)]


async def _cut_after_send(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event], *, heard_s: float
) -> None:
    """Wait until the announcement goes out, then let the user cut it off after ``heard_s`` of its audio."""
    sent = len(robot.injected)
    while len(robot.injected) == sent:
        clock.advance(0.1)
        await announcer.pump()
    response_id = _last_response_id(events)
    robot.audio_started(response_id)
    clock.advance(heard_s)
    robot.user_speaking(True)
    robot.response_done(response_id, state="cancelled")
    clock.advance(1.0)
    robot.user_speaking(False)
    robot.response_done(robot.response_created(), playback_s=1.0)


@pytest.mark.asyncio
async def test_high_priority_item_is_never_dropped_and_cues_the_user_once(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """A timer heard and cut off again and again stays queued; after two cuts the cue plays once, then it waits longer."""
    cues: list[float] = []
    announcer._cue = lambda: cues.append(clock.now)
    announcer.enqueue("pasta timer done", correlation_id="call-1", priority="high")
    for _ in range(5):
        await _cut_after_send(announcer, robot, clock, events, heard_s=1.5)
    assert [item.attempts for item in announcer.pending] == [5]
    assert "announce.dropped" not in _announce_kinds(events)
    assert len(cues) == 1 and _announce_kinds(events).count("announce.cue") == 1
    cue = next(e for e in events if e.kind == "announce.cue")
    assert (cue.correlation_id, cue.payload["attempt"]) == ("call-1", 2)

    # The robot's reply to the user ended 1 s after their speech; the held timer waits the cued gap after it.
    clock.advance(1.0 + announcer.cued_gap_s - 0.1)
    await announcer.pump()
    assert len(robot.injected) == 5
    clock.advance(0.2)
    await announcer.pump()
    assert len(robot.injected) == 6
    await _play_out(announcer, robot, clock, events, playback_s=1.0)
    assert _announce_kinds(events)[-1] == "announce.heard"


@pytest.mark.asyncio
async def test_gap_is_longer_in_a_conversation_than_when_idle(
    bus: EventBus, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """2 s of silence after a turn within the conversation window; 600 ms when only announcements were heard."""
    announcer = Announcer(bus, robot.inject)
    robot.user_turn(clock, playback_s=1.0)
    announcer.enqueue("pasta timer done")
    clock.advance(1.0 + 1.9)  # playback ended 1.9 s ago
    await announcer.pump()
    assert len(robot.injected) == 0
    clock.advance(0.2)
    await announcer.pump()
    assert len(robot.injected) == 1
    clock.advance(5.0)
    robot.response_done(_last_response_id(events), playback_s=3.0)
    clock.advance(3.0)  # the announcement played; the user's turn is now more than 10 s old
    await announcer.pump()
    announcer.enqueue("tea timer done")
    clock.advance(0.5)
    await announcer.pump()
    assert len(robot.injected) == 1
    clock.advance(0.2)
    await announcer.pump()
    assert len(robot.injected) == 2


@pytest.mark.asyncio
async def test_unheard_cut_off_is_retracted_and_a_high_priority_item_retries_at_the_quiet_gap(
    bus: EventBus, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """Cut before its audio: taken back, then sent the quiet gap after the reply to the user, not the conversation gap."""
    retracted: list[str] = []
    announcer = Announcer(bus, robot.inject, retract=retracted.append)
    item = announcer.enqueue("pasta timer done", priority="high")
    clock.advance(1.0)
    await announcer.pump()
    robot.user_speaking(True)
    robot.response_done(_last_response_id(events), state="cancelled")
    assert retracted == [item.id]

    clock.advance(1.0)
    robot.user_speaking(False)
    robot.response_done(robot.response_created(), playback_s=1.0)
    clock.advance(1.0 + 0.5)
    await announcer.pump()
    assert len(robot.injected) == 1
    clock.advance(0.2)
    await announcer.pump()
    assert len(robot.injected) == 2

    robot.audio_started(_last_response_id(events))
    clock.advance(1.5)
    robot.user_speaking(True)
    robot.response_done(_last_response_id(events), state="cancelled")
    assert retracted == [item.id]  # heard for 1.5 s: it stays in the conversation


@pytest.mark.asyncio
async def test_only_an_announcement_cut_off_unheard_can_be_heard_in_the_conversation(
    announcer: Announcer, robot: FakeHandler, clock: FakeClock, events: list[Event]
) -> None:
    """A queued item never sent stays queued; once cut off unheard, a reply telling the user settles it."""
    announcer.enqueue("pasta timer done", task_id="timer-1", correlation_id="call-1")
    announcer.heard_in_conversation("timer-1", by="task_status")
    assert len(announcer.pending) == 1

    clock.advance(1.0)
    await announcer.pump()
    robot.response_done(_last_response_id(events), state="cancelled")
    announcer.heard_in_conversation("timer-1", by="task_status")
    assert announcer.pending == []
    heard = [e for e in events if e.kind == "announce.heard"]
    assert [(e.payload["via"], e.payload["by"], e.correlation_id) for e in heard] == [
        ("user_turn", "task_status", "call-1")
    ]


def test_former_flag_name_still_turns_the_announcer_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """ANNOUNCEMENT_DISPATCHER_ENABLED is read when ANNOUNCER_ENABLED is unset; ANNOUNCER_ENABLED wins when both are."""
    monkeypatch.delenv("ANNOUNCER_ENABLED", raising=False)
    monkeypatch.setenv("ANNOUNCEMENT_DISPATCHER_ENABLED", "true")
    try:
        config_mod.refresh_runtime_config_from_env()
        assert config_mod.config.ANNOUNCER_ENABLED is True
        monkeypatch.setenv("ANNOUNCER_ENABLED", "false")
        config_mod.refresh_runtime_config_from_env()
        assert config_mod.config.ANNOUNCER_ENABLED is False
    finally:
        monkeypatch.delenv("ANNOUNCER_ENABLED")
        monkeypatch.delenv("ANNOUNCEMENT_DISPATCHER_ENABLED")
        config_mod.refresh_runtime_config_from_env()
