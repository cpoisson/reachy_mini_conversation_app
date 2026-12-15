"""Announcer: the one place that decides when the robot speaks on its own.

It follows conversation state from the event bus (user speech, open user turn, active response,
estimated playback end) and sends a queued announcement only once the user is silent, their last
turn has been answered, no response is active and playback has ended plus a quiet gap. The gap is
longer while a conversation is going on. Each item is rechecked just before sending (its task
cancelled or superseded, its result withdrawn, expired, or no longer valid). Its response is recognised by the
announcement id it carries; if that response is cancelled or fails, or its playback is interrupted,
the item is queued again. A cut-off spends a retry only once the user heard a second or so of it;
cut sooner, its input is taken back out of the conversation, so the model does not know what the
user never heard. A high-priority item is never dropped for retries, and after two counted cut-offs
the robot shows it is waiting to speak and holds the item for a longer silence. A queued item the
conversation already told the user about (see :meth:`Announcer.heard_in_conversation`)
is not said again.
"""

import uuid
import asyncio
import logging
from enum import Enum
from typing import Literal
from collections import OrderedDict
from dataclasses import field, dataclass
from collections.abc import Callable, Awaitable

from reachy_mini_conversation_app.events import PRIORITY_RANK, Event, EventBus, Priority


logger = logging.getLogger(__name__)

InjectMode = Literal["context", "speak"]
# created: the server started the response; rejected: it refused the create; gave_up: no answer in time;
# busy: the handler could not create a response right now; added: a context item was added.
InjectStatus = Literal["created", "rejected", "gave_up", "busy", "added"]


@dataclass(frozen=True)
class InjectOutcome:
    """What became of one injection."""

    status: InjectStatus
    response_id: str | None = None
    reason: str | None = None


# (text, mode, announcement id) -> outcome; the id comes back on the response it creates.
Inject = Callable[[str, InjectMode, str], Awaitable[InjectOutcome]]

SOURCE = "dispatcher"  # its former name, kept: the source of its events in traces
DEFAULT_QUIET_GAP_S = 0.6
# Used instead of the quiet gap while the user spoke or the robot answered within the conversation window:
# someone who pauses mid-conversation often goes on, and would cut the announcement off.
DEFAULT_CONVERSATION_GAP_S = 2.0
DEFAULT_CONVERSATION_WINDOW_S = 10.0
# A cut-off counts as an attempt only after this much of the announcement's audio played.
DEFAULT_HEARD_AFTER_S = 1.0
# Silence a high-priority item waits for once the cue was shown.
DEFAULT_CUED_GAP_S = 4.0
DEFAULT_MAX_RETRIES = 2
_CUE_AFTER_CUTS = 2
# A turn the server never answers (no response, no empty transcript) stops blocking after this long,
# counted from the end of the user's speech.
DEFAULT_TURN_TIMEOUT_S = 10.0
_POLL_INTERVAL_S = 0.1
_MAX_CLOSED_IDS = 512


@dataclass
class Announcement:
    """Something to tell the user, tied to the tool call and task it reports on."""

    text: str
    correlation_id: str | None = None  # the tool call's id
    render: Callable[[], str] | None = None  # rebuilds ``text`` just before it is sent
    valid: Callable[[], bool] | None = None  # False once there is nothing left to say: dropped before sending
    task_id: str | None = None
    mode: InjectMode = "speak"
    priority: Priority = "normal"  # high and urgent are never dropped for retries
    expires_at: float | None = None
    attempts: int = 0
    cut_unheard: bool = False  # sent and cut off before the user heard it
    enqueued_at: float = 0.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def persistent(self) -> bool:
        """Whether cut-offs never drop it: only its expiry or its task closing does."""
        return PRIORITY_RANK[self.priority] >= PRIORITY_RANK["high"]


class _Phase(Enum):
    SENT = "sent"  # create sent, waiting for the server to accept it
    SPEAKING = "speaking"  # its response is being generated
    PLAYING = "playing"  # response done, audio still playing


class Announcer:
    """Queue announcements and send each one when the robot can speak without talking over anyone."""

    def __init__(
        self,
        bus: EventBus,
        inject: Inject,
        *,
        can_create: Callable[[], bool] = lambda: True,
        cue: Callable[[], None] = lambda: None,
        retract: Callable[[str], None] = lambda _item_id: None,
        quiet_gap_s: float = DEFAULT_QUIET_GAP_S,
        conversation_gap_s: float = DEFAULT_CONVERSATION_GAP_S,
        conversation_window_s: float = DEFAULT_CONVERSATION_WINDOW_S,
        heard_after_s: float = DEFAULT_HEARD_AFTER_S,
        cued_gap_s: float = DEFAULT_CUED_GAP_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        turn_timeout_s: float = DEFAULT_TURN_TIMEOUT_S,
    ) -> None:
        """Follow ``bus``; ``can_create`` reports whether the handler has no response request of its own pending.

        ``cue`` shows the user, without words, that the robot is waiting to say something. ``retract`` takes the
        input of an announcement (by id) that was cut off unheard back out of the conversation.
        """
        self._bus = bus
        self._clock = bus.clock
        self._inject = inject
        self._can_create = can_create
        self._cue = cue
        self._retract = retract
        self.quiet_gap_s = quiet_gap_s
        self.conversation_gap_s = conversation_gap_s
        self.conversation_window_s = conversation_window_s
        self.heard_after_s = heard_after_s
        self.cued_gap_s = cued_gap_s
        self.max_retries = max_retries
        self.turn_timeout_s = turn_timeout_s

        self._queue: list[Announcement] = []
        self._in_flight: Announcement | None = None
        self._phase = _Phase.SENT
        self._in_flight_response_id: str | None = None
        self._audio_from: float | None = None  # when the in-flight response's audio started playing

        self._user_speaking = False
        self._turn_open = False
        self._active_response_id: str | None = None
        self._response_active = False
        self._quiet_since = float("-inf")
        self._conversation_at = float("-inf")  # last user speech, turn or response other than an announcement
        self._playback_until = 0.0
        self._task_ids: OrderedDict[str, str] = OrderedDict()  # task id -> call id, from tool.accepted
        # call id -> "cancelled" or "superseded", for tasks closed before their announcement was heard
        self._closed_ids: OrderedDict[str, str] = OrderedDict()
        self._wake = asyncio.Event()

        self._unsubscribe: Callable[[], None] | None = bus.subscribe(
            self._on_event,
            {
                "conv.user_speaking",
                "conv.turn",
                "conv.response",
                "conv.playback",
                "conv.audio_started",
                "tool.accepted",
                "task.cancelled",
                "task.superseded",
                "task.withdrawn",
            },
        )

    @property
    def pending(self) -> list[Announcement]:
        """Announcements waiting to be sent, next first."""
        return list(self._queue)

    def enqueue(
        self,
        text: str,
        *,
        correlation_id: str | None = None,
        task_id: str | None = None,
        mode: InjectMode = "speak",
        priority: Priority = "normal",
        expires_at: float | None = None,
        render: Callable[[], str] | None = None,
        valid: Callable[[], bool] | None = None,
    ) -> Announcement:
        """Queue ``text``; it is sent by the next :meth:`pump` that finds the conversation quiet.

        ``render``, if given, rebuilds the text at each send (a timer says how late it is then). An item
        already past ``expires_at`` is dropped at once as ``stale``. ``valid``, if given, is asked before each send:
        once it answers False the item is dropped (reason ``invalid``).
        """
        if task_id is None:
            task_id = next((task for task, call in self._task_ids.items() if call == correlation_id), None)
        item = Announcement(
            text=text,
            correlation_id=correlation_id,
            render=render,
            valid=valid,
            task_id=task_id,
            mode=mode,
            priority=priority,
            expires_at=expires_at,
            enqueued_at=self._clock(),
        )
        self._publish("announce.queued", item, text=text)
        if correlation_id is not None and correlation_id in self._closed_ids:
            self._publish("announce.dropped", item, reason=self._closed_ids[correlation_id])
            return item
        if expires_at is not None and item.enqueued_at >= expires_at:
            self._publish("announce.dropped", item, reason="stale")
            return item
        self._queue_item(item)
        self._wake.set()
        return item

    def heard_in_conversation(self, task_id: str, *, by: str) -> None:
        """Mark heard the queued announcement of ``task_id`` cut off unheard: a reply to the user told them instead."""
        item = next((item for item in self._queue if item.task_id == task_id and item.cut_unheard), None)
        if item is None:
            return
        self._queue.remove(item)
        self._publish("announce.heard", item, via="user_turn", by=by)

    def close(self, reason: str) -> None:
        """Stop following the bus and drop what is queued or in flight with ``reason`` (restart, shutdown).

        An announcement cut off this way may already have been partly heard; whoever queues it again (the
        timer scheduler) delivers it at least once, possibly twice.
        """
        if self._unsubscribe is None:
            return
        self._unsubscribe()
        self._unsubscribe = None
        items = ([self._in_flight] if self._in_flight is not None else []) + self._queue
        self._in_flight = None
        self._queue = []
        for item in items:
            self._publish("announce.dropped", item, reason=reason)

    async def run(self) -> None:
        """Pump until cancelled, waking on each event and at least every poll interval."""
        while True:
            try:
                await self.pump()
            except Exception as exc:
                logger.warning("Announcement dispatch failed: %s", exc)
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), _POLL_INTERVAL_S)
            except asyncio.TimeoutError:
                pass

    async def pump(self) -> None:
        """Settle the announcement in flight, then send the next one if the conversation allows it."""
        now = self._clock()
        if self._in_flight is not None:
            if self._phase is _Phase.PLAYING and now >= self._playback_until:
                self._heard()
            if self._in_flight is not None:
                return

        self._drop_stale(now)
        if not self._queue:
            return
        item = self._queue[0]
        if item.mode == "speak" and not self._may_speak(now, item):
            return
        self._queue.pop(0)
        if item.mode == "speak":
            self._in_flight = item
            self._phase = _Phase.SENT
            self._in_flight_response_id = None
        if item.render is not None:
            item.text = item.render()
        try:
            outcome = await self._inject(item.text, item.mode, item.id)
        except asyncio.CancelledError:
            self._put_back(item)
            raise
        except Exception as exc:
            logger.warning("Announcement %s not sent, kept for later: %s", item.id, exc)
            self._put_back(item)
            return
        self._settle(item, outcome)

    def _settle(self, item: Announcement, outcome: InjectOutcome) -> None:
        if outcome.status == "added":
            self._publish("announce.sent", item, text=item.text)
        elif outcome.status == "busy":
            self._put_back(item)
        elif self._in_flight is not item or self._phase is not _Phase.SENT:
            return  # its response events already moved it on
        elif outcome.status == "created":
            self._start_speaking(item, outcome.response_id)
        else:
            # The user heard nothing of it: try again without spending a retry; expires_at still bounds it.
            reason = outcome.status if outcome.reason is None else f"{outcome.status}:{outcome.reason}"
            self._interrupt(reason, counts=False)

    def _put_back(self, item: Announcement) -> None:
        if self._in_flight is item:
            self._in_flight = None
        if item not in self._queue:
            self._queue_item(item, first=True)

    def _may_speak(self, now: float, item: Announcement) -> bool:
        if self._user_speaking or self._response_active:
            return False
        if self._turn_open:
            if now - self._quiet_since < self.turn_timeout_s:
                return False
            logger.info("User turn unanswered for %.0f s; no longer waiting for it", self.turn_timeout_s)
            self._turn_open = False
        in_conversation = now - self._conversation_at < self.conversation_window_s
        # Cut off unheard, a high-priority item goes at the first gap after the reply to the user's turn.
        retry_now = item.persistent and item.cut_unheard
        gap = self.conversation_gap_s if in_conversation and not retry_now else self.quiet_gap_s
        if item.persistent and item.attempts >= _CUE_AFTER_CUTS:
            gap = max(gap, self.cued_gap_s)
        if now < max(self._quiet_since, self._playback_until) + gap:
            return False
        return self._can_create()

    def _drop_stale(self, now: float) -> None:
        kept: list[Announcement] = []
        for item in self._queue:
            if item.correlation_id is not None and item.correlation_id in self._closed_ids:
                self._publish("announce.dropped", item, reason=self._closed_ids[item.correlation_id])
            elif item.expires_at is not None and now >= item.expires_at:
                self._publish("announce.dropped", item, reason="expired")
            elif item.valid is not None and not item.valid():
                self._publish("announce.dropped", item, reason="invalid")
            else:
                kept.append(item)
        self._queue = kept

    def _queue_item(self, item: Announcement, *, first: bool = False) -> None:
        """Insert by priority; a re-queued item goes ahead of others of its priority."""
        rank = PRIORITY_RANK[item.priority]
        for index, queued in enumerate(self._queue):
            queued_rank = PRIORITY_RANK[queued.priority]
            if rank > queued_rank or (first and rank == queued_rank):
                self._queue.insert(index, item)
                return
        self._queue.append(item)

    def _start_speaking(self, item: Announcement, response_id: str | None) -> None:
        self._in_flight = item
        self._phase = _Phase.SPEAKING
        self._in_flight_response_id = response_id
        self._audio_from = None
        self._publish("announce.sent", item, response_id=response_id, text=item.text)

    def _heard(self) -> None:
        item = self._in_flight
        if item is None:
            return
        self._in_flight = None
        self._publish("announce.heard", item, response_id=self._in_flight_response_id)

    def _cut(self, reason: str, now: float) -> None:
        """Re-queue the item in flight the user cut off; it spends a retry only if they heard enough of it."""
        played_s = 0.0 if self._audio_from is None else max(0.0, now - self._audio_from)
        if played_s < self.heard_after_s:
            item = self._in_flight
            self._interrupt("cut_before_heard", counts=False, played_s=round(played_s, 3))
            if item is not None:
                item.cut_unheard = True
                self._retract(item.id)
        else:
            self._interrupt(reason, played_s=round(played_s, 3))

    def _interrupt(self, reason: str, *, counts: bool = True, **extra: object) -> None:
        """Re-queue the item in flight; only a cut-off the user could hear (``counts``) spends a retry."""
        item = self._in_flight
        if item is None:
            return
        self._in_flight = None
        if counts:
            item.attempts += 1
        if item.attempts > self.max_retries and not item.persistent:
            self._publish("announce.interrupted", item, reason=reason, requeued=False, **extra)
            self._publish("announce.dropped", item, reason="retries_exhausted")
            return
        self._publish("announce.interrupted", item, reason=reason, requeued=True, counted=counts, **extra)
        self._queue_item(item, first=True)
        if counts and item.persistent and item.attempts == _CUE_AFTER_CUTS:
            self._publish("announce.cue", item)
            self._cue()

    def _close(self, call_id: str, reason: str) -> None:
        self._closed_ids[call_id] = reason
        while len(self._closed_ids) > _MAX_CLOSED_IDS:
            self._closed_ids.popitem(last=False)

    def _on_event(self, event: Event) -> None:
        now = event.ts_mono
        payload = event.payload
        if event.kind == "conv.user_speaking":
            speaking = bool(payload.get("on"))
            if not speaking and self._user_speaking:
                self._quiet_since = now
            self._user_speaking = speaking
            self._conversation_at = now
        elif event.kind == "conv.turn":
            self._conversation_at = now
            self._turn_open = payload.get("state") == "open"
            if not self._turn_open:
                self._quiet_since = max(self._quiet_since, now)
        elif event.kind == "conv.response":
            self._on_response(payload, now)
        elif event.kind == "conv.playback":
            until = payload.get("until")
            if isinstance(until, (int, float)):
                self._playback_until = float(until)
            if payload.get("interrupted") and self._in_flight is not None and self._phase is not _Phase.SENT:
                self._cut("playback_interrupted", now)
        elif event.kind == "conv.audio_started":
            at = payload.get("at")
            response_id = payload.get("response_id")
            if (
                self._in_flight is not None
                and response_id is not None
                and response_id == self._in_flight_response_id
                and isinstance(at, (int, float))
            ):
                self._audio_from = float(at)
        elif event.kind == "tool.accepted":
            task_id = payload.get("task_id")
            if isinstance(task_id, str) and event.correlation_id is not None:
                self._task_ids[task_id] = event.correlation_id
                while len(self._task_ids) > _MAX_CLOSED_IDS:
                    self._task_ids.popitem(last=False)
        else:
            task_id = payload.get("task_id")
            call_id = event.correlation_id or (self._task_ids.get(task_id) if isinstance(task_id, str) else None)
            superseded = event.kind == "task.superseded" or payload.get("reason") == "superseded"
            if call_id is not None:
                self._close(call_id, "superseded" if superseded else "cancelled")
        self._wake.set()

    def _on_response(self, payload: dict[str, object], now: float) -> None:
        state = payload.get("state")
        response_id = payload.get("response_id")
        response_id = response_id if isinstance(response_id, str) else None
        if payload.get("announce_item_id") is None:
            self._conversation_at = now
        if state == "created":
            self._response_active = True
            self._active_response_id = response_id
            item_id = payload.get("announce_item_id")
            if item_id is None:
                return
            if self._in_flight is not None and self._in_flight.id == item_id:
                self._start_speaking(self._in_flight, response_id)
                return
            late = next((item for item in self._queue if item.id == item_id), None)
            if late is not None and self._in_flight is None:
                # The server accepted a create it was thought to have refused: follow that response.
                self._queue.remove(late)
                self._start_speaking(late, response_id)
            return
        if response_id is not None and self._active_response_id not in (None, response_id):
            return
        self._response_active = False
        self._active_response_id = None
        self._quiet_since = now
        if self._in_flight is None or self._phase is _Phase.SENT or self._in_flight_response_id != response_id:
            return
        if state == "done":
            self._phase = _Phase.PLAYING
        elif payload.get("reason") == "session_closed":
            self._interrupt("session_closed", counts=False)
        elif state == "cancelled":
            self._cut("response_cancelled", now)
        else:
            self._interrupt(f"response_{state}")

    def _publish(self, kind: str, item: Announcement, **extra: object) -> None:
        self._bus.publish(
            kind,
            SOURCE,
            {"item_id": item.id, "task_id": item.task_id, "mode": item.mode, "attempt": item.attempts, **extra},
            correlation_id=item.correlation_id,
            priority=item.priority,
            expires_at=item.expires_at,
        )
