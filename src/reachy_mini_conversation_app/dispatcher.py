"""Announcement dispatcher: the one place that decides when the robot speaks on its own.

It follows conversation state from the event bus (user speech, active response, estimated
playback end) and sends a queued announcement only once the user is silent, no response is
active and playback has ended plus a quiet gap. Each item is rechecked just before sending
(its tool call cancelled or superseded, or expired), and an announcement the user cuts off is queued again.
"""

import uuid
import asyncio
import logging
from enum import Enum
from typing import Literal
from dataclasses import field, dataclass
from collections.abc import Callable, Awaitable

from reachy_mini_conversation_app.events import PRIORITY_RANK, Event, EventBus, Priority


logger = logging.getLogger(__name__)

InjectMode = Literal["context", "speak"]
Inject = Callable[[str, InjectMode], Awaitable[None]]

SOURCE = "dispatcher"
DEFAULT_QUIET_GAP_S = 0.6
DEFAULT_MAX_RETRIES = 2
# The sender only creates a response once none is active, so a missing response.created means it was dropped.
DEFAULT_RESPONSE_TIMEOUT_S = 10.0
_POLL_INTERVAL_S = 0.1


@dataclass
class Announcement:
    """Something to tell the user, tied to the tool call and task it reports on."""

    text: str
    correlation_id: str | None = None  # the tool call's id; its cancellation drops the item
    mode: InjectMode = "speak"
    priority: Priority = "normal"
    expires_at: float | None = None
    attempts: int = 0
    enqueued_at: float = 0.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex)


class _Phase(Enum):
    SENT = "sent"  # injected, waiting for its response.created
    SPEAKING = "speaking"  # its response is being generated
    PLAYING = "playing"  # response done, audio still playing


class AnnouncementDispatcher:
    """Queue announcements and send each one when the robot can speak without talking over anyone."""

    def __init__(
        self,
        bus: EventBus,
        inject: Inject,
        *,
        playback_estimate: Callable[[], float] = lambda: 0.0,
        quiet_gap_s: float = DEFAULT_QUIET_GAP_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        response_timeout_s: float = DEFAULT_RESPONSE_TIMEOUT_S,
    ) -> None:
        """Follow ``bus``; ``playback_estimate`` returns the live estimate of when audio stops playing."""
        self._bus = bus
        self._clock = bus.clock
        self._inject = inject
        self._playback_estimate = playback_estimate
        self.quiet_gap_s = quiet_gap_s
        self.max_retries = max_retries
        self.response_timeout_s = response_timeout_s

        self._queue: list[Announcement] = []
        self._in_flight: Announcement | None = None
        self._phase = _Phase.SENT
        self._sent_at = 0.0
        self._in_flight_response_id: str | None = None

        self._user_speaking = False
        self._active_response_id: str | None = None
        self._response_active = False
        self._quiet_since = float("-inf")
        self._playback_until = 0.0
        self._closed_ids: set[str] = set()
        self._wake = asyncio.Event()

        bus.subscribe(
            self._on_event,
            {"conv.user_speaking", "conv.response", "conv.playback", "task.cancelled", "task.superseded"},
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
        mode: InjectMode = "speak",
        priority: Priority = "normal",
        expires_at: float | None = None,
    ) -> Announcement:
        """Queue ``text``; it is sent by the next :meth:`pump` that finds the conversation quiet."""
        item = Announcement(
            text=text,
            correlation_id=correlation_id,
            mode=mode,
            priority=priority,
            expires_at=expires_at,
            enqueued_at=self._clock(),
        )
        self._publish("announce.queued", item)
        if correlation_id is not None and correlation_id in self._closed_ids:
            self._publish("announce.dropped", item, reason="cancelled")
            return item
        self._queue_item(item)
        self._wake.set()
        return item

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
        """Advance the announcement in flight, then send the next one if the conversation allows it."""
        now = self._clock()
        item = self._in_flight
        if item is not None:
            if self._phase is _Phase.SENT and now - self._sent_at > self.response_timeout_s:
                self._interrupt("no_response")
            elif self._phase is _Phase.PLAYING and now >= self._playback_end():
                self._heard()
            if self._in_flight is not None:
                return

        self._drop_stale(now)
        if not self._queue:
            return
        item = self._queue[0]
        if item.mode == "speak" and not self._may_speak(now):
            return
        self._queue.pop(0)
        self._publish("announce.sent", item)
        if item.mode == "speak":
            self._in_flight = item
            self._phase = _Phase.SENT
            self._sent_at = now
            self._in_flight_response_id = None
        try:
            await self._inject(item.text, item.mode)
        except RuntimeError as exc:
            logger.warning("Announcement %s not sent, kept for later: %s", item.id, exc)
            self._in_flight = None
            self._queue.insert(0, item)

    def _may_speak(self, now: float) -> bool:
        if self._user_speaking or self._response_active:
            return False
        return now >= max(self._quiet_since, self._playback_end()) + self.quiet_gap_s

    def _playback_end(self) -> float:
        return max(self._playback_until, self._playback_estimate())

    def _drop_stale(self, now: float) -> None:
        kept: list[Announcement] = []
        for item in self._queue:
            if item.correlation_id is not None and item.correlation_id in self._closed_ids:
                self._publish("announce.dropped", item, reason="cancelled")
            elif item.expires_at is not None and now >= item.expires_at:
                self._publish("announce.dropped", item, reason="expired")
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

    def _heard(self) -> None:
        item = self._in_flight
        if item is None:
            return
        self._in_flight = None
        self._publish("announce.heard", item)

    def _interrupt(self, reason: str) -> None:
        item = self._in_flight
        if item is None:
            return
        self._in_flight = None
        item.attempts += 1
        if item.attempts > self.max_retries:
            self._publish("announce.interrupted", item, reason=reason, requeued=False)
            self._publish("announce.dropped", item, reason="retries_exhausted")
            return
        self._publish("announce.interrupted", item, reason=reason, requeued=True)
        self._queue_item(item, first=True)

    def _on_event(self, event: Event) -> None:
        now = event.ts_mono
        payload = event.payload
        if event.kind == "conv.user_speaking":
            speaking = bool(payload.get("on"))
            if speaking and not self._user_speaking and self._in_flight is not None:
                if self._phase is _Phase.PLAYING and now >= self._playback_end():
                    self._heard()
                else:
                    self._interrupt("barge_in")
            if not speaking and self._user_speaking:
                self._quiet_since = now
            self._user_speaking = speaking
        elif event.kind == "conv.response":
            self._on_response(payload.get("state"), payload.get("response_id"), now)
        elif event.kind == "conv.playback":
            until = payload.get("until")
            if isinstance(until, (int, float)):
                self._playback_until = float(until)
        elif event.correlation_id is not None:
            self._closed_ids.add(event.correlation_id)
        self._wake.set()

    def _on_response(self, state: object, response_id: object, now: float) -> None:
        response_id = response_id if isinstance(response_id, str) else None
        if state == "created":
            self._response_active = True
            self._active_response_id = response_id
            if self._in_flight is not None and self._phase is _Phase.SENT:
                self._phase = _Phase.SPEAKING
                self._in_flight_response_id = response_id
            return
        if response_id is not None and self._active_response_id not in (None, response_id):
            return
        self._response_active = False
        self._active_response_id = None
        self._quiet_since = now
        if self._in_flight is None or self._phase is not _Phase.SPEAKING:
            return
        if self._in_flight_response_id not in (None, response_id):
            return
        if state == "cancelled":
            self._interrupt("response_cancelled")
        else:
            self._phase = _Phase.PLAYING

    def _publish(self, kind: str, item: Announcement, **extra: object) -> None:
        self._bus.publish(
            kind,
            SOURCE,
            {"item_id": item.id, "mode": item.mode, "attempt": item.attempts, **extra},
            correlation_id=item.correlation_id,
            priority=item.priority,
            expires_at=item.expires_at,
        )
