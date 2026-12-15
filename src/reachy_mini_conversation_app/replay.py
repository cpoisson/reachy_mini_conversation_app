"""Replay a recorded event trace against announcement policies on a simulated clock.

The trace is a fixed record of the conversation (user speech, turns, responses, playback) and of the
background tasks that finished. Each policy decides when to announce a finished long-running task;
every announcement it sends is scored against the conversation state the trace describes.

The replay is open loop: the trace never reacts to a simulated announcement, except that an
announcement is cut off when the user starts speaking, as the handler does. Each announcement is
given a synthetic response and playback so that the dispatcher, which waits for them, can go on.
"""

import json
import heapq
import asyncio
from abc import ABC, abstractmethod
from typing import Literal
from pathlib import Path
from collections import deque
from dataclasses import field, dataclass
from collections.abc import Callable

from reachy_mini_conversation_app.events import PRIORITY_RANK, Event, EventBus, Priority
from reachy_mini_conversation_app.announcer import Announcer, InjectMode, InjectOutcome


PolicyName = Literal["immediate", "baseline", "announcer", "announcer-no-revalidation"]
POLICY_NAMES: tuple[PolicyName, ...] = ("immediate", "baseline", "announcer", "announcer-no-revalidation")
# The names a policy is asked for by, former names included.
POLICIES_BY_NAME: dict[str, PolicyName] = {
    **{name: name for name in POLICY_NAMES},
    "dispatcher": "announcer",
    "dispatcher-no-revalidation": "announcer-no-revalidation",
}
DEFAULT_QUIET_GAP_S = 0.6
DEFAULT_ANNOUNCE_S = 3.0  # how long a simulated announcement keeps the robot busy
DEFAULT_TICK_S = 0.05
DEFAULT_DRAIN_S = 15.0  # simulated time kept running after the last event, so late sends still happen
_ANNOUNCER_KINDS = {"conv.user_speaking", "conv.turn", "conv.response", "conv.playback", "tool.accepted"}
_CLOSING_KINDS = {"task.cancelled", "task.superseded"}


def load_trace(path: Path) -> list[Event]:
    """Read a JSONL trace and return its events sorted by ``ts.mono``."""
    events: list[Event] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            priority: Priority = next((name for name in PRIORITY_RANK if name == record.get("priority")), "normal")
            events.append(
                Event(
                    kind=record["kind"],
                    source=record.get("source", ""),
                    ts_mono=float(record["ts"]["mono"]),
                    ts_wall=float(record["ts"].get("wall", 0.0)),
                    payload=record.get("payload") or {},
                    correlation_id=record.get("correlation_id"),
                    priority=priority,
                    expires_at=record.get("expires_at"),
                    id=record.get("id", ""),
                )
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{number}: not a trace event: {exc}") from exc
    return sorted(events, key=lambda event: event.ts_mono)


@dataclass(eq=False)
class Item:
    """One announceable result: a long-running task that finished."""

    call_id: str | None
    task_id: str | None
    ready_at: float
    expires_at: float | None
    closed_at: float | None  # when its task was cancelled or superseded, if ever
    starts: list[float] = field(default_factory=list)
    eligible_at: float | None = None  # first moment at or after ``ready_at`` the conversation was clear

    def stale_at(self, now: float) -> bool:
        """Whether announcing now would report a task already cancelled, superseded or expired."""
        return (self.closed_at is not None and self.closed_at <= now) or (
            self.expires_at is not None and self.expires_at <= now
        )


class World:
    """What the trace says is going on: the reference every start is scored against."""

    def __init__(self) -> None:
        """Start with a silent, idle conversation."""
        self.user_speaking = False
        self.turn_open = False
        self.active_responses: set[str | None] = set()
        self.playback_until = 0.0
        self.quiet_since = float("-inf")

    def apply(self, event: Event) -> None:
        """Update from one conv.* event."""
        payload = event.payload
        if event.kind == "conv.user_speaking":
            speaking = bool(payload.get("on"))
            if not speaking and self.user_speaking:
                self.quiet_since = event.ts_mono
            self.user_speaking = speaking
        elif event.kind == "conv.turn":
            self.turn_open = payload.get("state") == "open"
            if not self.turn_open:
                self.quiet_since = max(self.quiet_since, event.ts_mono)
        elif event.kind == "conv.response":
            response_id = payload.get("response_id")
            response_id = response_id if isinstance(response_id, str) else None
            if payload.get("state") == "created":
                self.active_responses.add(response_id)
            else:
                self.active_responses.discard(response_id)
                self.quiet_since = event.ts_mono
        elif event.kind == "conv.playback":
            until = payload.get("until")
            if isinstance(until, (int, float)):
                self.playback_until = float(until)

    def user_busy(self) -> bool:
        """Tell whether the user is speaking or their turn is still open."""
        return self.user_speaking or self.turn_open

    def robot_busy(self, now: float) -> bool:
        """Tell whether a response is active or its audio is still playing."""
        return bool(self.active_responses) or now < self.playback_until

    def clear(self, now: float, quiet_gap_s: float) -> bool:
        """Nobody is talking and the quiet gap has passed since the last speech or audio."""
        return (
            not self.user_busy()
            and not self.robot_busy(now)
            and now >= max(self.quiet_since, self.playback_until) + quiet_gap_s
        )


@dataclass(frozen=True)
class Start:
    """One announcement sent, with the state it was sent into."""

    item: Item
    at: float
    over_user: bool
    over_robot: bool
    stale: bool


@dataclass
class _Own:
    """A simulated announcement still audible."""

    response_id: str
    response_done: bool = False


@dataclass(frozen=True)
class PolicyResult:
    """What one policy did with the trace's announceable items."""

    policy: PolicyName
    items: int
    started: int
    over_user: int
    over_robot: int
    stale_started: int
    dropped_valid: int
    interrupted: int
    latency_mean_s: float | None
    latency_max_s: float | None


class Policy(ABC):
    """Decides when a finished task is announced."""

    def __init__(self, replay: "Replay") -> None:
        """Send through ``replay``."""
        self.replay = replay

    def on_event(self, event: Event) -> None:
        """See one conversation event, from the trace or simulated."""

    @abstractmethod
    def on_task_done(self, item: Item) -> None:
        """Handle a finished long-running task."""

    async def step(self) -> None:
        """Act on the passage of time."""


class ImmediatePolicy(Policy):
    """Announce the moment the task is done."""

    def on_task_done(self, item: Item) -> None:
        """Send at once."""
        self.replay.start(item)


class BaselinePolicy(Policy):
    """Announce at the next ``response.done``, one item per response end."""

    def __init__(self, replay: "Replay") -> None:
        """Start with nothing waiting."""
        super().__init__(replay)
        self._waiting: deque[Item] = deque()

    def on_task_done(self, item: Item) -> None:
        """Wait for a response to end."""
        self._waiting.append(item)

    def on_event(self, event: Event) -> None:
        """Send the oldest waiting item when a response ends."""
        if event.kind == "conv.response" and event.payload.get("state") == "done" and self._waiting:
            self.replay.start(self._waiting.popleft())


class AnnouncerPolicy(Policy):
    """The real :class:`Announcer`, fed the trace's events through a bus on the simulated clock."""

    def __init__(self, replay: "Replay", *, revalidate: bool) -> None:
        """Without ``revalidate`` the dispatcher never hears of cancels or expiry, so it sends stale items."""
        super().__init__(replay)
        self._revalidate = revalidate
        self._bus = EventBus(clock=replay.clock)
        self._announcer = Announcer(self._bus, self._inject, quiet_gap_s=replay.quiet_gap_s, can_create=lambda: True)
        self._items: dict[str, Item] = {}

    def on_event(self, event: Event) -> None:
        """Pass the dispatcher the events it subscribes to."""
        if event.kind in _ANNOUNCER_KINDS or (self._revalidate and event.kind in _CLOSING_KINDS):
            self._bus.publish(
                event.kind,
                event.source,
                event.payload,
                correlation_id=event.correlation_id,
                priority=event.priority,
                expires_at=event.expires_at,
            )

    def on_task_done(self, item: Item) -> None:
        """Queue the item."""
        announcement = self._announcer.enqueue(
            "background task finished",
            correlation_id=item.call_id,
            task_id=item.task_id,
            expires_at=item.expires_at if self._revalidate else None,
        )
        self._items[announcement.id] = item

    async def step(self) -> None:
        """Let the dispatcher decide."""
        await self._announcer.pump()

    async def _inject(self, text: str, mode: InjectMode, item_id: str) -> InjectOutcome:
        return InjectOutcome("created", response_id=self.replay.start(self._items[item_id], announce_item_id=item_id))


class SimClock:
    """Monotonic clock the replay moves by hand."""

    def __init__(self) -> None:
        """Start at zero."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the simulated time."""
        return self.now


class Replay:
    """One pass of a trace through one policy."""

    def __init__(
        self,
        events: list[Event],
        policy: PolicyName,
        *,
        quiet_gap_s: float = DEFAULT_QUIET_GAP_S,
        announce_s: float = DEFAULT_ANNOUNCE_S,
        tick_s: float = DEFAULT_TICK_S,
        drain_s: float = DEFAULT_DRAIN_S,
    ) -> None:
        """Prepare to replay ``events`` (sorted by ``ts.mono``) through ``policy``."""
        self.clock = SimClock()
        self.quiet_gap_s = quiet_gap_s
        self._events = events
        self._policy_name = policy
        self._announce_s = announce_s
        self._tick_s = tick_s
        self._drain_s = drain_s
        self._world = World()
        self._items: list[Item] = []
        self._starts: list[Start] = []
        self._interrupted = 0
        self._scheduled: list[tuple[float, int, str, str]] = []  # (at, seq, what, response_id)
        self._seq = 0
        self._live: dict[str, _Own] = {}
        self._responses = 0
        self._closed_at = self._closures(events)
        self._policy = self._make_policy(policy)

    def _make_policy(self, name: PolicyName) -> Policy:
        if name == "immediate":
            return ImmediatePolicy(self)
        if name == "baseline":
            return BaselinePolicy(self)
        return AnnouncerPolicy(self, revalidate=name == "announcer")

    @staticmethod
    def _closures(events: list[Event]) -> dict[str, float]:
        """When each tool call's task was cancelled or superseded, by call id."""
        call_of_task: dict[str, str] = {}
        closed_at: dict[str, float] = {}
        for event in events:
            task_id = event.payload.get("task_id")
            if event.kind == "tool.accepted" and isinstance(task_id, str) and event.correlation_id is not None:
                call_of_task[task_id] = event.correlation_id
            elif event.kind in _CLOSING_KINDS:
                call_id = event.correlation_id or (call_of_task.get(task_id) if isinstance(task_id, str) else None)
                if call_id is not None:
                    closed_at.setdefault(call_id, event.ts_mono)
        return closed_at

    def start(self, item: Item, *, announce_item_id: str | None = None) -> str:
        """Send an announcement now: score it, then play a synthetic response and audio for it."""
        now = self.clock.now
        self._starts.append(
            Start(
                item=item,
                at=now,
                over_user=self._world.user_busy(),
                over_robot=self._world.robot_busy(now),
                stale=item.stale_at(now),
            )
        )
        item.starts.append(now)
        self._responses += 1
        response_id = f"sim-{self._responses}"
        self._live[response_id] = _Own(response_id)
        self._emit(
            "conv.response", {"state": "created", "response_id": response_id, "announce_item_id": announce_item_id}
        )
        self._schedule(now + self._announce_s / 2, "response_done", response_id)
        self._schedule(now + self._announce_s, "audio_end", response_id)
        return response_id

    def _schedule(self, at: float, what: str, response_id: str) -> None:
        self._seq += 1
        heapq.heappush(self._scheduled, (at, self._seq, what, response_id))

    def _emit(self, kind: str, payload: dict[str, object]) -> None:
        self._deliver(Event(kind=kind, source="replay", ts_mono=self.clock.now, ts_wall=0.0, payload=payload))

    def _deliver(self, event: Event) -> None:
        self._world.apply(event)
        self._policy.on_event(event)

    def _fire(self, what: str, response_id: str) -> None:
        own = self._live.get(response_id)
        if own is None:
            return  # cut off earlier
        if what == "response_done":
            own.response_done = True
            self._emit("conv.playback", {"until": self.clock.now + self._announce_s / 2})
            self._emit("conv.response", {"state": "done", "response_id": response_id})
        else:
            del self._live[response_id]

    def _cut_off(self) -> None:
        """Stop the simulated announcements still audible, as the handler does when the user speaks over them."""
        for response_id, own in list(self._live.items()):
            self._interrupted += 1
            self._emit("conv.playback", {"until": self.clock.now, "interrupted": True})
            if not own.response_done:
                self._emit("conv.response", {"state": "cancelled", "response_id": response_id})
            del self._live[response_id]

    def _process(self, event: Event) -> None:
        was_speaking = self._world.user_speaking
        self._deliver(event)
        if event.kind == "task.done" and event.payload.get("long_running"):
            call_id = event.correlation_id or event.payload.get("call_id")
            task_id = event.payload.get("task_id")
            item = Item(
                call_id=call_id if isinstance(call_id, str) else None,
                task_id=task_id if isinstance(task_id, str) else None,
                ready_at=event.ts_mono,
                expires_at=event.expires_at,
                closed_at=self._closed_at.get(call_id) if isinstance(call_id, str) else None,
            )
            self._items.append(item)
            self._policy.on_task_done(item)
        speech_began = event.kind == "conv.user_speaking" and bool(event.payload.get("on")) and not was_speaking
        if speech_began or (event.kind == "conv.playback" and event.payload.get("interrupted")):
            self._cut_off()

    async def run(self) -> PolicyResult:
        """Play the trace through the policy and score it."""
        pending = deque(self._events)
        if not pending:
            return self._result()
        end = pending[-1].ts_mono + self._drain_s
        self.clock.now = pending[0].ts_mono
        while True:
            upcoming = [queue[0] for queue in (pending, self._scheduled) if queue]
            next_at = min((entry.ts_mono if isinstance(entry, Event) else entry[0] for entry in upcoming), default=end)
            if self.clock.now + self._tick_s < next_at:
                self.clock.now += self._tick_s  # a send during this tick may schedule something sooner
                await self._tick()
                continue
            self.clock.now = max(self.clock.now, next_at)
            while pending and pending[0].ts_mono <= self.clock.now:
                self._process(pending.popleft())
            while self._scheduled and self._scheduled[0][0] <= self.clock.now:
                _, _, what, response_id = heapq.heappop(self._scheduled)
                self._fire(what, response_id)
            await self._tick()
            if not pending and not self._scheduled and self.clock.now >= end:
                return self._result()

    async def _tick(self) -> None:
        now = self.clock.now
        for item in self._items:
            if item.eligible_at is None and item.ready_at <= now and self._world.clear(now, self.quiet_gap_s):
                item.eligible_at = now
        await self._policy.step()

    def _result(self) -> PolicyResult:
        now = self.clock.now
        latencies = [
            max(0.0, item.starts[0] - item.eligible_at) if item.eligible_at is not None else 0.0
            for item in self._items
            if item.starts
        ]
        return PolicyResult(
            policy=self._policy_name,
            items=len(self._items),
            started=len(self._starts),
            over_user=sum(start.over_user for start in self._starts),
            over_robot=sum(start.over_robot for start in self._starts),
            stale_started=sum(start.stale for start in self._starts),
            dropped_valid=sum(1 for item in self._items if not item.starts and not item.stale_at(now)),
            interrupted=self._interrupted,
            latency_mean_s=sum(latencies) / len(latencies) if latencies else None,
            latency_max_s=max(latencies) if latencies else None,
        )


def replay_trace(
    events: list[Event],
    policies: tuple[PolicyName, ...] = POLICY_NAMES,
    *,
    quiet_gap_s: float = DEFAULT_QUIET_GAP_S,
    announce_s: float = DEFAULT_ANNOUNCE_S,
    tick_s: float = DEFAULT_TICK_S,
    drain_s: float = DEFAULT_DRAIN_S,
) -> list[PolicyResult]:
    """Replay ``events`` through each of ``policies`` and return one result per policy."""

    async def run_all() -> list[PolicyResult]:
        return [
            await Replay(
                events, name, quiet_gap_s=quiet_gap_s, announce_s=announce_s, tick_s=tick_s, drain_s=drain_s
            ).run()
            for name in policies
        ]

    return asyncio.run(run_all())


_COLUMNS: list[tuple[str, Callable[[PolicyResult], str]]] = [
    ("policy", lambda r: r.policy),
    ("items", lambda r: str(r.items)),
    ("started", lambda r: str(r.started)),
    ("over user", lambda r: str(r.over_user)),
    ("over robot", lambda r: str(r.over_robot)),
    ("stale", lambda r: str(r.stale_started)),
    ("dropped", lambda r: str(r.dropped_valid)),
    ("cut off", lambda r: str(r.interrupted)),
    ("latency mean", lambda r: "-" if r.latency_mean_s is None else f"{r.latency_mean_s:.2f}s"),
    ("latency max", lambda r: "-" if r.latency_max_s is None else f"{r.latency_max_s:.2f}s"),
]


def format_table(results: list[PolicyResult]) -> str:
    """Render results as a fixed-width table."""
    rows = [[title for title, _ in _COLUMNS]] + [[cell(result) for _, cell in _COLUMNS] for result in results]
    widths = [max(len(row[index]) for row in rows) for index in range(len(_COLUMNS))]
    lines = [
        "  ".join(
            text.ljust(width) if index == 0 else text.rjust(width)
            for index, (text, width) in enumerate(zip(row, widths))
        )
        for row in rows
    ]
    lines.insert(1, "  ".join("-" * width for width in widths))
    return "\n".join(lines)
