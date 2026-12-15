"""The task manager: tools that start a task hand it here; it creates the task and picks the backend that runs it.

Timers run on the app's timer scheduler. A delegated request goes to the first rule of ``tasks.toml`` matching the
Talker's ``kind`` hint or a keyword of its text, else to the default backend; a correction goes where the request
it corrects went. Each choice is appended to a JSONL journal, then the request's class and outcome once known.
The scheduler and the delegation client keep their tasks; ``task_status``, ``task_cancel`` and the Tasks view reach
them through here. Long tools the background tool manager runs are not moved here: the Tasks view observes them
from their events, and ``task_cancel`` cancels them on the tool manager.
"""

import re
import json
import time
import logging
from typing import Any
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Callable

from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.tasks.backends.config import Rule, TasksConfig, TaskApiBackend
from reachy_mini_conversation_app.tasks.backends.timers import Timer, TimerScheduler
from reachy_mini_conversation_app.tasks.backends.task_api import SOURCE as DELEGATE_SOURCE
from reachy_mini_conversation_app.tasks.backends.task_api import Delegation, AnswerStatus, DelegationClient


logger = logging.getLogger(__name__)

DECISIONS_FILENAME = "task_decisions.jsonl"
TIMERS_BACKEND = "timers"
_OUTCOMES = {"task.done", "task.failed", "task.cancelled", "task.superseded"}

Task = Timer | Delegation


@dataclass(frozen=True)
class TimerRequest:
    """Ring after ``seconds``; ``replaces`` is the id or label of an active timer this one replaces."""

    seconds: int
    label: str
    replaces: str | None = None


@dataclass(frozen=True)
class DelegatedRequest:
    """A self-contained request to delegate; ``kind`` is the Talker's hint, one of ``task_backends.KINDS``."""

    text: str
    language: str
    kind: str | None = None
    replaces: str | None = None


@dataclass(frozen=True)
class Submitted:
    """The task created, the backend it went to, and the id of the task it replaced if any."""

    task_id: str
    backend: str
    replaced: str | None


@dataclass(frozen=True)
class Choice:
    """The backend a request goes to, and why: ``kind:<k>``, ``keyword:<w>``, ``replaces`` or ``default``."""

    backend: str
    profile: str | None
    reason: str
    repo: str | None = None


class TaskManager:
    """Create tasks on their backend, and find, list and cancel them."""

    def __init__(
        self,
        *,
        timers: TimerScheduler | None = None,
        delegation: DelegationClient | None = None,
        config: TasksConfig | None = None,
        decisions_path: Path | None = None,
        bus: EventBus | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Run timers on ``timers`` and delegated requests on ``delegation``, on the backend ``config`` chooses.

        With ``bus``, the outcome of each delegated request is journaled too.
        """
        self.timers = timers
        self.delegation = delegation
        self.config = config
        self._decisions_path = decisions_path
        self._clock = clock
        if bus is not None and decisions_path is not None:
            bus.subscribe(self._on_outcome, _OUTCOMES)

    def start(self) -> None:
        """Start the backends: ring timers due meanwhile, re-attach running requests; idempotent."""
        if self.timers is not None:
            self.timers.start()
        if self.delegation is not None:
            self.delegation.start()

    def submit(self, call_id: str | None, request: TimerRequest | DelegatedRequest) -> Submitted:
        """Create the task the tool call ``call_id`` asks for on its backend; it reports under the call's id."""
        if isinstance(request, TimerRequest):
            if self.timers is None:
                raise RuntimeError("no timer backend")
            timer, replaced_timer = self.timers.schedule(
                request.seconds, request.label, call_id=call_id, replaces=request.replaces
            )
            return Submitted(timer.id, TIMERS_BACKEND, replaced_timer.id if replaced_timer is not None else None)
        if self.delegation is None or self.config is None or call_id is None:
            raise RuntimeError("no delegation backend, or no tool call")
        choice = self._choose(call_id, request)
        replaced = self.delegation.submit(
            call_id,
            request.text,
            request.language,
            kind=request.kind,
            repo=choice.repo,
            replaces=request.replaces,
            backend=choice.backend,
            profile=choice.profile,
            reason=choice.reason,
        )
        return Submitted(call_id, choice.backend, replaced.task_id if replaced is not None else None)

    def get(self, task_id: str) -> Task | None:
        """Return the timer (by id) or delegated request with this id."""
        timer = self.timers.get(task_id) if self.timers is not None else None
        if timer is not None:
            return timer
        return self.delegation.get(task_id) if self.delegation is not None else None

    def recent(self) -> list[Task]:
        """Return the timers and delegated requests still running, and those finished in the last hour."""
        timers: list[Task] = list(self.timers.recent()) if self.timers is not None else []
        return timers + (list(self.delegation.recent()) if self.delegation is not None else [])

    def cancel(self, task_id: str) -> tuple[Task | None, bool]:
        """Cancel the timer (by id or label) or delegated request ``task_id``; return it, and whether it was running.

        A delegated request whose answer is not spoken yet counts as running: its answer is withdrawn.
        """
        if self.timers is not None:
            active = self.timers.find_active(task_id)
            cancelled = self.timers.cancel(active.id) if active is not None else None
            if cancelled is not None:
                return cancelled, True
            timer = self.timers.get(task_id)
            if timer is not None:
                return timer, False
        if self.delegation is not None:
            delegation = self.delegation.get(task_id)
            if delegation is not None:
                return delegation, self.delegation.cancel(task_id) is not None
        return None, False

    def pending_questions(self) -> list[Delegation]:
        """Return the delegated requests whose backend waits for the user's answer."""
        return self.delegation.pending_questions() if self.delegation is not None else []

    async def answer(self, task_id: str, text: str) -> AnswerStatus:
        """Pass the user's answer to the question the delegated request ``task_id`` asked."""
        return await self.delegation.answer(task_id, text) if self.delegation is not None else "unknown"

    def _choose(self, task_id: str, request: DelegatedRequest) -> Choice:
        """Pick the backend of a delegated request and journal the choice."""
        assert self.config is not None and self.delegation is not None
        replaced = self.delegation.get(request.replaces) if request.replaces else None
        if replaced is not None and replaced.state != "closed" and replaced.task_backend in self.config.backends:
            choice = Choice(replaced.task_backend or "", replaced.profile, "replaces", replaced.repo)
        else:
            choice = self._match(request.text, request.kind) or self._choice(self.config.default, "default")
        # TODO: with no rule matched, a classifier (a light model, or an openai backend given about a second)
        # could label the request with one of KINDS and the kind rules be tried again.
        backend = self.config.backends[choice.backend]
        task_class = None if isinstance(backend, TaskApiBackend) else "quick"
        self._journal(
            {
                "task_id": task_id,
                "text": request.text,
                "kind": request.kind,
                "backend": choice.backend,
                "profile": choice.profile,
                "repo": choice.repo,
                "reason": choice.reason,
                "class": task_class,
            }
        )
        return choice

    def _match(self, text: str, kind: str | None) -> Choice | None:
        assert self.config is not None
        folded = text.casefold()
        for rule in self.config.rules:
            if kind is not None and rule.kind == kind:
                return self._choice(rule, f"kind:{kind}")
            for word in rule.keywords:
                if re.search(rf"(?<!\w){re.escape(word.casefold())}(?!\w)", folded):
                    return self._choice(rule, f"keyword:{word}")
        return None

    def _choice(self, rule: Rule, reason: str) -> Choice:
        assert self.config is not None
        backend = self.config.backends[rule.backend]
        profile = rule.profile or (backend.profile if isinstance(backend, TaskApiBackend) else None)
        return Choice(rule.backend, profile, reason, rule.repo)

    def _on_outcome(self, event: Event) -> None:
        if event.source != DELEGATE_SOURCE or event.correlation_id is None or self.delegation is None:
            return
        delegation = self.delegation.get(event.correlation_id)
        self._journal(
            {
                "task_id": event.correlation_id,
                "class": delegation.task_class if delegation is not None else None,
                "outcome": event.kind.removeprefix("task."),
                "failure": event.payload.get("failure"),
            }
        )

    def _journal(self, record: dict[str, Any]) -> None:
        """Append one record (a choice, or a delegated request's outcome); a write error is logged, never raised."""
        if self._decisions_path is None:
            return
        try:
            with self._decisions_path.open("a", encoding="utf-8") as journal:
                journal.write(json.dumps({"ts": self._clock(), **record}, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("Could not journal task %s: %s", record.get("task_id"), exc)
