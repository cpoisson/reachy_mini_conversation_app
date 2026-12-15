"""The task manager's choice of backend, each backend type, and the task API v0.1 additions."""

import json
import time
import asyncio
import sqlite3
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock
from collections.abc import Callable

import httpx
import pytest

from tests.fake_decision_backend import FakeDecisionBackend
import reachy_mini_conversation_app.delegation as delegation_mod
from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.timers import TimerScheduler
from reachy_mini_conversation_app.task_view import TaskView
from reachy_mini_conversation_app.delegation import DelegationClient
from reachy_mini_conversation_app.task_manager import TaskManager, TimerRequest, DelegatedRequest
from reachy_mini_conversation_app.task_backends import Rule, TasksConfig, LocalBackend, OpenAIBackend, TaskApiBackend
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.answer_task import AnswerTask
from reachy_mini_conversation_app.tools.task_status import TaskStatus


TERMINAL = {"task.done", "task.failed", "task.cancelled", "task.superseded"}


class FakeChat:
    """An OpenAI-compatible chat completions endpoint answering what the test sets."""

    def __init__(self) -> None:
        """Answer 'Lima.' until told otherwise."""
        self.status = 200
        self.content = "Lima."
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Record the request and answer it."""
        self.requests.append(json.loads(request.content))
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "scripted"})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": self.content}}]})


class Run:
    """One app run with a task-API service, a chat endpoint and a local reply as backends."""

    def __init__(
        self,
        path: Path | str,
        backend: FakeDecisionBackend,
        chat: FakeChat,
        clock: Callable[[], float] = time.time,
        decisions_path: Path | None = None,
    ) -> None:
        """Coding to the service (profile coding, a repo), questions to the chat endpoint, 'timer' to the reply."""
        tasks_config = TasksConfig(
            {
                "gateway": TaskApiBackend("gateway", "http://backend.local", backend.token, "research"),
                "quick": OpenAIBackend("quick", "http://llm.local/v1", "small-model", "llm-token"),
                "canned": LocalBackend("canned", "Use the timer tool."),
            },
            Rule("gateway"),
            (
                Rule("gateway", "coding", "coding", repo="app"),
                Rule("quick", kind="question"),
                Rule("canned", keywords=("timer",)),
            ),
        )

        async def handle(request: httpx.Request) -> httpx.Response:
            if request.url.host == "llm.local":
                return chat.handle(request)
            return await backend.transport.handle_async_request(request)

        self.bus = EventBus()
        self.events: list[Event] = []
        self.bus.subscribe(self.events.append)
        self.client = DelegationClient(
            path,
            self.bus,
            tasks_config.backends,
            transport=httpx.MockTransport(handle),
            retry_delays_s=(0.0, 0.01),
            connect_budget_s=0.5,
            clock=clock,
        )
        self.tasks = TaskManager(
            delegation=self.client, config=tasks_config, decisions_path=decisions_path, bus=self.bus, clock=clock
        )

    def submit(self, task_id: str, text: str, kind: str | None = None, replaces: str | None = None) -> str:
        """Submit a delegated request in English through the task manager; return the backend chosen."""
        return self.tasks.submit(task_id, DelegatedRequest(text, "en", kind, replaces)).backend

    def of(self, task_id: str, kind: str) -> list[dict[str, Any]]:
        """Return the payloads of ``kind`` published for ``task_id``."""
        return [e.payload for e in self.events if e.correlation_id == task_id and e.kind == kind]

    def terminal(self, task_id: str) -> list[Event]:
        """Return the terminal events of ``task_id``."""
        return [e for e in self.events if e.correlation_id == task_id and e.kind in TERMINAL]


@pytest.fixture
def backend() -> FakeDecisionBackend:
    """Provide a task-API service knowing no task."""
    return FakeDecisionBackend()


@pytest.fixture
def chat() -> FakeChat:
    """Provide a chat endpoint answering 'Lima.'."""
    return FakeChat()


async def _until(condition: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "condition not met in time"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_openai_target_answers_with_a_speakable_reply(backend: FakeDecisionBackend, chat: FakeChat) -> None:
    """A question goes to the chat endpoint with the spoken-answer prompt; markdown and a cut fragment go."""
    run = Run(":memory:", backend, chat)
    chat.content = "**Lima** is the capital. [Source](https://example.org)"
    run.tasks.submit("call-1", DelegatedRequest("Capitale du Pérou ?", "fr", "question"))
    await _until(lambda: run.terminal("call-1") != [])

    assert backend.posts == []
    request = chat.requests[0]
    assert request["model"] == "small-model" and request["messages"][1]["content"] == "Capitale du Pérou ?"
    assert "'fr'" in request["messages"][0]["content"]
    assert run.of("call-1", "task.routed") == []
    assert run.of("call-1", "task.assigned") == [
        {
            "call_id": "call-1",
            "task_id": "call-1",
            "name": "delegate",
            "long_running": False,
            "task_backend": "quick",
            "profile": None,
            "reason": "kind:question",
            "type": "openai",
            "model": "small-model",
            "class": "quick",
        }
    ]
    done = run.terminal("call-1")[0]
    assert done.kind == "task.done" and done.payload["result"]["speakable"] == "Lima is the capital."
    delegation = run.client.get("call-1")
    assert delegation is not None and (delegation.task_backend, delegation.task_class) == ("quick", "quick")
    run.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "failure"), [(401, "rejected"), (503, "error")])
async def test_openai_target_failure_is_categorised(
    backend: FakeDecisionBackend, chat: FakeChat, status: int, failure: str
) -> None:
    """A refused request cannot be retried; a server error is a plain failure. Either ends as task.failed."""
    run = Run(":memory:", backend, chat)
    chat.status = status
    run.submit("call-1", "Capital of Peru?", kind="question")
    await _until(lambda: run.terminal("call-1") != [])
    failed = run.terminal("call-1")[0]
    assert (failed.kind, failed.payload["failure"]) == ("task.failed", failure)
    run.client.close()


@pytest.mark.asyncio
async def test_local_target_answers_its_reply_at_once(backend: FakeDecisionBackend, chat: FakeChat) -> None:
    """A keyword rule to a local target: done with its fixed reply, nothing sent anywhere."""
    run = Run(":memory:", backend, chat)
    run.submit("call-1", "Set a timer through the assistant")
    await _until(lambda: run.terminal("call-1") != [])
    assert run.terminal("call-1")[0].payload["result"]["speakable"] == "Use the timer tool."
    assert backend.posts == [] and chat.requests == []
    run.client.close()


@pytest.mark.asyncio
async def test_task_api_gets_the_rules_profile_repo_and_kind_and_a_correction_follows_it(
    backend: FakeDecisionBackend, chat: FakeChat
) -> None:
    """The coding rule's profile and repo, and the Talker's kind, are posted; a correction goes to the same backend."""
    run = Run(":memory:", backend, chat)
    run.submit("call-1", "Fix the login bug", kind="coding")
    await _until(lambda: "call-1" in backend.tasks)
    await _until(lambda: (run.client.get("call-1") or MagicMock()).posted == 1)
    run.submit("call-2", "Fix the logout bug instead", replaces="call-1")
    await _until(lambda: "call-2" in backend.tasks)

    assert [(p["profile"], p["kind"], p["replaces"], p["context"]["repo"]) for p in backend.posts] == [
        ("coding", "coding", None, "app"),
        ("coding", None, "call-1", "app"),
    ]
    assert run.of("call-2", "task.assigned")[0]["reason"] == "replaces"
    run.client.close()


@pytest.mark.asyncio
async def test_milestones_are_kept_and_published_never_announced(backend: FakeDecisionBackend, chat: FakeChat) -> None:
    """Milestones update the task (last three) and publish task.progress {milestone}; task_status shows them."""
    run = Run(":memory:", backend, chat)
    run.submit("call-1", "Research the best e-bikes")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="agent", target="pi", reason="profile", **{"class": "long"}, eta_s=600)
    backend.emit("call-1", "progress", message="reading forums", fraction=None, milestone=False)
    for step in ("found 12 models", "compared prices", "checked reviews", "shortlisted 3"):
        backend.emit("call-1", "progress", message=step, fraction=None, milestone=True)
    await _until(lambda: len(run.of("call-1", "task.progress")) == 5)

    assert [p["milestone"] for p in run.of("call-1", "task.progress")] == [False, True, True, True, True]
    routed = run.of("call-1", "task.routed")[0]
    assert (routed["task_backend"], routed["profile"], routed["class"], routed["eta_s"]) == (
        "gateway",
        "research",
        "long",
        600,
    )
    status = await TaskStatus()(
        ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), tasks=run.tasks),
        tool_id="call-1",
        tool_manager=MagicMock(),
    )
    assert status["backend"] == "gateway" and status["profile"] == "research" and status["class"] == "long"
    assert status["milestones"] == ["compared prices", "checked reviews", "shortlisted 3"]
    run.client.close()


@pytest.mark.asyncio
async def test_long_task_outlives_the_deadline_and_its_answer_stales_from_its_arrival(
    backend: FakeDecisionBackend, chat: FakeChat, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Routed long: no watchdog; once done, the answer is worth announcing for stale_after_s from then."""
    monkeypatch.setattr(delegation_mod, "_WATCHDOG_MARGIN_S", 0.0)
    now = [1000.0]
    run = Run(":memory:", backend, chat, clock=lambda: now[0])
    run.client.stale_after_s = 0.3
    run.submit("call-1", "Refactor the parser", kind="coding")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="agent", target="pi", reason="profile", **{"class": "long"}, eta_s=None)
    await _until(lambda: run.of("call-1", "task.routed") != [])
    await asyncio.sleep(0.5)
    assert run.terminal("call-1") == []

    now[0] += 3600.0
    backend.emit("call-1", "done", result={"speakable": "Done.", "details": None, "details_url": "https://pr"})
    await _until(lambda: run.terminal("call-1") != [])
    assert run.terminal("call-1")[0].payload["result"]["details_url"] == "https://pr"
    delegation = run.client.get("call-1")
    assert delegation is not None and run.client.seconds_until_stale(delegation) == pytest.approx(0.3)
    run.client.close()


@pytest.mark.asyncio
async def test_question_is_published_answered_with_answer_task_then_cleared(
    backend: FakeDecisionBackend, chat: FakeChat
) -> None:
    """input_required stores the question; answer_task without a task id posts /input to the only one waiting."""
    run = Run(":memory:", backend, chat)
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), tasks=run.tasks)
    view = TaskView(run.bus, tasks=run.tasks)
    assert await AnswerTask()(deps, text="yes") == {"error": "No question is waiting."}

    run.bus.publish(
        "tool.accepted", "tool_manager", {"name": "delegate", "task_id": "call-1"}, correlation_id="call-1"
    )
    run.submit("call-1", "Book the restaurant")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "input_required", request_id="q1", question="For how many people?", timeout_s=60)
    await _until(lambda: run.of("call-1", "task.input_required") != [])
    asked = run.of("call-1", "task.input_required")[0]
    assert (asked["request_id"], asked["question"], asked["timeout_s"]) == ("q1", "For how many people?", 60)
    assert view.snapshot()["tasks"][0]["question"] == "For how many people?"

    assert await AnswerTask()(deps, text="Four") == {"status": "sent", "task_id": "call-1"}
    assert backend.inputs == [("call-1", {"request_id": "q1", "text": "Four"})]
    assert run.client.pending_questions() == []
    assert view.snapshot()["tasks"][0]["question"] is None
    run.client.close()


@pytest.mark.asyncio
async def test_answer_task_needs_a_task_id_with_several_questions_and_handles_an_answered_one(
    backend: FakeDecisionBackend, chat: FakeChat
) -> None:
    """Two questions waiting: the tool lists them. Answered elsewhere (409) or unknown (404): cleared, said so."""
    run = Run(":memory:", backend, chat)
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), tasks=run.tasks)
    for task_id in ("call-1", "call-2"):
        run.submit(task_id, f"Task {task_id}")
        await _until(lambda: task_id in backend.tasks)
        backend.emit(task_id, "input_required", request_id=f"q-{task_id}", question="Which one?", timeout_s=None)
    await _until(lambda: len(run.client.pending_questions()) == 2)

    listed = await AnswerTask()(deps, text="The first")
    assert [q["task_id"] for q in listed["questions"]] == ["call-1", "call-2"]
    backend.answered.add("q-call-2")  # answered in the agent's own terminal
    result = await AnswerTask()(deps, task_id="call-2", text="The first")
    assert result["status"] == "already_answered"
    assert [d.task_id for d in run.client.pending_questions()] == ["call-1"]
    backend.questions["call-1"].clear()  # a question the service no longer knows (404)
    assert (await AnswerTask()(deps, text="The first"))["status"] == "unknown_question"
    assert run.client.pending_questions() == []
    run.client.close()


@pytest.mark.asyncio
async def test_restart_adopts_the_tasks_the_service_still_runs(
    tmp_path: Path, backend: FakeDecisionBackend, chat: FakeChat
) -> None:
    """A store that lost a running task (GET /tasks?state=running lists it): the next run follows it to its end.

    Tasks listed for another origin are left alone; one listed without a class is taken as long.
    """
    first = Run(tmp_path / "a.sqlite3", backend, chat)
    first.submit("call-1", "Research e-bikes", kind="research")
    await _until(lambda: "call-1" in backend.tasks)
    first.client.close()

    # Another client's task, and one listed without origin: only reachy's (or unmarked) ones are adopted.
    for task_id, origin in (("other-1", "phone"), ("bare-1", None)):
        body = {"task_id": task_id, "text": "Elsewhere", **({"origin": origin} if origin else {})}
        backend.posts.append(body)
        backend.tasks[task_id], backend._changed[task_id] = [], asyncio.Event()

    second = Run(tmp_path / "b.sqlite3", backend, chat)  # another store: the task is unknown there
    second.client.start()
    await _until(lambda: second.client.get("call-1") is not None and second.client.get("bare-1") is not None)
    assert second.client.get("other-1") is None
    bare = second.client.get("bare-1")
    assert bare is not None and bare.task_class == "long"  # no class listed: no deadline that would cancel it
    adopted = second.client.get("call-1")
    assert adopted is not None and (adopted.text, adopted.task_backend, adopted.kind) == (
        "Research e-bikes",
        "gateway",
        "research",
    )
    backend.emit("call-1", "done", result={"speakable": "Three models stand out.", "details": None})
    await _until(lambda: second.terminal("call-1") != [])
    assert second.terminal("call-1")[0].kind == "task.done"
    second.client.close()


@pytest.mark.asyncio
async def test_version_1_store_is_migrated_and_its_running_request_goes_to_the_only_task_api_backend(
    tmp_path: Path, backend: FakeDecisionBackend, chat: FakeChat
) -> None:
    """Upgrade with a request running and a timer pending in the same file, the migration cut after one column.

    The migration adds the missing columns only; the request, stored before backends had names, is followed on
    the only task-API backend to its end; the timer is untouched.
    """
    path = tmp_path / "timers.sqlite3"
    timer, _ = TimerScheduler(path, EventBus()).schedule(600, "pasta")
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS schema_versions (name TEXT PRIMARY KEY, version INTEGER)")
    db.execute("INSERT INTO schema_versions VALUES ('delegations', 1)")
    db.execute(delegation_mod._SCHEMA.split("    kind TEXT,")[0].rstrip().rstrip(",") + "\n)")
    db.execute("ALTER TABLE delegations ADD COLUMN kind TEXT")  # an earlier migration stopped here
    now = time.time()
    db.execute(
        "INSERT INTO delegations (task_id, text, language, state, outcome, speakable, created_at, updated_at)"
        " VALUES ('old', 'Old', 'en', 'finished', 'done', 'Yes.', ?, ?)",
        (now, now),
    )
    db.execute(
        "INSERT INTO delegations (task_id, text, language, state, posted, created_at, updated_at)"
        " VALUES ('running', 'Summarise the news', 'en', 'running', 1, ?, ?)",
        (now, now),
    )
    db.commit()
    db.close()
    backend.tasks["running"], backend._changed["running"] = [], asyncio.Event()

    timers = TimerScheduler(path, EventBus())
    run = Run(path, backend, chat)
    run.client.start()
    old = run.client.get("old")
    assert old is not None and (old.state, old.speakable, old.task_backend, old.milestones) == (
        "finished",
        "Yes.",
        None,
        (),
    )
    await _until(lambda: ("running", None) in backend.stream_requests)
    backend.emit("running", "done", result={"speakable": "Quiet day.", "details": None})
    await _until(lambda: run.terminal("running") != [])
    assert run.terminal("running")[0].kind == "task.done"
    kept = timers.get(timer.id)
    assert kept is not None and kept.state == "scheduled"
    run.client.close()


@pytest.mark.asyncio
async def test_long_task_keeps_resuming_through_an_outage_longer_than_the_retry_budget(
    backend: FakeDecisionBackend, chat: FakeChat
) -> None:
    """Routed long, its service down past the retry delays: retried every long_retry_s, then followed to its end."""
    run = Run(":memory:", backend, chat)
    run.client.long_retry_s = 0.05
    run.submit("call-1", "Refactor the parser", kind="coding")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="agent", target="coding", reason="profile", **{"class": "long"})
    await _until(lambda: run.of("call-1", "task.routed") != [])
    backend.down = True
    backend.drop_streams("call-1")
    await asyncio.sleep(0.4)  # retry delays (0.0, 0.01) long spent
    assert run.terminal("call-1") == []
    backend.down = False
    backend.emit("call-1", "done", result={"speakable": "Done.", "details": None})
    await _until(lambda: run.terminal("call-1") != [])
    assert run.terminal("call-1")[0].kind == "task.done"
    run.client.close()


@pytest.mark.asyncio
async def test_choice_takes_the_first_matching_rule_else_the_default_and_is_journaled(
    tmp_path: Path, backend: FakeDecisionBackend, chat: FakeChat
) -> None:
    """The Talker's kind, then keywords on whole words in any case, else default.

    The journal has one line per choice, then one per outcome with the class known by then.
    """
    journal = tmp_path / "task_decisions.jsonl"
    run = Run(":memory:", backend, chat, clock=lambda: 100.0, decisions_path=journal)
    assert run.submit("t1", "Fix the timer widget", kind="coding") == "gateway"
    assert run.submit("t2", "Set a TIMER for the pasta") == "canned"
    assert run.submit("t3", "Timers of the world", kind="research") == "gateway"
    assert run.submit("t4", "Capital of Peru?", kind="question") == "quick"

    def journaled() -> list[dict[str, Any]]:
        return [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]

    lines = [line for line in journaled() if "reason" in line]
    assert lines[0] == {
        "ts": 100.0,
        "task_id": "t1",
        "text": "Fix the timer widget",
        "kind": "coding",
        "backend": "gateway",
        "profile": "coding",
        "repo": "app",
        "reason": "kind:coding",
        "class": None,
    }
    assert [(line["reason"], line["profile"]) for line in lines] == [
        ("kind:coding", "coding"),
        ("keyword:timer", None),
        ("default", "research"),
        ("kind:question", None),
    ]
    await _until(lambda: any(line["task_id"] == "t2" and "outcome" in line for line in journaled()))
    outcome = next(line for line in journaled() if line["task_id"] == "t2" and "outcome" in line)
    assert outcome == {"ts": 100.0, "task_id": "t2", "class": "quick", "outcome": "done", "failure": None}
    run.client.close()


@pytest.mark.asyncio
async def test_timers_go_to_the_scheduler_and_are_found_listed_and_cancelled_by_label() -> None:
    """A timer request is scheduled under the call id; get, recent and cancel reach it like a delegated request."""
    tasks = TaskManager(timers=TimerScheduler(":memory:", EventBus()))
    first = tasks.submit("call-1", TimerRequest(120, "pasta"))
    second = tasks.submit("call-2", TimerRequest(60, "eggs", replaces="pasta"))
    assert (first.backend, second.replaced) == ("timers", first.task_id)
    assert [task.id for task in tasks.recent() if not isinstance(task, delegation_mod.Delegation)] == [
        second.task_id,
        first.task_id,
    ]
    cancelled, running = tasks.cancel("eggs")
    assert running and cancelled is not None and cancelled.id == second.task_id
    assert tasks.cancel(second.task_id)[1] is False
    with pytest.raises(RuntimeError):
        tasks.submit("call-3", DelegatedRequest("Capital of Peru?", "en"))
