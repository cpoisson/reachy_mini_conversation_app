"""The decision backend client against an in-memory backend speaking HTTP API v0."""

import time
import asyncio
import sqlite3
from pathlib import Path
from collections.abc import Callable, AsyncIterator

import pytest
import pytest_asyncio

from tests.fake_decision_backend import FakeDecisionBackend
import reachy_mini_conversation_app.delegation as delegation_mod
from reachy_mini_conversation_app.events import Event, EventBus
from reachy_mini_conversation_app.delegation import DelegationClient


TERMINAL = {"task.done", "task.failed", "task.cancelled", "task.superseded"}


class Run:
    """One app run: a bus recording its events and a client on the shared store."""

    def __init__(self, path: Path, backend: FakeDecisionBackend, clock: Callable[[], float] = time.time) -> None:
        """Open the client on ``path`` with no wait between retries; ``clock`` sets when requests are asked."""
        self.bus = EventBus()
        self.events: list[Event] = []
        self.bus.subscribe(self.events.append)
        self.client = DelegationClient(
            path,
            self.bus,
            backend.backends(),
            transport=backend.transport,
            retry_delays_s=(0.0, 0.01, 0.01),
            connect_budget_s=1.0,
            clock=clock,
        )

    def kinds(self, task_id: str) -> list[str]:
        """Return the kinds published for ``task_id``, in order."""
        return [e.kind for e in self.events if e.correlation_id == task_id]

    def terminal(self, task_id: str) -> list[Event]:
        """Return the terminal events of ``task_id``; there must be exactly one."""
        return [e for e in self.events if e.correlation_id == task_id and e.kind in TERMINAL]


@pytest.fixture
def backend() -> FakeDecisionBackend:
    """Provide a backend knowing no task."""
    return FakeDecisionBackend()


@pytest_asyncio.fixture
async def run(tmp_path: Path, backend: FakeDecisionBackend) -> AsyncIterator[Run]:
    """Provide a started run, closed after the test."""
    current = Run(tmp_path / "timers.sqlite3", backend)
    current.client.start()
    yield current
    current.client.close()


async def _until(condition: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        assert asyncio.get_running_loop().time() < deadline, "condition not met in time"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_result_is_published_once_with_the_request_as_posted(run: Run, backend: FakeDecisionBackend) -> None:
    """POST carries the call id, language, recent turns and origin; routed then done map to the bus, once."""
    run.client.note_turn("user", "Quelle est la capitale de l'Australie ?")
    run.client.note_turn("assistant", "Je regarde.")
    run.client.submit("call-1", "Capitale de l'Australie ?", "fr", kind="question", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="stub", target="echo", reason="test")
    backend.emit("call-1", "progress", message="thinking", fraction=None)
    backend.emit("call-1", "done", result={"speakable": "C'est Canberra.", "details": None})
    await _until(lambda: run.terminal("call-1") != [])
    await asyncio.sleep(0.05)

    assert backend.posts == [
        {
            "task_id": "call-1",
            "text": "Capitale de l'Australie ?",
            "language": "fr",
            "context": {
                "recent_turns": [
                    {"role": "user", "text": "Quelle est la capitale de l'Australie ?"},
                    {"role": "assistant", "text": "Je regarde."},
                ]
            },
            "origin": "reachy",
            "deadline_s": 300.0,
            "replaces": None,
            "profile": None,
            "kind": "question",
        }
    ]
    assert run.kinds("call-1") == ["task.assigned", "task.routed", "task.progress", "task.done"]
    done = run.terminal("call-1")[0]
    assert done.source == "delegate" and done.payload["result"] == {
        "speakable": "C'est Canberra.",
        "details": None,
        "details_url": None,
    }
    decided = next(e.payload for e in run.events if e.kind == "task.assigned")
    routed = next(e.payload for e in run.events if e.kind == "task.routed")
    assert (decided["task_backend"], decided["reason"], decided["type"]) == ("task-api", "default", "task-api")
    assert (routed["task_backend"], routed["backend"], routed["target"]) == ("task-api", "stub", "echo")
    delegation = run.client.get("call-1")
    assert delegation is not None and (delegation.state, delegation.speakable) == ("finished", "C'est Canberra.")
    assert run.client.unannounced() == [delegation]


@pytest.mark.asyncio
async def test_failure_keeps_the_backends_spoken_note(run: Run, backend: FakeDecisionBackend) -> None:
    """A failed event becomes task.failed with its error and speakable."""
    run.client.submit("call-1", "Book a table", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "failed", error="no tool", speakable="I can't book tables yet.")
    await _until(lambda: run.terminal("call-1") != [])
    failed = run.terminal("call-1")[0]
    assert failed.kind == "task.failed"
    assert (failed.payload["error"], failed.payload["speakable"]) == ("no tool", "I can't book tables yet.")


@pytest.mark.asyncio
async def test_unreachable_backend_fails_within_the_connect_budget(run: Run, backend: FakeDecisionBackend) -> None:
    """Connections refused before the request is posted: a few attempts, then task.failed within the 1 s budget."""
    backend.down = True
    started = time.monotonic()
    run.client.submit("call-1", "What's the weather?", "en", backend="task-api")
    await _until(lambda: run.terminal("call-1") != [])
    elapsed = time.monotonic() - started
    await asyncio.sleep(0.05)
    assert 0.4 < elapsed < 1.2
    assert [(e.kind, e.payload["failure"]) for e in run.terminal("call-1")] == [("task.failed", "unreachable")]
    assert "ConnectError" in run.terminal("call-1")[0].payload["error"]


@pytest.mark.asyncio
async def test_once_posted_the_longer_retry_budget_applies(tmp_path: Path, backend: FakeDecisionBackend) -> None:
    """The backend goes down after taking the request, for longer than the connect budget: the stream is resumed."""
    current = Run(tmp_path / "timers.sqlite3", backend)
    current.client = DelegationClient(
        tmp_path / "timers.sqlite3",
        current.bus,
        backend.backends(),
        transport=backend.transport,
        retry_delays_s=(0.2, 0.2, 0.2, 0.2),
        connect_budget_s=0.1,
    )
    current.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks and backend.stream_requests != [])
    backend.down = True
    backend.drop_streams("call-1")
    await asyncio.sleep(0.5)
    backend.down = False
    await _until(lambda: len(backend.stream_requests) == 2)
    backend.emit("call-1", "done", result={"speakable": "Quiet day.", "details": None})
    await _until(lambda: current.terminal("call-1") != [])
    assert [e.kind for e in current.terminal("call-1")] == ["task.done"]
    current.client.close()


@pytest.mark.asyncio
async def test_bad_token_fails_at_once(tmp_path: Path, backend: FakeDecisionBackend) -> None:
    """A 401 is not retried: the request fails with the status in its error."""
    current = Run(tmp_path / "timers.sqlite3", backend)
    backend.token = "other"
    current.client.submit("call-1", "What's the weather?", "en", backend="task-api")
    await _until(lambda: current.terminal("call-1") != [])
    failed = current.terminal("call-1")[0].payload
    assert failed["failure"] == "rejected" and "401" in failed["error"]
    assert backend.posts == []
    current.client.close()


@pytest.mark.asyncio
async def test_dropped_stream_resumes_from_the_last_event(run: Run, backend: FakeDecisionBackend) -> None:
    """After a drop the stream is reopened with Last-Event-ID; nothing is published twice."""
    run.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="inference", target="model", reason="default")
    await _until(lambda: "task.routed" in run.kinds("call-1"))
    backend.drop_streams("call-1")
    await _until(lambda: len(backend.stream_requests) == 2)
    backend.emit("call-1", "done", result={"speakable": "Quiet day.", "details": None})
    await _until(lambda: run.terminal("call-1") != [])

    assert backend.stream_requests == [("call-1", None), ("call-1", "1")]
    assert run.kinds("call-1") == ["task.assigned", "task.routed", "task.done"]


@pytest.mark.asyncio
async def test_backend_restart_keeping_the_task_is_resumed(run: Run, backend: FakeDecisionBackend) -> None:
    """The backend goes away mid-request and comes back with its store: the client re-attaches and gets the result."""
    run.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="inference", target="model", reason="default")
    await _until(lambda: "task.routed" in run.kinds("call-1"))
    backend.down = True
    backend.drop_streams("call-1")
    await asyncio.sleep(0.02)
    backend.down = False
    await _until(lambda: len(backend.stream_requests) >= 2)
    backend.emit("call-1", "done", result={"speakable": "Quiet day.", "details": None})
    await _until(lambda: run.terminal("call-1") != [])
    assert [e.kind for e in run.terminal("call-1")] == ["task.done"]
    assert backend.stream_requests[-1] == ("call-1", "1")


@pytest.mark.asyncio
async def test_backend_that_forgot_the_task_fails_it_with_a_note(run: Run, backend: FakeDecisionBackend) -> None:
    """A backend restarted without its store answers 404: task.failed saying it no longer knows the request."""
    run.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="inference", target="model", reason="default")
    await _until(lambda: "task.routed" in run.kinds("call-1"))
    backend.forget()
    await _until(lambda: run.terminal("call-1") != [])
    failed = run.terminal("call-1")[0]
    assert failed.kind == "task.failed" and failed.payload["failure"] == "lost"


@pytest.mark.asyncio
async def test_replacing_a_request_supersedes_and_cancels_the_old_one(run: Run, backend: FakeDecisionBackend) -> None:
    """replaces: the old request ends task.superseded (by the new one); the posted request names it, no DELETE."""
    run.client.submit("call-1", "Weather in Paris", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    replaced = run.client.submit("call-2", "Weather in Lyon", "en", replaces="call-1", backend="task-api")
    assert replaced is not None and replaced.task_id == "call-1"
    await _until(lambda: "call-2" in backend.tasks)
    backend.emit("call-2", "done", result={"speakable": "Sunny in Lyon.", "details": None})
    await _until(lambda: run.terminal("call-2") != [])
    await asyncio.sleep(0.05)

    assert [(e.kind, e.payload.get("by")) for e in run.terminal("call-1")] == [("task.superseded", "call-2")]
    assert [e.kind for e in run.terminal("call-2")] == ["task.done"]
    assert backend.posts[1]["replaces"] == "call-1" and backend.deletes == []
    assert backend.ended("call-1")  # superseded by the backend itself


@pytest.mark.asyncio
async def test_cancel_closes_at_once_and_deletes_in_the_background(run: Run, backend: FakeDecisionBackend) -> None:
    """Cancelling closes the request at once (task.cancelled, client), then sends DELETE in the background."""
    run.client.submit("call-1", "Plan my week", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks and backend.stream_requests != [])
    assert run.client.cancel("call-1") is not None
    assert [(e.kind, e.payload["reason"]) for e in run.terminal("call-1")] == [("task.cancelled", "client")]
    await _until(lambda: backend.deletes == ["call-1"])
    assert run.client.cancel("call-1") is None


@pytest.mark.asyncio
async def test_answer_arriving_after_a_cancel_is_ignored(run: Run, backend: FakeDecisionBackend) -> None:
    """A done already on its way when the user cancels is not published: one terminal event, the cancel."""
    run.client.submit("call-1", "Plan my week", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks and backend.stream_requests != [])
    backend.answer_next = [500]  # the DELETE fails; the backend answers anyway
    run.client.cancel("call-1")
    backend.emit("call-1", "done", result={"speakable": "Busy week.", "details": None})
    await asyncio.sleep(0.1)
    assert [e.kind for e in run.terminal("call-1")] == ["task.cancelled"]


@pytest.mark.asyncio
async def test_cancelling_an_answer_not_spoken_yet_withdraws_it(run: Run, backend: FakeDecisionBackend) -> None:
    """The answer arrived but is still waiting to be spoken: cancel publishes task.withdrawn, no second terminal."""
    run.client.submit("call-1", "Plan my week", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "done", result={"speakable": "Busy week.", "details": None})
    await _until(lambda: run.terminal("call-1") != [])
    assert run.client.cancel("call-1") is not None
    assert [e.kind for e in run.terminal("call-1")] == ["task.done"]
    assert [e.payload["reason"] for e in run.events if e.kind == "task.withdrawn"] == ["cancelled"]
    assert run.client.unannounced() == [] and backend.deletes == []


@pytest.mark.asyncio
async def test_cancel_with_the_backend_unreachable_closes_the_request_here(
    run: Run, backend: FakeDecisionBackend
) -> None:
    """DELETE cannot be sent: the request is still closed, with task.cancelled, and never fails afterwards."""
    run.client.submit("call-1", "Plan my week", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks and backend.stream_requests != [])
    backend.down = True
    backend.drop_streams("call-1")
    run.client.cancel("call-1")
    await asyncio.sleep(0.1)
    assert [e.kind for e in run.terminal("call-1")] == ["task.cancelled"]


@pytest.mark.asyncio
async def test_app_restart_reattaches_to_a_running_request(tmp_path: Path, backend: FakeDecisionBackend) -> None:
    """A request running when the app stops is followed again by the next run, from its last event."""
    path = tmp_path / "timers.sqlite3"
    first = Run(path, backend)
    first.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "routed", backend="inference", target="model", reason="default")
    await _until(lambda: "task.routed" in first.kinds("call-1"))
    first.client.close()
    await asyncio.sleep(0.02)

    backend.emit("call-1", "done", result={"speakable": "Quiet day.", "details": None})
    second = Run(path, backend)
    second.client.start()
    await _until(lambda: second.terminal("call-1") != [])
    assert second.kinds("call-1") == ["task.done"]
    assert backend.stream_requests[-1] == ("call-1", "1")
    assert len(backend.posts) == 1
    second.client.close()


@pytest.mark.asyncio
async def test_result_not_announced_before_a_restart_is_announced_by_the_next_run(
    tmp_path: Path, backend: FakeDecisionBackend
) -> None:
    """A finished request stays to announce until announce.heard; a restart drop keeps it, heard closes it."""
    path = tmp_path / "timers.sqlite3"
    first = Run(path, backend)
    first.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    backend.emit("call-1", "done", result={"speakable": "Quiet day.", "details": None})
    await _until(lambda: first.terminal("call-1") != [])
    first.bus.publish("announce.dropped", "dispatcher", {"reason": "restart"}, correlation_id="call-1")
    first.client.close()

    second = Run(path, backend)
    assert [d.task_id for d in second.client.unannounced()] == ["call-1"]
    second.bus.publish("announce.heard", "dispatcher", {}, correlation_id="call-1")
    assert second.client.unannounced() == []
    second.client.close()


async def _submitted(run: Run, backend: FakeDecisionBackend, task_id: str = "call-1") -> None:
    run.client.submit(task_id, "Summarise the news", "en", backend="task-api")
    await _until(lambda: task_id in backend.tasks and backend.stream_requests != [])


@pytest.mark.asyncio
async def test_parser_reads_comments_multiline_data_crlf_and_fields_without_a_space(
    run: Run, backend: FakeDecisionBackend
) -> None:
    """Keepalive comments are skipped, multi-line data joined, CRLF and 'data:' without a space understood."""
    await _submitted(run, backend)
    backend.emit_raw("call-1", ": keepalive\n\n")
    backend.emit_raw("call-1", 'event:routed\r\nid:1\r\ndata:{"backend": "stub",\r\ndata: "target": "echo"}\r\n\r\n')
    backend.emit_raw("call-1", "event: surprise\nid: 2\ndata: {}\n\n")  # unknown kind: ignored
    backend.emit_raw(
        "call-1",
        'event: done\nid: 3\ndata: {"result": {"speakable": "Quiet day.", "details": null}}\n\n',
        terminal=True,
    )
    await _until(lambda: run.terminal("call-1") != [])
    assert run.kinds("call-1") == ["task.assigned", "task.routed", "task.done"]
    routed = [e for e in run.events if e.kind == "task.routed"][-1]
    assert (routed.payload["backend"], routed.payload["target"]) == ("stub", "echo")
    delegation = run.client.get("call-1")
    assert delegation is not None and delegation.last_event_id == 3


@pytest.mark.asyncio
async def test_server_errors_are_retried(run: Run, backend: FakeDecisionBackend) -> None:
    """A 503 on POST and a 502 on the stream are retried, not taken as a refusal."""
    backend.answer_next = [503]
    await _submitted(run, backend)
    backend.answer_next = [502]
    backend.drop_streams("call-1")
    await _until(lambda: backend.answer_next == [] and len(backend.stream_requests) == 2)
    backend.emit("call-1", "done", result={"speakable": "Quiet day.", "details": None})
    await _until(lambda: run.terminal("call-1") != [])
    assert [e.kind for e in run.terminal("call-1")] == ["task.done"]


@pytest.mark.asyncio
async def test_stream_closed_without_a_terminal_event_is_resumed(run: Run, backend: FakeDecisionBackend) -> None:
    """A stream that ends cleanly before the result is reopened from the last event."""
    await _submitted(run, backend)
    backend.emit("call-1", "routed", backend="stub", target="echo", reason="test")
    await _until(lambda: "task.routed" in run.kinds("call-1"))
    backend.end_streams("call-1")
    await _until(lambda: len(backend.stream_requests) == 2)
    backend.emit("call-1", "done", result={"speakable": "Quiet day.", "details": None})
    await _until(lambda: run.terminal("call-1") != [])
    assert backend.stream_requests[-1] == ("call-1", "1")
    assert run.kinds("call-1") == ["task.assigned", "task.routed", "task.done"]


@pytest.mark.asyncio
async def test_event_id_that_is_not_an_ascii_number_is_ignored(run: Run, backend: FakeDecisionBackend) -> None:
    """An id like '²' (a digit to str.isdigit, not to int) does not kill the follower."""
    await _submitted(run, backend)
    backend.emit_raw("call-1", 'event: progress\nid: \u00b2\ndata: {"message": "x", "fraction": null}\n\n')
    backend.emit("call-1", "done", result={"speakable": "Quiet day.", "details": None})
    await _until(lambda: run.terminal("call-1") != [])
    assert [e.kind for e in run.terminal("call-1")] == ["task.done"]


@pytest.mark.asyncio
async def test_no_answer_before_the_deadline_fails_the_request_and_cancels_it(
    tmp_path: Path, backend: FakeDecisionBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Watchdog: past the deadline and its margin with no result, the request fails (timeout) and is deleted."""
    monkeypatch.setattr(delegation_mod, "_WATCHDOG_MARGIN_S", 0.0)
    current = Run(tmp_path / "timers.sqlite3", backend)
    current.client.stale_after_s = 0.2
    current.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: current.terminal("call-1") != [])
    failed = current.terminal("call-1")[0]
    assert (failed.kind, failed.payload["failure"]) == ("task.failed", "timeout")
    assert backend.posts[0]["deadline_s"] == 0.2
    await _until(lambda: backend.deletes == ["call-1"])
    current.client.close()


@pytest.mark.asyncio
async def test_never_stale_sends_no_deadline(tmp_path: Path, backend: FakeDecisionBackend) -> None:
    """DELEGATE_STALE_AFTER_S=0: no deadline for the backend, no watchdog."""
    current = Run(tmp_path / "timers.sqlite3", backend)
    current.client.stale_after_s = 0
    current.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: backend.posts != [])
    assert backend.posts[0]["deadline_s"] is None
    current.client.close()


@pytest.mark.asyncio
async def test_request_gone_stale_during_an_app_restart_is_closed_not_followed(
    tmp_path: Path, backend: FakeDecisionBackend
) -> None:
    """Asked 10 min before the next start (limit 5): closed as cancelled (stale), DELETE sent, nothing announced."""
    path = tmp_path / "timers.sqlite3"
    first = Run(path, backend, clock=lambda: time.time() - 600)
    first.client.submit("call-1", "Summarise the news", "en", backend="task-api")
    await _until(lambda: "call-1" in backend.tasks)
    first.client.close()

    second = Run(path, backend)
    second.client.start()
    await _until(lambda: backend.deletes == ["call-1"])
    assert [(e.kind, e.payload["reason"]) for e in second.terminal("call-1")] == [("task.cancelled", "stale")]
    assert second.client.unannounced() == []
    second.client.close()


def test_store_with_an_unknown_schema_version_is_refused(tmp_path: Path, backend: FakeDecisionBackend) -> None:
    """A store written by another version of the table is not used (the app then falls back to memory)."""
    path = tmp_path / "timers.sqlite3"
    Run(path, backend).client.close()
    with sqlite3.connect(path) as db:
        db.execute("UPDATE schema_versions SET version = 99 WHERE name = 'delegations'")
    with pytest.raises(sqlite3.DatabaseError):
        Run(path, backend)
