import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.fake_decision_backend import FakeDecisionBackend
import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app.events import EventBus
from reachy_mini_conversation_app.delegation import DelegationClient
from reachy_mini_conversation_app.task_manager import TaskManager
from reachy_mini_conversation_app.profile_store import write_profile
from reachy_mini_conversation_app.task_backends import Rule, TasksConfig
from reachy_mini_conversation_app.tools.delegate import Delegate
from reachy_mini_conversation_app.profile_toolsets import write_profile_tool_override
from reachy_mini_conversation_app.tools.core_tools import (
    CURRENT_TOOL_CALL,
    ToolCall,
    ToolDependencies,
    _read_profile_tool_names,
)
from reachy_mini_conversation_app.tools.task_cancel import TaskCancel
from reachy_mini_conversation_app.tools.task_status import TaskStatus


@pytest.mark.parametrize(
    ("url", "dispatcher", "explicit", "offered"),
    [
        ("http://backend.local", True, None, True),
        (None, True, None, False),
        ("http://backend.local", False, None, False),
        ("http://backend.local", True, ["dance"], False),
        ("http://backend.local", True, ["dance", "delegate"], True),
        (None, True, ["dance", "delegate"], False),
    ],
)
def test_delegate_is_offered_only_with_a_backend_and_the_dispatcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    url: str | None,
    dispatcher: bool,
    explicit: list[str] | None,
    offered: bool,
) -> None:
    """Unset URL or dispatcher off: the baseline tool list. An explicit tool list decides for its profile."""
    write_profile("probe", tmp_path / "probe", "hello", ["dance"])
    if explicit is not None:
        write_profile_tool_override("probe", explicit, tmp_path)
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "probe")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    monkeypatch.setattr(config_mod.config, "TASK_API_URL", url)
    monkeypatch.setattr(config_mod.config, "ANNOUNCEMENT_DISPATCHER_ENABLED", dispatcher)

    names = _read_profile_tool_names(tmp_path)
    assert ("delegate" in names) is offered and ("answer_task" in names) is offered


@pytest.mark.parametrize(("dispatcher", "offered"), [(True, True), (False, False)])
def test_a_tasks_file_offers_delegate_without_a_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatcher: bool, offered: bool
) -> None:
    """tasks.toml in the settings directory configures delegation on its own; the dispatcher still gates it."""
    write_profile("probe", tmp_path / "probe", "hello", ["dance"])
    (tmp_path / "tasks.toml").write_text('[[backends]]\nname = "a"\ntype = "local"\nreply = "no"\n', encoding="utf-8")
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "probe")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    monkeypatch.setattr(config_mod.config, "TASK_API_URL", None)
    monkeypatch.setattr(config_mod.config, "ANNOUNCEMENT_DISPATCHER_ENABLED", dispatcher)

    names = _read_profile_tool_names(tmp_path)
    assert ("delegate" in names) is offered and ("answer_task" in names) is offered


@pytest.mark.asyncio
async def test_delegate_without_a_backend_reports_an_error() -> None:
    """Called while no client is configured, the tool answers with an error instead of raising."""
    result = await Delegate()(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()), task="x")
    assert "error" in result


@pytest.mark.asyncio
async def test_delegate_hands_the_call_off_and_tasks_can_be_listed_and_cancelled(tmp_path: Path) -> None:
    """The call id becomes the task id; task_status lists it running, task_cancel sends DELETE."""
    backend = FakeDecisionBackend()
    client = DelegationClient(tmp_path / "timers.sqlite3", EventBus(), backend.backends(), transport=backend.transport)
    tasks = TaskManager(delegation=client, config=TasksConfig(backend.backends(), Rule("task-api")))
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), tasks=tasks)
    call = ToolCall("call-1")
    CURRENT_TOOL_CALL.set(call)

    result = await Delegate()(deps, task="Capitale de l'Australie ?", kind="question")
    CURRENT_TOOL_CALL.set(ToolCall("call-2"))
    unmatched = await Delegate()(deps, task="Autre", replaces="nope")
    for _ in range(100):
        if ("call-1", None) in backend.stream_requests:
            break
        await asyncio.sleep(0.01)
    status = await TaskStatus()(deps, tool_manager=MagicMock(get_all_tools=MagicMock(return_value=[])))
    cancelled = await TaskCancel()(deps, tool_id="call-1", tool_manager=MagicMock())
    for _ in range(100):
        if backend.deletes:
            break
        await asyncio.sleep(0.01)

    assert result == {"status": "delegated", "task_id": "call-1"}
    assert call.handed_off
    assert "note" in unmatched
    assert sorted(t["tool_id"] for t in status["tools"]) == ["call-1", "call-2"]
    assert {"task": "Capitale de l'Australie ?"} in [t["arguments"] for t in status["tools"]]
    assert cancelled["status"] == "cancelled" and backend.deletes == ["call-1"]
    assert backend.posts[0]["kind"] == "question"
    client.close()
