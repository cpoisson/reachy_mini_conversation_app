import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.fake_task_api import FakeTaskApi
import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app.events import EventBus
from reachy_mini_conversation_app.profile_store import write_profile
from reachy_mini_conversation_app.tasks.manager import TaskManager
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
from reachy_mini_conversation_app.tasks.backends.config import Rule, TasksConfig
from reachy_mini_conversation_app.tasks.backends.task_api import DelegationClient


@pytest.mark.parametrize(
    ("loaded", "announcer", "explicit", "offered"),
    [
        (True, True, None, True),
        (False, True, None, False),
        (True, False, None, False),
        (True, True, ["dance"], False),
        (True, True, ["dance", "delegate"], True),
        (False, True, ["dance", "delegate"], False),
    ],
)
def test_delegate_is_offered_only_with_loaded_backends_and_the_announcer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    loaded: bool,
    announcer: bool,
    explicit: list[str] | None,
    offered: bool,
) -> None:
    """Task backends not loaded (none set, or tasks.toml broken) or announcer off: the baseline tool list.

    An explicit tool list decides for its profile; answer_task comes with delegate.
    """
    write_profile("probe", tmp_path / "probe", "hello", ["dance"])
    (tmp_path / "tasks.toml").write_text("[[backends", encoding="utf-8")  # present but unusable unless loaded
    if explicit is not None:
        write_profile_tool_override("probe", explicit, tmp_path)
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "probe")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    monkeypatch.setattr(config_mod.config, "TASK_API_URL", "http://backend.local")
    monkeypatch.setattr(config_mod.config, "TASK_BACKENDS_LOADED", loaded)
    monkeypatch.setattr(config_mod.config, "ANNOUNCER_ENABLED", announcer)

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
    backend = FakeTaskApi()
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


def test_delegate_spec_lists_the_capabilities_tasks_toml_declares() -> None:
    """The model is told what the assistant can do, and to say so when nothing can; without a list, the base text."""
    tool = Delegate()
    plain = tool.spec(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), tasks=TaskManager()))
    assert plain["description"] == tool.description
    assert "never say you are delegating" in plain["description"]
    routes = TasksConfig(backends={}, default=Rule("gateway", capabilities=("research the web", "check the NAS")))
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), tasks=TaskManager(config=routes))
    described = tool.spec(deps)["description"]
    assert described.startswith(tool.description)
    assert "Your assistant can: research the web; check the NAS." in described
    assert "say so plainly" in described
