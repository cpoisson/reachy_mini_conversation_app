import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.fake_decision_backend import FakeDecisionBackend
import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app.events import EventBus
from reachy_mini_conversation_app.delegation import DelegationClient
from reachy_mini_conversation_app.profile_store import write_profile
from reachy_mini_conversation_app.tools.delegate import Delegate
from reachy_mini_conversation_app.tools.core_tools import (
    CURRENT_TOOL_CALL,
    ToolCall,
    ToolDependencies,
    _read_profile_tool_names,
)
from reachy_mini_conversation_app.tools.task_cancel import TaskCancel
from reachy_mini_conversation_app.tools.task_status import TaskStatus


@pytest.mark.parametrize(
    ("url", "dispatcher", "offered"),
    [("http://backend.test", True, True), (None, True, False), ("http://backend.test", False, False)],
)
def test_delegate_is_offered_only_with_a_backend_and_the_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str | None, dispatcher: bool, offered: bool
) -> None:
    """Unset URL or dispatcher off: the tool list stays the baseline."""
    write_profile("probe", tmp_path / "probe", "hello", ["dance"])
    monkeypatch.setattr(config_mod.config, "REACHY_MINI_CUSTOM_PROFILE", "probe")
    monkeypatch.setattr(config_mod.config, "PROFILES_DIRECTORY", tmp_path)
    monkeypatch.setattr(config_mod.config, "INSTANCE_PATH", tmp_path)
    monkeypatch.setattr(config_mod.config, "TOOLS_DIRECTORY", None)
    monkeypatch.setattr(config_mod.config, "AUTOLOAD_EXTERNAL_TOOLS", False)
    monkeypatch.setattr(config_mod.config, "DECISION_BACKEND_URL", url)
    monkeypatch.setattr(config_mod.config, "ANNOUNCEMENT_DISPATCHER_ENABLED", dispatcher)

    assert ("delegate" in _read_profile_tool_names(tmp_path)) is offered


@pytest.mark.asyncio
async def test_delegate_without_a_backend_reports_an_error() -> None:
    """Called while no client is configured, the tool answers with an error instead of raising."""
    result = await Delegate()(ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock()), task="x")
    assert "error" in result


@pytest.mark.asyncio
async def test_delegate_hands_the_call_off_and_tasks_can_be_listed_and_cancelled(tmp_path: Path) -> None:
    """The call id becomes the task id; task_status lists it running, task_cancel sends DELETE."""
    backend = FakeDecisionBackend()
    client = DelegationClient(
        tmp_path / "timers.sqlite3", EventBus(), "http://backend.test", "secret", transport=backend.transport
    )
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), delegation=client)
    call = ToolCall("call-1")
    CURRENT_TOOL_CALL.set(call)

    result = await Delegate()(deps, task="Capitale de l'Australie ?")
    CURRENT_TOOL_CALL.set(ToolCall("call-2"))
    unmatched = await Delegate()(deps, task="Autre", replaces="nope")
    for _ in range(100):
        if ("call-1", None) in backend.stream_requests:
            break
        await asyncio.sleep(0.01)
    status = await TaskStatus()(deps, tool_manager=MagicMock(get_all_tools=MagicMock(return_value=[])))
    cancelled = await TaskCancel()(deps, tool_id="call-1", tool_manager=MagicMock())

    assert result == {"status": "delegated", "task_id": "call-1"}
    assert call.handed_off
    assert "note" in unmatched
    assert sorted(t["tool_id"] for t in status["tools"]) == ["call-1", "call-2"]
    assert {"task": "Capitale de l'Australie ?"} in [t["arguments"] for t in status["tools"]]
    assert cancelled["status"] == "cancelled" and backend.deletes == ["call-1"]
    client.close()
