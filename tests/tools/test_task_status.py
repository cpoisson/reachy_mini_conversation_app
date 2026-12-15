import time
from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.events import EventBus
from reachy_mini_conversation_app.tasks.manager import TaskManager
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.task_status import TaskStatus
from reachy_mini_conversation_app.tools.tool_constants import ToolState
from reachy_mini_conversation_app.tasks.backends.timers import TimerScheduler
from reachy_mini_conversation_app.tools.background_tool_manager import ToolProgress, BackgroundTool


def _deps() -> ToolDependencies:
    return ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())


def _tool(name: str = "long_job", status: ToolState = ToolState.RUNNING, **kwargs: object) -> BackgroundTool:
    return BackgroundTool(id="1", tool_name=name, is_idle_tool_call=False, status=status, **kwargs)


@pytest.mark.asyncio
async def test_task_status_requires_tool_manager() -> None:
    """Without an injected tool manager the tool reports an error instead of crashing."""
    result = await TaskStatus()(_deps())
    assert result == {"error": "Tool manager is required."}


@pytest.mark.asyncio
async def test_task_status_unknown_tool_id() -> None:
    """Querying a missing tool id returns a not-found error."""
    manager = MagicMock()
    manager.get_tool.return_value = None
    result = await TaskStatus()(_deps(), tool_id="nope", tool_manager=manager)
    assert result == {"error": "Tool nope not found."}


@pytest.mark.asyncio
async def test_task_status_single_tool_formats_progress_and_result() -> None:
    """A specific tool query surfaces progress percent, message and result."""
    tool = _tool(progress=ToolProgress(progress=0.25, message="working"), result={"ok": True})
    manager = MagicMock()
    manager.get_tool.return_value = tool
    result = await TaskStatus()(_deps(), tool_id=tool.tool_id, tool_manager=manager)
    assert result["name"] == "long_job"
    assert result["status"] == "running"
    assert result["progress_percent"] == "25%"
    assert result["progress_message"] == "working"
    assert result["result"] == {"ok": True}


@pytest.mark.asyncio
async def test_task_status_tells_same_tool_tasks_apart_and_reports_elapsed_time() -> None:
    """Each task shows what it was asked and how long it ran, in seconds, in both views."""
    finished = _tool("compose_song", ToolState.COMPLETED, arguments={"description": "a lullaby"}, started_at=100.0)
    finished.completed_at = 152.5
    running = _tool("compose_song", arguments={"description": "a rock song"}, started_at=time.monotonic() - 12)
    manager = MagicMock()
    manager.get_tool.return_value = finished
    manager.get_all_tools.return_value = [running]

    single = await TaskStatus()(_deps(), tool_id=finished.tool_id, tool_manager=manager)
    listing = await TaskStatus()(_deps(), tool_manager=manager)

    assert (single["arguments"], single["elapsed_seconds"]) == ({"description": "a lullaby"}, 52.5)
    assert "started_at" not in single
    assert listing["tools"][0]["arguments"] == {"description": "a rock song"}
    assert 12 <= listing["tools"][0]["elapsed_seconds"] < 13


@pytest.mark.asyncio
async def test_task_status_no_running_tools_is_idle() -> None:
    """With nothing running the tool reports idle."""
    manager = MagicMock()
    manager.get_all_tools.return_value = [_tool("move_head", ToolState.COMPLETED)]
    result = await TaskStatus()(_deps(), tool_manager=manager)
    assert result == {"status": "idle", "message": "No tools running in the background."}


@pytest.mark.asyncio
async def test_task_status_lists_running_and_filters_system_tools() -> None:
    """System tools (task_status/task_cancel) are excluded from the running list."""
    manager = MagicMock()
    manager.get_all_tools.return_value = [_tool("long_job"), _tool("task_status")]
    result = await TaskStatus()(_deps(), tool_manager=manager)
    assert result["status"] == "running"
    assert result["count"] == 1
    assert [tool["name"] for tool in result["tools"]] == ["long_job"]


@pytest.mark.asyncio
async def test_task_status_recalls_long_tasks_finished_earlier() -> None:
    """A song that finished earlier is still listed with its result; finished short tools are not."""
    song = _tool("compose_song", ToolState.COMPLETED, is_long_running=True, result={"title": "Wiggle"})
    song.completed_at = song.started_at + 50
    manager = MagicMock()
    manager.get_all_tools.return_value = [song, _tool("move_head", ToolState.COMPLETED)]

    result = await TaskStatus()(_deps(), tool_manager=manager)

    assert (result["status"], result["tools"]) == ("idle", [])
    assert [(task["name"], task["result"]) for task in result["finished"]] == [("compose_song", {"title": "Wiggle"})]


@pytest.mark.asyncio
async def test_task_status_lists_app_timers_running_and_finished() -> None:
    """Timers kept by the app's scheduler show as tasks: a running one with its time left, a replaced one finished."""
    timers = TimerScheduler(":memory:", EventBus())
    old, _ = timers.schedule(120, "pasta")
    new, _ = timers.schedule(300, "pasta", replaces="pasta")
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock(), tasks=TaskManager(timers=timers))
    manager = MagicMock()
    manager.get_all_tools.return_value = []
    manager.get_tool.return_value = None

    listed = await TaskStatus()(deps, tool_manager=manager)
    single = await TaskStatus()(deps, tool_id=old.id, tool_manager=manager)

    assert listed["status"] == "running" and listed["count"] == 1
    assert listed["tools"][0]["tool_id"] == new.id
    assert listed["tools"][0]["name"] == "set_timer"
    assert 299 <= listed["tools"][0]["remaining_seconds"] <= 300
    assert listed["finished"][0]["tool_id"] == old.id
    assert single["status"] == "superseded" and single["replaced_by"] == new.id
