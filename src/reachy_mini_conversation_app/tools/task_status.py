"""Tool status tool - check status of background tools."""

import time
import logging
from typing import TYPE_CHECKING, Any, Dict

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies
from reachy_mini_conversation_app.tools.tool_constants import ToolState, SystemTool
from reachy_mini_conversation_app.tasks.backends.timers import TIMER_TOOL_NAME, Timer, TimerScheduler
from reachy_mini_conversation_app.tasks.backends.task_api import DELEGATE_TOOL_NAME, Delegation


if TYPE_CHECKING:
    from reachy_mini_conversation_app.tools.background_tool_manager import BackgroundTool, BackgroundToolManager


logger = logging.getLogger(__name__)


def _describe(tool: "BackgroundTool") -> Dict[str, Any]:
    """Summarize one background task: what it is, what it was asked, how long it has run."""
    end = tool.completed_at or time.monotonic()
    info: Dict[str, Any] = {
        "tool_id": tool.tool_id,
        "name": tool.tool_name,
        "status": tool.status.value,
        "elapsed_seconds": round(end - tool.started_at, 1),
    }
    if tool.arguments:
        info["arguments"] = tool.arguments
    if tool.progress is not None:
        info["progress_percent"] = f"{tool.progress.progress:.0%}"
        if tool.progress.message:
            info["progress_message"] = tool.progress.message
    if tool.result:
        info["result"] = tool.result
    if tool.error:
        info["error"] = tool.error
    return info


def _describe_timer(timer: Timer, timers: TimerScheduler) -> Dict[str, Any]:
    """Summarize one of the app's timers in the shape of a background task."""
    info: Dict[str, Any] = {
        "tool_id": timer.id,
        "name": TIMER_TOOL_NAME,
        "status": "running" if timer.state == "scheduled" else timer.state,
        "arguments": {"seconds": timer.seconds, "label": timer.label},
    }
    past_due = timers.seconds_past_due(timer)
    if timer.state == "scheduled":
        info["remaining_seconds"] = max(0, round(-past_due))
    elif timer.state in ("fired", "announced", "dropped"):
        info["rang_seconds_ago"] = max(0, round(past_due))
    if timer.superseded_by:
        info["replaced_by"] = timer.superseded_by
    return info


def _describe_delegation(delegation: Delegation) -> Dict[str, Any]:
    """Summarize one delegated request in the shape of a background task, with where it went and how it goes."""
    info: Dict[str, Any] = {
        "tool_id": delegation.task_id,
        "name": DELEGATE_TOOL_NAME,
        "status": "running" if delegation.state == "running" else delegation.outcome,
        "arguments": {"task": delegation.text},
        "elapsed_seconds": round(time.time() - delegation.created_at, 1),
    }
    if delegation.task_backend:
        info["backend"] = delegation.task_backend
    if delegation.profile:
        info["profile"] = delegation.profile
    if delegation.task_class:
        info["class"] = delegation.task_class
    if delegation.milestones:
        info["milestones"] = list(delegation.milestones)
    if delegation.question:
        info["waiting_for_answer"] = delegation.question
    if delegation.speakable:
        info["result"] = delegation.speakable
    if delegation.error:
        info["error"] = delegation.error
    return info


class TaskStatus(Tool):
    """Check status of background tool tasks."""

    name = "task_status"
    description = (
        "Check the status of background tool tasks: the ones running, and the long ones finished in the last "
        "hour with their result. Use this when the user asks about running tools, what's happening in the "
        "background, or whether something they asked for earlier is ready."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "tool_id": {
                "type": "string",
                "description": "Specific tool ID to check (optional, lists running and recently finished tasks "
                "if omitted)",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> Dict[str, Any]:
        """Get status of background tools."""
        tool_id: str | None = kwargs.get("tool_id")
        tool_manager: BackgroundToolManager | None = kwargs.get("tool_manager")

        if tool_manager is None:
            return {"error": "Tool manager is required."}

        logger.info(f"Tool call: tool_status tool_id={tool_id}")

        timers = deps.tasks.timers if deps.tasks is not None else None
        if tool_id:
            task = deps.tasks.get(tool_id) if deps.tasks is not None else None
            if isinstance(task, Timer) and timers is not None:
                return _describe_timer(task, timers)
            if isinstance(task, Delegation):
                return _describe_delegation(task)
            tool = tool_manager.get_tool(tool_id)
            if not tool:
                return {"error": f"Tool {tool_id} not found."}

            return _describe(tool)

        system_tool_names = {system_tool.value for system_tool in SystemTool}
        tasks = [tool for tool in tool_manager.get_all_tools() if tool.tool_name not in system_tool_names]
        running = [_describe(tool) for tool in tasks if tool.status == ToolState.RUNNING]
        # Short tools finish within the turn that called them; only long-running results are worth recalling.
        # The manager forgets finished tasks after an hour.
        finished = [_describe(tool) for tool in tasks if tool.status != ToolState.RUNNING and tool.is_long_running]
        for task in deps.tasks.recent() if deps.tasks is not None else []:
            if isinstance(task, Timer) and timers is not None:
                (running if task.state == "scheduled" else finished).append(_describe_timer(task, timers))
            elif isinstance(task, Delegation):
                (running if task.state == "running" else finished).append(_describe_delegation(task))
        if not running and not finished:
            return {
                "status": "idle",
                "message": "No tools running in the background.",
            }

        return {
            "status": "running" if running else "idle",
            "count": len(running),
            "message": f"{len(running)} tool(s) running in the background, {len(finished)} finished recently.",
            "tools": running,
            "finished": finished,
        }
