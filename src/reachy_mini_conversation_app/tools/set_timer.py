import asyncio
import logging
from typing import Any

from reachy_mini_conversation_app.tasks.manager import TimerRequest
from reachy_mini_conversation_app.tools.core_tools import CURRENT_TOOL_CALL, Tool, ToolSpec, ToolDependencies


logger = logging.getLogger(__name__)

# task_status keeps finished tasks for an hour, so a longer timer could not be recalled.
_MAX_SECONDS = 3600
_REPLACES_HINT = (
    " To change a timer already set ('make it 5 minutes instead'), call set_timer again with the new duration "
    "and `replaces` set to that timer's timer_id or label: the old timer is dropped and will not ring. "
    "To stop a timer, use task_cancel."
)
# Asked to wake them at 7, the model set day-long timers and said it was done.
_NOT_AN_ALARM = (
    " It is not an alarm clock: it cannot ring at a time of day nor after more than an hour. Asked for that, tell "
    "the user plainly that you can't, and don't say it is set."
)
_REPLACES_PROPERTY = {
    "type": "string",
    "description": "The timer_id or label of a running timer this one replaces; omit for a new timer.",
}


class SetTimer(Tool):
    """Ring after a number of seconds, in the background."""

    name = "set_timer"
    description = (
        "Start a timer that runs in the background while the conversation goes on; "
        "when it ends, tell the user it is done and what it was for. "
        f"Use it for requests like 'remind me in 5 minutes' or 'set a timer for the pasta'. Up to {_MAX_SECONDS} seconds."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "seconds": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_SECONDS,
                "description": "Duration in seconds.",
            },
            "label": {"type": "string", "default": "", "description": "What the timer is for, e.g. 'pasta'."},
        },
        "required": ["seconds"],
    }
    long_running = True

    def spec(self, deps: ToolDependencies | None = None) -> ToolSpec:
        """Offer ``replaces``, and say it is no alarm clock, only when the app's scheduler keeps timers (announcer on)."""
        spec = super().spec(deps)
        if deps is not None and deps.tasks is not None and deps.tasks.timers is not None:
            spec["description"] += _REPLACES_HINT + _NOT_AN_ALARM
            spec["parameters"] = {
                **self.parameters_schema,
                "properties": {**self.parameters_schema["properties"], "replaces": _REPLACES_PROPERTY},
            }
        return spec

    def runs_in_background(self, deps: ToolDependencies) -> bool:
        """With the app's timer scheduler, the timer is set at once and the scheduler reports when it rings."""
        return deps.tasks is None or deps.tasks.timers is None

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Set the timer in the app's scheduler, or sleep for the requested time and report it done."""
        try:
            seconds = int(kwargs["seconds"])
        except (KeyError, TypeError, ValueError):
            return {"error": "seconds must be a whole number"}
        if not 1 <= seconds <= _MAX_SECONDS:
            return {"error": f"seconds must be between 1 and {_MAX_SECONDS}"}
        label = str(kwargs.get("label") or "").strip()
        if deps.tasks is None or deps.tasks.timers is None:
            logger.info("Tool call: set_timer seconds=%d label=%s", seconds, label)
            await asyncio.sleep(seconds)
            return {"done": True, "seconds": seconds, "label": label}
        replaces = str(kwargs.get("replaces") or "").strip() or None
        logger.info("Tool call: set_timer seconds=%d label=%s replaces=%s", seconds, label, replaces)
        call = CURRENT_TOOL_CALL.get()
        submitted = deps.tasks.submit(call.id if call is not None else None, TimerRequest(seconds, label, replaces))
        if call is not None:
            call.handed_off = True  # the scheduler publishes this call's task.done, cancelled or superseded
        result: dict[str, Any] = {
            "status": "scheduled",
            "timer_id": submitted.task_id,
            "seconds": seconds,
            "label": label,
        }
        if submitted.replaced is not None:
            result["replaced"] = submitted.replaced
        elif replaces is not None:
            result["note"] = f"No running timer matched {replaces!r}; this one was added."
        return result
