import logging
from typing import Any

from reachy_mini_conversation_app.prompts import get_session_language
from reachy_mini_conversation_app.tools.core_tools import CURRENT_TOOL_CALL, Tool, ToolDependencies


logger = logging.getLogger(__name__)

_UNDETERMINED_LANGUAGE = "und"  # BCP-47 for a session left on automatic language detection


class Delegate(Tool):
    """Hand a request to the decision backend; its answer is announced when it comes."""

    name = "delegate"
    description = (
        "Hand a request to your backend assistant. Use it only for questions that need current or external facts, "
        "real reasoning or research, or actions outside the robot; answer simple conversation yourself. Write "
        "`task` so it stands alone, in the user's language: resolve 'it' and 'that', and include the names, places, "
        "dates and units from the conversation. Say one short lead-in ('let me check') and don't guess the answer: "
        "it will be given to you to say. To correct a pending request, call again with `replaces` set to its task_id "
        "(from this call's result or task_status)."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "The self-contained request, in the user's language."},
            "replaces": {
                "type": "string",
                "description": "The task_id of a pending request this one corrects; omit for a new request.",
            },
        },
        "required": ["task"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Post the request; the decision backend client reports its outcome."""
        if deps.delegation is None:
            return {"error": "No decision backend is configured."}
        task = str(kwargs.get("task") or "").strip()
        if not task:
            return {"error": "task must describe the request"}
        replaces = str(kwargs.get("replaces") or "").strip() or None
        call = CURRENT_TOOL_CALL.get()
        if call is None:
            return {"error": "delegate must be called as a tool call"}
        language = get_session_language()
        logger.info("Tool call: delegate task_id=%s replaces=%s", call.id, replaces)
        replaced = deps.delegation.submit(
            call.id, task, language if language != "auto" else _UNDETERMINED_LANGUAGE, replaces=replaces
        )
        call.handed_off = True  # the decision backend client publishes this call's terminal event
        result: dict[str, Any] = {"status": "delegated", "task_id": call.id}
        if replaced is not None:
            result["replaced"] = replaced.task_id
        elif replaces is not None:
            result["note"] = f"No pending request matched {replaces!r}; this one was added."
        return result
