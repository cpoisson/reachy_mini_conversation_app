import logging
from typing import Any

from reachy_mini_conversation_app.prompts import get_session_language
from reachy_mini_conversation_app.tasks.manager import DelegatedRequest
from reachy_mini_conversation_app.tools.core_tools import CURRENT_TOOL_CALL, Tool, ToolDependencies
from reachy_mini_conversation_app.tasks.backends.config import KINDS


logger = logging.getLogger(__name__)

_UNDETERMINED_LANGUAGE = "und"  # BCP-47 for a session left on automatic language detection


class Delegate(Tool):
    """Hand a request to the task manager, which runs it on a task backend; its answer is announced when it comes."""

    name = "delegate"
    description = (
        "Hand a request to your backend assistant, only when neither you nor your other tools can do it: questions "
        "that need current or external facts, real reasoning or research, or work outside the robot. Answer simple "
        "conversation yourself. Write "
        "`task` so it stands alone, in the user's language: resolve 'it' and 'that', and include the names, places, "
        "dates and units from the conversation. Say one short lead-in ('let me check') and don't guess the answer: "
        "it will be given to you to say. To correct a pending request, call again with `replaces` set to its task_id "
        "(from this call's result or task_status)."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "The self-contained request, in the user's language."},
            "kind": {
                "type": "string",
                "enum": list(KINDS),
                "description": "What it is, if clear: a factual question, research to look up, coding work, or other.",
            },
            "replaces": {
                "type": "string",
                "description": "The task_id of a pending request this one corrects; omit for a new request.",
            },
        },
        "required": ["task"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Submit the request; the delegation client reports its outcome."""
        if deps.tasks is None or deps.tasks.delegation is None:
            return {"error": "No delegation backend is configured."}
        task = str(kwargs.get("task") or "").strip()
        if not task:
            return {"error": "task must describe the request"}
        replaces = str(kwargs.get("replaces") or "").strip() or None
        kind = kwargs.get("kind")
        kind = kind if kind in KINDS else None
        call = CURRENT_TOOL_CALL.get()
        if call is None:
            return {"error": "delegate must be called as a tool call"}
        language = get_session_language()
        logger.info("Tool call: delegate task_id=%s kind=%s replaces=%s", call.id, kind, replaces)
        language = language if language != "auto" else _UNDETERMINED_LANGUAGE
        submitted = deps.tasks.submit(call.id, DelegatedRequest(task, language, kind, replaces))
        call.handed_off = True  # the delegation client publishes this call's terminal event
        result: dict[str, Any] = {"status": "delegated", "task_id": call.id}
        if submitted.replaced is not None:
            result["replaced"] = submitted.replaced
        elif replaces is not None:
            result["note"] = f"No pending request matched {replaces!r}; this one was added."
        return result
