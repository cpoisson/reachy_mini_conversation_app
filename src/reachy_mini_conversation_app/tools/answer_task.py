import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class AnswerTask(Tool):
    """Pass the user's answer to the question a delegated request asked."""

    name = "answer_task"
    description = (
        "Pass the user's answer to a question your backend assistant asked about a delegated request. `task_id` "
        "may be omitted when only one question is waiting."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "task_id": {"type": "string", "description": "The delegated request the question is about."},
            "text": {"type": "string", "description": "The user's answer, in their words."},
        },
        "required": ["text"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Post the answer to the request's pending question."""
        if deps.tasks is None or deps.tasks.delegation is None:
            return {"error": "No delegation backend is configured."}
        text = str(kwargs.get("text") or "").strip()
        if not text:
            return {"error": "text must hold the user's answer"}
        task_id = str(kwargs.get("task_id") or "").strip() or None
        pending = deps.tasks.pending_questions()
        if task_id is None:
            if not pending:
                return {"error": "No question is waiting."}
            if len(pending) > 1:
                questions = [{"task_id": waiting.task_id, "question": waiting.question} for waiting in pending]
                return {"error": "Several questions are waiting: name the task_id.", "questions": questions}
            task_id = pending[0].task_id
        elif all(delegation.task_id != task_id for delegation in pending):
            return {"error": f"No question is waiting for {task_id!r}."}
        logger.info("Tool call: answer_task task_id=%s", task_id)
        status = await deps.tasks.answer(task_id, text)
        if status == "failed":
            return {"error": "The answer could not be passed on; try again."}
        if status == "answered":
            return {
                "status": "already_answered",
                "task_id": task_id,
                "message": "That question was already answered; tell the user briefly.",
            }
        if status == "unknown":
            return {
                "status": "unknown_question",
                "task_id": task_id,
                "message": "Your backend assistant no longer asks that question; tell the user briefly.",
            }
        return {"status": "sent", "task_id": task_id}
