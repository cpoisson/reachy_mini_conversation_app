"""JSON-RPC methods for the web UI's Tasks panel, and its ``tasks.changed`` notification."""

import threading
from typing import Any
from collections.abc import Callable, Awaitable

from reachy_mini.io.jsonrpc import JsonRpcError
from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_mini_conversation_app.tasks.view import TaskView


PUSH_INTERVAL_S = 0.25  # a burst of events (an announcement's lifecycle) is pushed as one snapshot


def register_task_methods(
    rpc: JsonRpcServer,
    tasks: TaskView,
    cancel: Callable[[str], Awaitable[dict[str, Any]]],
) -> None:
    """Register tasks.list and tasks.cancel, and broadcast tasks.changed after changes, throttled."""
    push_lock = threading.Lock()
    push_timer: threading.Timer | None = None

    def push() -> None:
        nonlocal push_timer
        with push_lock:
            push_timer = None
        rpc.broadcast_threadsafe("tasks.changed", tasks.snapshot())

    def on_change() -> None:
        nonlocal push_timer
        with push_lock:
            if push_timer is not None:
                return
            push_timer = threading.Timer(PUSH_INTERVAL_S, push)
            push_timer.daemon = True
            push_timer.start()

    tasks.on_change = on_change

    def _list(_params: dict[str, Any]) -> dict[str, Any]:
        return tasks.snapshot()

    async def _cancel(params: dict[str, Any]) -> dict[str, Any]:
        task_id = params.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise JsonRpcError("cancel requires 'task_id'", reason="invalid_params", code=-32602)
        return await cancel(task_id)

    rpc.register("tasks.list", _list)
    rpc.register("tasks.cancel", _cancel)
