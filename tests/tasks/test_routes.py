"""tasks.list, tasks.cancel and the throttled tasks.changed notification over /rpc."""

import time
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reachy_mini.apps.jsonrpc_server import JsonRpcServer
from reachy_mini_conversation_app.events import EventBus
from reachy_mini_conversation_app.tasks.view import TaskView
from reachy_mini_conversation_app.tasks.routes import PUSH_INTERVAL_S, register_task_methods


def _start_timer(bus: EventBus, call_id: str) -> None:
    bus.publish(
        "tool.requested",
        "handler",
        {"name": "set_timer", "args": {"seconds": 60, "label": "tea"}},
        correlation_id=call_id,
    )
    payload = {"call_id": call_id, "task_id": call_id, "name": "set_timer", "long_running": True}
    bus.publish("tool.accepted", "tool_manager", payload, correlation_id=call_id)


def _server(cancelled: list[str]) -> tuple[FastAPI, JsonRpcServer, EventBus, TaskView]:
    async def cancel(task_id: str) -> dict[str, Any]:
        cancelled.append(task_id)
        return {"status": "cancelled", "tool_id": task_id}

    bus = EventBus()
    view = TaskView(bus)
    rpc = JsonRpcServer()
    register_task_methods(rpc, view, cancel)
    app = FastAPI()
    rpc.mount(app)
    return app, rpc, bus, view


def test_list_returns_the_snapshot_with_the_server_time() -> None:
    """tasks.list answers {now, tasks}, so the page counts down against the robot's clock."""
    app, _, bus, _ = _server([])
    _start_timer(bus, "call-1")
    time.sleep(PUSH_INTERVAL_S * 2)  # pushed while no page is connected: dropped
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "tasks.list"})
        result = ws.receive_json()["result"]
    assert abs(result["now"] - time.time()) < 5
    assert [(task["id"], task["kind"], task["label"]) for task in result["tasks"]] == [("call-1", "timer", "tea")]


def test_cancel_hands_the_task_id_to_task_cancel_and_requires_one() -> None:
    """tasks.cancel runs the cancel path with the task id; without one it is invalid."""
    cancelled: list[str] = []
    app, _, _, _ = _server(cancelled)
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "tasks.cancel", "params": {"task_id": "timer-1"}})
        assert ws.receive_json()["result"] == {"status": "cancelled", "tool_id": "timer-1"}
        ws.send_json({"jsonrpc": "2.0", "id": "2", "method": "tasks.cancel", "params": {}})
        assert ws.receive_json()["error"]["data"]["reason"] == "invalid_params"
    assert cancelled == ["timer-1"]


def test_a_burst_of_events_is_pushed_once_with_the_final_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """tasks.changed is throttled: three events within the interval make one notification."""
    _, rpc, bus, _ = _server([])
    pushed: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(rpc, "broadcast_threadsafe", lambda method, params: pushed.append((method, params)))
    _start_timer(bus, "call-1")
    bus.publish("task.done", "tool_manager", {"result": {}}, correlation_id="call-1")
    time.sleep(PUSH_INTERVAL_S * 3)

    assert len(pushed) == 1
    method, params = pushed[0]
    assert method == "tasks.changed" and params["tasks"][0]["outcome"] == "done"


def test_changes_reach_connected_pages_as_tasks_changed() -> None:
    """A page connected to /rpc receives tasks.changed, like the conversation.* notifications."""
    app, _, bus, _ = _server([])
    with TestClient(app).websocket_connect("/rpc") as ws:
        ws.send_json({"jsonrpc": "2.0", "id": "1", "method": "tasks.list"})
        assert ws.receive_json()["result"]["tasks"] == []
        _start_timer(bus, "call-1")
        message = ws.receive_json()
    assert message["method"] == "tasks.changed"
    assert message["params"]["tasks"][0]["id"] == "call-1"
