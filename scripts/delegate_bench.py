#!/usr/bin/env python3
"""Ask the talker each labelled question on an emptied conversation and report which tools it picks.

The realtime session gets the robot's instructions and tool list (default profile, delegate and answer_task offered, timers
on). Only the first response is read; its tool calls are recorded and never run, so no task backend is contacted.
Each run is written to ``probes.jsonl`` as it ends; ``--rescore`` rebuilds the report from that file.
"""

import json
import time
import asyncio
import logging
import tomllib
import argparse
from typing import Any
from pathlib import Path
from datetime import datetime
from dataclasses import asdict

import httpx
from openai import AsyncOpenAI, OpenAIError
from huggingface_hub import get_token
from websockets.exceptions import ConnectionClosed
from openai.resources.realtime.realtime import AsyncRealtimeConnection

from reachy_mini_conversation_app.config import config, parse_hf_realtime_url
from reachy_mini_conversation_app.events import EventBus
from reachy_mini_conversation_app.tasks.manager import TaskManager
from reachy_mini_conversation_app.delegate_bench import (
    CONDITIONS,
    SEARCH_TOOL,
    Probe,
    Question,
    ToolCall,
    Condition,
    score,
    render_report,
    load_questions,
    short_tool_name,
)
from reachy_mini_conversation_app.tools.core_tools import ToolSpec, ToolDependencies, get_tool_specs
from reachy_mini_conversation_app.huggingface_realtime import BACKGROUND_EVENT_MARKER, HuggingFaceRealtimeHandler
from reachy_mini_conversation_app.tasks.backends.config import parse_tasks_config
from reachy_mini_conversation_app.tasks.backends.timers import TimerScheduler


logger = logging.getLogger("delegate_bench")
QUESTIONS = Path(__file__).with_name("delegate_bench_questions.json")
RESPONSE_TIMEOUT_S = 45.0
RESET_TIMEOUT_S = 10.0


def session_configs(
    language: str, excluded: list[str] | None = None, tasks_config: Path | None = None
) -> dict[Condition, dict[str, Any]]:
    """Build the robot's session config for each condition, as the handler does when delegation is configured.

    ``excluded`` names tools (by short name) left out of every condition, as when they are unchecked in the app.
    ``tasks_config`` is a ``tasks.toml`` whose route capabilities the delegate tool describes; no backend is built.
    """
    config.ANNOUNCER_ENABLED = True
    config.TASK_BACKENDS_LOADED = True  # offers delegate and answer_task; no backend is built
    config.REALTIME_TRANSCRIPTION_LANGUAGE = language
    bus = EventBus()
    # The timer scheduler only shapes set_timer's spec (it offers `replaces`); it is never started.
    routes = parse_tasks_config(tomllib.loads(tasks_config.read_text(encoding="utf-8"))) if tasks_config else None
    deps = ToolDependencies(
        reachy_mini=None,
        movement_manager=None,
        tasks=TaskManager(timers=TimerScheduler(":memory:", bus), config=routes),
    )
    handler = HuggingFaceRealtimeHandler(deps, events=bus)
    names = [spec["name"] for spec in get_tool_specs(deps=deps)]
    unchecked = [name for name in names if short_tool_name(name) in (excluded or [])]
    search = [name for name in names if short_tool_name(name) == SEARCH_TOOL]
    tool_lists: dict[Condition, list[ToolSpec]] = {
        "with_search": get_tool_specs(exclusion_list=unchecked, deps=deps),
        "no_search": get_tool_specs(exclusion_list=unchecked + search, deps=deps),
    }
    return {condition: dict(handler._get_session_config(tools)) for condition, tools in tool_lists.items()}


def conversation_items(question: Question) -> list[dict[str, Any]]:
    """Turn the question's context and text into realtime conversation items."""
    items: list[dict[str, Any]] = []
    for turn in question.context:
        if "user" in turn or "event" in turn:
            text = turn["user"] if "user" in turn else f"{BACKGROUND_EVENT_MARKER} {turn['event']}"
            items.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]})
        elif "assistant" in turn:
            items.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": turn["assistant"]}],
                }
            )
        else:
            items.append(
                {
                    "type": "function_call",
                    "call_id": turn["call_id"],
                    "name": turn["call"],
                    "arguments": json.dumps(turn["arguments"], ensure_ascii=False),
                }
            )
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": turn["call_id"],
                    "output": json.dumps(turn["output"], ensure_ascii=False),
                }
            )
    items.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": question.text}]})
    return items


class SessionLimited(Exception):
    """The session proxy refused a new session for now."""

    def __init__(self, retry_after_s: float) -> None:
        """Keep how long the proxy asks to wait."""
        super().__init__(f"session proxy rate limit, retry after {retry_after_s:.0f}s")
        self.retry_after_s = retry_after_s


async def open_client(token: str | None) -> tuple[AsyncOpenAI, dict[str, str]]:
    """Allocate a session on the Hugging Face proxy, as the app does, and build its realtime client."""
    headers = {"User-Agent": "reachy-mini-conversation-app"}
    if token:
        headers["X-Reachy-Mini-Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=15.0) as http:
        response = await http.post(config.HF_REALTIME_SESSION_URL, headers=headers, json={})
    if response.status_code == 429:
        raise SessionLimited(float(response.headers.get("retry-after", 60)))
    response.raise_for_status()
    parsed = parse_hf_realtime_url(response.json()["connect_url"])
    client = AsyncOpenAI(
        api_key=token or "DUMMY", base_url=parsed.base_url, websocket_base_url=parsed.websocket_base_url
    )
    return client, parsed.connect_query


async def ask(connection: AsyncRealtimeConnection, question: Question, probe: Probe, session: dict[str, Any]) -> None:
    """Ask one question on an empty conversation, record its first response, then delete every item it added.

    The proxy allows few new sessions, so one session serves every question and its conversation is emptied in
    between. The tool calls are never answered.
    """
    await connection.session.update(session=session)  # type: ignore[arg-type]
    created: list[str] = []
    for item in conversation_items(question):
        await connection.conversation.item.create(item=item)  # type: ignore[arg-type]
    started = time.monotonic()
    await connection.response.create()
    try:
        async with asyncio.timeout(RESPONSE_TIMEOUT_S):
            async for event in connection:
                if event.type in (
                    "conversation.item.created",
                    "conversation.item.added",
                    "response.output_item.added",
                ):
                    if event.item.id and event.item.id not in created:
                        created.append(event.item.id)
                if event.type == "error":
                    probe.error = str(event.error.message)
                    break
                if event.type == "response.output_item.added" and event.item.type == "function_call":
                    if probe.first_call_s is None:
                        probe.first_call_s = time.monotonic() - started
                elif event.type == "response.function_call_arguments.done":
                    try:
                        arguments = json.loads(event.arguments or "{}")
                    except json.JSONDecodeError:
                        arguments = {"_raw": event.arguments}
                    probe.calls.append(ToolCall(event.name or "", arguments if isinstance(arguments, dict) else {}))
                elif event.type == "response.output_audio_transcript.done":
                    probe.transcript += event.transcript
                elif event.type == "response.done":
                    probe.response_done_s = time.monotonic() - started
                    break
    except TimeoutError:
        probe.error = f"no response.done within {RESPONSE_TIMEOUT_S:.0f}s"
        await connection.response.cancel()
    for item_id in created:
        await connection.conversation.item.delete(item_id=item_id)
    unanswered = len(created)
    try:
        async with asyncio.timeout(RESET_TIMEOUT_S):
            async for event in connection:
                if event.type == "error":
                    logger.warning("While emptying the conversation: %s", event.error.message)
                unanswered -= event.type in ("conversation.item.deleted", "error")
                if unanswered <= 0:
                    break
    except TimeoutError:
        probe.error = probe.error or f"conversation not emptied: {unanswered} deletes unanswered"


async def run(args: argparse.Namespace, questions: list[Question], out_dir: Path) -> list[Probe]:
    """Ask every question ``--reps`` times under each condition, in one session reopened only if it drops."""
    sessions = session_configs(args.language, args.exclude_tools, args.tasks_config)
    token = (config.HF_TOKEN or "").strip() or get_token()
    jobs = [
        Probe(question.id, condition, repetition)
        for repetition in range(1, args.reps + 1)
        for condition in args.conditions
        for question in questions
    ]
    by_id = {question.id: question for question in questions}
    done: list[Probe] = []
    with (out_dir / "probes.jsonl").open("a", encoding="utf-8") as log:
        while len(done) < len(jobs):
            try:
                client, query = await open_client(token)
            except SessionLimited as limited:
                logger.warning("%s; waiting", limited)
                await asyncio.sleep(limited.retry_after_s + 5)
                continue
            try:
                async with client.realtime.connect(extra_query=query) as connection:
                    logger.info("Session open")
                    for probe in jobs[len(done) :]:
                        await ask(connection, by_id[probe.question_id], probe, sessions[probe.condition])
                        done.append(probe)
                        log.write(json.dumps(asdict(probe), ensure_ascii=False) + "\n")
                        log.flush()
                        logger.info(
                            "[%d/%d] %s %s #%d -> %s%s",
                            len(done),
                            len(jobs),
                            probe.question_id,
                            probe.condition,
                            probe.repetition,
                            "+".join(short_tool_name(call.name) for call in probe.calls) or "none",
                            f" ERROR {probe.error}" if probe.error else "",
                        )
            except (ConnectionClosed, OpenAIError, OSError, TimeoutError) as exc:
                # The question being asked when the session dropped is asked again in the next one.
                jobs[len(done)] = Probe(
                    jobs[len(done)].question_id, jobs[len(done)].condition, jobs[len(done)].repetition
                )
                logger.warning("Session lost (%s: %s); reopening", type(exc).__name__, exc)
    return done


def probe_from_json(record: dict[str, Any]) -> Probe:
    """Read back one ``probes.jsonl`` line."""
    calls = [ToolCall(**call) for call in record.pop("calls")]
    return Probe(**record, calls=calls)


def write_report(questions: list[Question], probes: list[Probe], out_dir: Path, header: str) -> Path:
    """Score the probes and write ``report.md``."""
    by_id = {question.id: question for question in questions}
    verdicts = [score(by_id[probe.question_id], probe) for probe in probes if probe.question_id in by_id]
    report = out_dir / "report.md"
    report.write_text(render_report(questions, verdicts, header), encoding="utf-8")
    return report


def main() -> None:
    """Parse arguments, run or rescore, and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS, help="question set (JSON)")
    parser.add_argument("--out", type=Path, default=Path("delegate-bench"), help="directory each run gets a folder in")
    parser.add_argument("--reps", type=int, default=3, help="times each question is asked per condition")
    parser.add_argument(
        "--condition",
        dest="conditions",
        action="append",
        choices=CONDITIONS,
        help="tool list to test; repeat for several (default: both)",
    )
    parser.add_argument("--only", action="append", help="question id to ask; repeat for several (default: all)")
    parser.add_argument("--language", default="fr", help="session language, as set in the app (fr, en, auto...)")
    parser.add_argument(
        "--exclude-tool",
        dest="exclude_tools",
        action="append",
        default=[],
        help="tool (short name) to leave out of every condition, as when unchecked in the app; repeat for several",
    )
    parser.add_argument(
        "--tasks-config",
        type=Path,
        help="tasks.toml whose route capabilities the delegate tool lists, as on the robot",
    )
    parser.add_argument("--rescore", type=Path, help="rebuild the report of this run directory without asking")
    args = parser.parse_args()
    args.conditions = args.conditions or list(CONDITIONS)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("httpx", "reachy_mini_conversation_app"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    questions = load_questions(args.questions)
    if args.only:
        questions = [question for question in questions if question.id in args.only]
    if args.rescore:
        out_dir = args.rescore
        lines = (out_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        probes = [probe_from_json(json.loads(line)) for line in lines if line.strip()]
    else:
        out_dir = args.out / f"delegate-choice-{datetime.now():%Y%m%d-%H%M%S}"
        out_dir.mkdir(parents=True, exist_ok=True)
        probes = asyncio.run(run(args, questions, out_dir))
    order = {question.id: index for index, question in enumerate(questions)}
    probes.sort(key=lambda probe: (order.get(probe.question_id, len(order)), probe.condition, probe.repetition))
    header = (
        f"# Delegate choice bench\n\n{len(questions)} questions, conditions {', '.join(sorted({p.condition for p in probes}))}, "
        f"{len(probes)} runs, language `{args.language}`, questions `{args.questions.name}`"
        f"{', tools left out: ' + ', '.join(args.exclude_tools) if args.exclude_tools else ''}"
        f"{', tasks config `' + args.tasks_config.name + '`' if args.tasks_config else ''}. "
        "Strict: exactly the expected tools (and delegate kind / replaces when labelled). "
        "Lenient: an acceptable alternative. Expressive tools (play_emotion, move_head) ignored."
    )
    report = write_report(questions, probes, out_dir, header)
    print(report)


if __name__ == "__main__":
    main()
