"""The task backends delegated requests run on, as ``tasks.toml`` declares them, and the OpenAI-compatible call.

``tasks.toml`` sits in the app's settings directory and is read at startup. Each ``[[backends]]`` entry has a
``name`` and a ``type``: ``local`` (a fixed reply, answered in-process), ``openai`` (an OpenAI-compatible chat
completions endpoint asked for a short spoken answer) or ``task-api`` (a remote service speaking the task API).
``[[rules]]`` and ``default`` tell the task manager which backend takes a request. Without the file,
``TASK_API_URL`` (formerly ``DECISION_BACKEND_URL``) makes a single ``task-api`` backend.
"""

import os
import re
import logging
import tomllib
from typing import Any, Literal
from pathlib import Path
from dataclasses import dataclass

import httpx

from reachy_mini_conversation_app.config import config


logger = logging.getLogger(__name__)

KINDS = ("question", "research", "coding", "other")
DEFAULT_OPENAI_TIMEOUT_S = 30.0
ENV_BACKEND = "task-api"  # name of the backend made from TASK_API_URL
_UNDETERMINED_LANGUAGE = "und"
# The keys each table may hold: anything else is a typo, refused rather than ignored.
_TOP_KEYS = {"backends", "rules", "default"}
_BACKEND_KEYS = {
    "local": {"name", "type", "reply"},
    "openai": {"name", "type", "url", "model", "token_env", "timeout_s"},
    "task-api": {"name", "type", "url", "token_env", "profile"},
}
_RULE_KEYS = {"backend", "profile", "kind", "keywords", "repo"}
_DEFAULT_KEYS = {"backend", "profile", "repo"}
_MAX_TOKENS = 300
MAX_SENTENCES = 3
_SENTENCE_END = re.compile(r"(?<=[.!?…。！？])\s+")

ANSWER_PROMPT = (
    "You are the reasoning backend of a voice assistant. Your answer is read aloud by a speech synthesizer. "
    "Answer the task {language}. Use at most three short, plain sentences. No markdown, no lists, no headings, "
    "no links, no code, no emojis. If you cannot answer, say so in one sentence."
)


class TasksConfigError(ValueError):
    """``tasks.toml`` cannot be used as written."""


class ChatError(Exception):
    """A chat completions endpoint refused the request or answered without text."""

    def __init__(self, message: str, *, rejected: bool) -> None:
        """Describe the failure; ``rejected`` when asking again cannot help."""
        super().__init__(message)
        self.rejected = rejected


@dataclass(frozen=True)
class LocalBackend:
    """Answers in-process with a fixed reply, which the robot says in its own words."""

    name: str
    reply: str


@dataclass(frozen=True)
class OpenAIBackend:
    """An OpenAI-compatible chat completions endpoint; ``url`` is its base, without ``/chat/completions``."""

    name: str
    url: str
    model: str
    token: str | None
    timeout_s: float = DEFAULT_OPENAI_TIMEOUT_S


@dataclass(frozen=True)
class TaskApiBackend:
    """A remote service speaking the task API; ``profile`` is the one asked for when the rule names none."""

    name: str
    url: str
    token: str | None
    profile: str | None = None


Backend = LocalBackend | OpenAIBackend | TaskApiBackend
BackendType = Literal["local", "openai", "task-api"]


@dataclass(frozen=True)
class Rule:
    """Send to ``backend`` a request of this ``kind`` or whose text holds one of ``keywords``.

    ``profile`` and ``repo`` (one of the profile's allowed repositories) are passed to a task-API backend.
    """

    backend: str
    profile: str | None = None
    kind: str | None = None
    keywords: tuple[str, ...] = ()
    repo: str | None = None


@dataclass(frozen=True)
class TasksConfig:
    """The backends by name, the rules in order and the default."""

    backends: dict[str, Backend]
    default: Rule
    rules: tuple[Rule, ...] = ()


def backend_type(backend: Backend) -> BackendType:
    """Return the type of ``backend`` as written in ``tasks.toml``."""
    if isinstance(backend, LocalBackend):
        return "local"
    return "openai" if isinstance(backend, OpenAIBackend) else "task-api"


def load_tasks_config(path: Path | None) -> TasksConfig | None:
    """Read ``path`` if it exists, else make a single task-API backend from the environment; None if neither."""
    if path is not None and path.is_file():
        try:
            document = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise TasksConfigError(f"{path}: {exc}") from exc
        if config.TASK_API_URL:
            logger.info("%s is set: TASK_API_URL is ignored", path)
        return parse_tasks_config(document)
    if not config.TASK_API_URL:
        return None
    for name in ("URL", "TOKEN"):
        if os.getenv(f"DECISION_BACKEND_{name}") and not os.getenv(f"TASK_API_{name}"):
            logger.warning("DECISION_BACKEND_%s is deprecated: rename it TASK_API_%s", name, name)
    backend = TaskApiBackend(ENV_BACKEND, config.TASK_API_URL, config.TASK_API_TOKEN, config.TASK_API_PROFILE)
    tasks_config = TasksConfig(backends={ENV_BACKEND: backend}, default=Rule(ENV_BACKEND))
    _warn_without_profile(tasks_config)
    return tasks_config


def parse_tasks_config(document: dict[str, Any]) -> TasksConfig:
    """Validate a parsed ``tasks.toml``."""
    _refuse_unknown_keys(document, _TOP_KEYS, "tasks.toml")
    raw_backends = document.get("backends")
    if not isinstance(raw_backends, list) or not raw_backends:
        raise TasksConfigError("tasks.toml declares no [[backends]]")
    backends: dict[str, Backend] = {}
    for index, table in enumerate(raw_backends):
        backend = _parse_backend(table, f"backends[{index}]")
        if backend.name in backends:
            raise TasksConfigError(f"backends[{index}]: the name {backend.name!r} is taken")
        backends[backend.name] = backend

    def rule(table: object, where: str) -> Rule:
        if not isinstance(table, dict):
            raise TasksConfigError(f"{where} must be a table")
        _refuse_unknown_keys(table, _DEFAULT_KEYS if where == "default" else _RULE_KEYS, where)
        name = _required(table, "backend", where)
        if name not in backends:
            raise TasksConfigError(f"{where} names an unknown backend {name!r}")
        kind = _optional(table, "kind", where)
        if kind is not None and kind not in KINDS:
            raise TasksConfigError(f"{where}: kind must be one of {', '.join(KINDS)}")
        keywords = table.get("keywords", [])
        if not isinstance(keywords, list) or not all(isinstance(word, str) and word.strip() for word in keywords):
            raise TasksConfigError(f"{where}: keywords must be a list of words")
        words = tuple(word.strip() for word in keywords)
        return Rule(name, _optional(table, "profile", where), kind, words, _optional(table, "repo", where))

    raw_rules = document.get("rules", [])
    if not isinstance(raw_rules, list):
        raise TasksConfigError("rules must be an array of tables: [[rules]]")
    rules = tuple(rule(table, f"rules[{index}]") for index, table in enumerate(raw_rules))
    if any(item.kind is None and not item.keywords for item in rules):
        raise TasksConfigError("each rule needs a kind or keywords")
    if "default" in document:
        default = rule(document["default"], "default")
    elif len(backends) == 1:
        default = Rule(next(iter(backends)))
    else:
        raise TasksConfigError("default = { backend = ... } is required with several backends")
    tasks_config = TasksConfig(backends, default, rules)
    _warn_without_profile(tasks_config)
    return tasks_config


def _refuse_unknown_keys(table: dict[str, Any], known: set[str], where: str) -> None:
    unknown = sorted(set(table) - known)
    if unknown:
        raise TasksConfigError(f"{where}: unknown key(s) {', '.join(unknown)}")


def _warn_without_profile(tasks_config: TasksConfig) -> None:
    """Warn about the rules sending to a task-API backend without a profile: the service picks its default."""
    rules = [("default", tasks_config.default)]
    rules += [(f"rule {rule.kind or ', '.join(rule.keywords)}", rule) for rule in tasks_config.rules]
    for label, rule in rules:
        backend = tasks_config.backends[rule.backend]
        if isinstance(backend, TaskApiBackend) and not (rule.profile or backend.profile):
            logger.warning(
                "tasks: %s sends to %s without a profile, nor has the backend one: the service uses its default",
                label,
                backend.name,
            )


def _parse_backend(table: object, where: str) -> Backend:
    if not isinstance(table, dict):
        raise TasksConfigError(f"{where} must be a table")
    name = _required(table, "name", where)
    kind = _required(table, "type", where)
    if kind in _BACKEND_KEYS:
        _refuse_unknown_keys(table, _BACKEND_KEYS[kind], where)
    if kind == "local":
        return LocalBackend(name, _required(table, "reply", where))
    token = _token(table, where)
    url = _required(table, "url", where).rstrip("/")
    if kind == "openai":
        timeout_s = table.get("timeout_s", DEFAULT_OPENAI_TIMEOUT_S)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise TasksConfigError(f"{where}.timeout_s must be a positive number of seconds")
        return OpenAIBackend(name, url, _required(table, "model", where), token, float(timeout_s))
    if kind == "task-api":
        return TaskApiBackend(name, url, token, _optional(table, "profile", where))
    raise TasksConfigError(f"{where}: type must be local, openai or task-api")


def _required(table: dict[str, Any], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise TasksConfigError(f"{where}.{key} must be a non-empty string")
    return value.strip()


def _optional(table: dict[str, Any], key: str, where: str) -> str | None:
    return None if table.get(key) is None else _required(table, key, where)


def _token(table: dict[str, Any], where: str) -> str | None:
    """Read the token from the environment variable the backend names: secrets stay out of the file."""
    variable = _optional(table, "token_env", where)
    if variable is None:
        return None
    token = os.getenv(variable)
    if not token:
        logger.warning("%s: %s is not set; requests go unauthenticated", where, variable)
    return token or None


async def chat_completion(
    backend: OpenAIBackend,
    system: str,
    user: str,
    *,
    max_tokens: int = _MAX_TOKENS,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Return the text of one chat completion; raises ``httpx.HTTPError`` or :class:`ChatError`."""
    headers = {"Authorization": f"Bearer {backend.token}"} if backend.token else {}
    body = {
        "model": backend.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    timeout = httpx.Timeout(backend.timeout_s, connect=min(2.0, backend.timeout_s))
    async with httpx.AsyncClient(headers=headers, timeout=timeout, transport=transport) as client:
        response = await client.post(f"{backend.url}/chat/completions", json=body)
    if response.status_code != 200:
        rejected = response.status_code < 500 and response.status_code != 429
        raise ChatError(f"chat completions answered {response.status_code}: {response.text[:200]}", rejected=rejected)
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (ValueError, LookupError, TypeError) as exc:
        raise ChatError(f"unreadable chat completion: {exc}", rejected=False) from exc
    if not isinstance(content, str) or not content.strip():
        raise ChatError("empty chat completion", rejected=False)
    return content


def answer_prompt(language: str) -> str:
    """Return the system prompt asking for a short spoken answer in ``language`` (BCP-47)."""
    if language == _UNDETERMINED_LANGUAGE:
        return ANSWER_PROMPT.format(language="in the language it is written in")
    return ANSWER_PROMPT.format(language=f"in the language with BCP-47 code '{language}'")


def to_speakable(text: str) -> str:
    """Strip what a speech synthesizer should not read, in case the model ignores the prompt.

    Removes reasoning blocks (also unclosed, when max_tokens cut them), code, links and markdown markers
    (line-leading headings, quotes and bullets, paired emphasis), keeps at most three sentences and drops a
    trailing fragment cut by max_tokens.
    """
    t = re.sub(r"<think>.*?(</think>|$)", " ", text, flags=re.S)
    t = re.sub(r"```.*?(```|$)", " ", t, flags=re.S)
    t = re.sub(r"`([^`\n]*)`", r"\1", t)
    t = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"^[ \t]*(#{1,6}|>|[-*+•]|\d+[.)])[ \t]+", "", t, flags=re.M)
    t = re.sub(r"(\*\*|__)(\S(?:.*?\S)?)\1", r"\2", t)
    t = re.sub(r"(?<![\w*])\*(\S(?:[^*]*?\S)?)\*(?![\w*])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    sentences = _SENTENCE_END.split(t)
    if len(sentences) > 1 and not re.search(r"[.!?…。！？][\"')»”]*$", sentences[-1]):
        sentences = sentences[:-1]  # fragment cut by max_tokens
    return " ".join(sentences[:MAX_SENTENCES])
