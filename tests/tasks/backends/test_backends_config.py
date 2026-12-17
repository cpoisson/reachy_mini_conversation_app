"""tasks.toml parsing, the environment fallback and the speakable cleanup of an openai backend's answer."""

import logging
import tomllib
from pathlib import Path

import pytest

import reachy_mini_conversation_app.config as config_mod
from reachy_mini_conversation_app.tasks.backends.config import (
    Rule,
    TasksConfig,
    LocalBackend,
    OpenAIBackend,
    TaskApiBackend,
    TasksConfigError,
    load_tasks_config,
    parse_tasks_config,
)
from reachy_mini_conversation_app.tasks.backends.openai import to_speakable


EXAMPLE = """
default = { backend = "gateway" }

[[backends]]
name = "quick"
type = "openai"
url = "https://llm.example/v1/"
model = "small-model"
token_env = "QUICK_TOKEN"
timeout_s = 20

[[backends]]
name = "gateway"
type = "task-api"
url = "http://gateway.local:8780"
token_env = "GATEWAY_TOKEN"
profile = "research"

[[backends]]
name = "no-code"
type = "local"
reply = "I can't write code from here."

[[rules]]
kind = "coding"
backend = "gateway"
profile = "coding"
repo = "reachy_mini_conversation_app"

[[rules]]
keywords = ["météo", "weather"]
backend = "quick"

[[rules]]
kind = "question"
backend = "quick"
"""

_LOCAL = '[[backends]]\nname = "a"\ntype = "local"\nreply = "no"\n'


def parse(text: str = EXAMPLE) -> TasksConfig:
    """Parse ``tasks.toml`` text."""
    return parse_tasks_config(tomllib.loads(text))


def test_example_parses_into_backends_rules_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tokens come from the variables the backends name; URLs lose their trailing slash."""
    monkeypatch.setenv("QUICK_TOKEN", "q-token")
    monkeypatch.setenv("GATEWAY_TOKEN", "g-token")
    tasks_config = parse()
    assert tasks_config.backends == {
        "quick": OpenAIBackend("quick", "https://llm.example/v1", "small-model", "q-token", 20.0),
        "gateway": TaskApiBackend("gateway", "http://gateway.local:8780", "g-token", "research"),
        "no-code": LocalBackend("no-code", "I can't write code from here."),
    }
    assert tasks_config.default == Rule("gateway")
    assert tasks_config.rules[0] == Rule("gateway", "coding", "coding", (), "reachy_mini_conversation_app")
    assert tasks_config.rules[1].keywords == ("météo", "weather")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", r"no \[\[backends"),
        ('[[backends]]\nname = "a"\ntype = "ftp"\nurl = "x"', "type must be"),
        ('[[backends]]\nname = "a"\ntype = "openai"\nurl = "http://x"', "model"),
        ('[[backends]]\ntype = "local"\nreply = "no"', "name"),
        (_LOCAL + _LOCAL, "is taken"),
        (_LOCAL + '[[rules]]\nbackend = "b"\nkind = "coding"', "unknown backend"),
        (_LOCAL + '[[rules]]\nbackend = "a"\nkind = "poetry"', "kind must be"),
        (_LOCAL + '[[rules]]\nbackend = "a"', "kind or keywords"),
        (_LOCAL + _LOCAL.replace('"a"', '"b"'), "default"),
        (_LOCAL + '[[rule]]\nbackend = "a"\nkind = "coding"', "unknown key.*rule"),
        ('[[backends]]\nname = "a"\ntype = "task-api"\nurl = "http://x"\ntoken = "secret"', "unknown key.*token"),
        ('default = { backend = "a", kind = "coding" }\n' + _LOCAL, "default: unknown key.*kind"),
        (_LOCAL + '[[rules]]\nbackend = "a"\nkind = "coding"\ncapabilities = "code"', "capabilities must be"),
        ('default = { backend = "a", capabilities = [""] }\n' + _LOCAL, "capabilities must be"),
    ],
)
def test_invalid_config_is_refused_with_the_reason(text: str, message: str) -> None:
    """A mistake in the file names what is wrong instead of sending requests somewhere unexpected."""
    with pytest.raises(TasksConfigError, match=message):
        parse(text)


def test_route_capabilities_are_gathered_default_first_and_once() -> None:
    """Each route says what it can do; the talker is told the whole list, without repeats."""
    tasks_config = parse(
        'default = { backend = "a", capabilities = ["research the web", "check the home machines"] }\n'
        + _LOCAL
        + '[[rules]]\nbackend = "a"\nkind = "coding"\ncapabilities = [" work on code ", "research the web"]\n'
    )
    assert tasks_config.rules[0].capabilities == ("work on code", "research the web")
    assert tasks_config.capabilities == ("research the web", "check the home machines", "work on code")
    assert parse(_LOCAL).capabilities == ()


def test_a_single_backend_is_the_default() -> None:
    """With one backend, default can be left out."""
    assert parse(_LOCAL).default == Rule("a")


def test_file_wins_over_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """tasks.toml present: TASK_API_URL is ignored."""
    path = tmp_path / "tasks.toml"
    path.write_text(_LOCAL, encoding="utf-8")
    monkeypatch.setattr(config_mod.config, "TASK_API_URL", "http://env.local")
    tasks_config = load_tasks_config(path)
    assert tasks_config is not None and list(tasks_config.backends) == ["a"]


def test_unreadable_file_is_an_error(tmp_path: Path) -> None:
    """Broken TOML raises TasksConfigError: the app logs it and turns delegation off."""
    path = tmp_path / "tasks.toml"
    path.write_text("[[backends", encoding="utf-8")
    with pytest.raises(TasksConfigError):
        load_tasks_config(path)


def test_environment_makes_one_task_api_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No file: TASK_API_URL, TASK_API_TOKEN and TASK_API_PROFILE make the only backend; neither: none."""
    monkeypatch.setattr(config_mod.config, "TASK_API_URL", None)
    assert load_tasks_config(tmp_path / "tasks.toml") is None
    monkeypatch.setattr(config_mod.config, "TASK_API_URL", "http://gateway.local:8780")
    monkeypatch.setattr(config_mod.config, "TASK_API_TOKEN", "a-token")
    monkeypatch.setattr(config_mod.config, "TASK_API_PROFILE", "research")
    tasks_config = load_tasks_config(None)
    assert tasks_config is not None and tasks_config.default == Rule("task-api")
    assert tasks_config.backends == {
        "task-api": TaskApiBackend("task-api", "http://gateway.local:8780", "a-token", "research")
    }


def test_decision_backend_variables_are_a_deprecated_alias(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """DECISION_BACKEND_URL and _TOKEN still configure the backend, with a warning to rename them."""
    monkeypatch.delenv("TASK_API_URL", raising=False)
    monkeypatch.delenv("TASK_API_TOKEN", raising=False)
    monkeypatch.setenv("DECISION_BACKEND_URL", "http://old.local:8780")
    monkeypatch.setenv("DECISION_BACKEND_TOKEN", "old-token")
    config_mod.refresh_runtime_config_from_env()
    try:
        with caplog.at_level(logging.WARNING):
            tasks_config = load_tasks_config(None)
        assert tasks_config is not None
        assert tasks_config.backends["task-api"] == TaskApiBackend("task-api", "http://old.local:8780", "old-token")
        assert "DECISION_BACKEND_URL is deprecated" in caplog.text
    finally:
        monkeypatch.delenv("DECISION_BACKEND_URL")
        monkeypatch.delenv("DECISION_BACKEND_TOKEN")
        config_mod.refresh_runtime_config_from_env()


def test_speakable_strips_markdown_links_and_extra_sentences() -> None:
    """The openai backend's answer is cut to what a speech synthesizer should read."""
    text = "# Title\n**Lima** is the [capital](https://x.y). See https://x.y. It is big. Very big. Huge"
    assert to_speakable(text) == "Title Lima is the capital. See It is big. Very big."


def test_task_api_rule_without_any_profile_is_warned_about(caplog: pytest.LogCaptureFixture) -> None:
    """Neither the rule nor the backend names a profile: the service will use its default, said loudly at load."""
    text = '[[backends]]\nname = "g"\ntype = "task-api"\nurl = "http://g"\n[[rules]]\nkind = "coding"\nbackend = "g"\n'
    with caplog.at_level(logging.WARNING):
        parse(text)
    assert "rule coding sends to g without a profile" in caplog.text
    assert "default sends to g without a profile" in caplog.text
