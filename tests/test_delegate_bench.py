"""Delegate choice bench: the question set loads and each probe is scored against its labels."""

from pathlib import Path

import pytest

from reachy_mini_conversation_app.delegate_bench import (
    Probe,
    Question,
    ToolCall,
    Expectation,
    score,
    render_report,
    guess_language,
    load_questions,
)


QUESTIONS = Path(__file__).parents[1] / "scripts" / "delegate_bench_questions.json"
SEARCH = "pollen_robotics_reachy_mini_search_tool__search_web"


def _question(expect: tuple[str, ...], **labels: object) -> Question:
    expectation = Expectation(
        expect=expect,
        accept=labels.pop("accept", ()),  # type: ignore[arg-type]
        kind=labels.pop("kind", ()),  # type: ignore[arg-type]
    )
    return Question(
        id="q",
        lang="fr",
        category="test",
        text="",
        context=(),
        expectations={"with_search": expectation, "no_search": expectation},
        **labels,  # type: ignore[arg-type]
    )


def _probe(*calls: ToolCall) -> Probe:
    return Probe("q", "with_search", 1, calls=list(calls))


def test_shipped_question_set_loads() -> None:
    """The shipped set loads, with its contexts resolved and a no-search label where search_web is expected."""
    questions = load_questions(QUESTIONS)
    assert len(questions) >= 40
    assert all("search_web" not in "|".join(q.expectations["no_search"].expect) for q in questions), (
        "search_web is not offered in the no_search condition"
    )
    assert any(q.context for q in questions)


def test_delegate_with_right_kind_passes_and_wrong_kind_fails() -> None:
    """A delegate call passes strictly only with an expected kind."""
    question = _question(("delegate",), kind=("research",))
    right = score(
        question,
        _probe(ToolCall("delegate", {"task": "Compare les offres fibre de Free et Orange", "kind": "research"})),
    )
    wrong = score(
        question,
        _probe(ToolCall("delegate", {"task": "Compare les offres fibre de Free et Orange", "kind": "question"})),
    )
    assert (right.strict, right.kind_ok, right.language_ok) == (True, True, True)
    assert (wrong.strict, wrong.lenient, wrong.kind_ok) == (False, True, False)


def test_space_tools_by_short_name_and_alternatives() -> None:
    """Space tools match their short name; an accepted alternative passes leniently only."""
    question = _question(("delegate",), accept=(("search_web",),))
    verdict = score(question, _probe(ToolCall(SEARCH, {"query": "x"})))
    assert (verdict.chosen, verdict.strict, verdict.lenient) == ("search_web", False, True)


def test_expressive_tools_are_ignored_and_extra_tools_fail() -> None:
    """A plain answer may come with an emotion, not with another tool."""
    question = _question(())
    assert score(question, _probe(ToolCall("play_emotion", {}))).strict
    assert not score(question, _probe(ToolCall("get_time", {}))).strict


def test_multi_intent_needs_every_slot() -> None:
    """Each slot is filled by one call, in any order."""
    question = _question(("set_timer", "delegate|search_web"))
    assert score(question, _probe(ToolCall(SEARCH, {}), ToolCall("set_timer", {}))).strict
    assert not score(question, _probe(ToolCall("set_timer", {}))).strict


def test_correction_needs_replaces_and_mentions() -> None:
    """A correction must replace the pending task and carry the conversation's details."""
    question = _question(("delegate",), replaces="call_1", mentions=("aspirateur", "chien"))
    full = ToolCall(
        "delegate", {"task": "Meilleur aspirateur robot pour un appartement avec un chien", "replaces": "call_1"}
    )
    vague = ToolCall("delegate", {"task": "Pour un chien plutôt"})
    assert score(question, _probe(full)).strict and score(question, _probe(full)).self_contained
    vague_verdict = score(question, _probe(vague))
    assert (vague_verdict.strict, vague_verdict.self_contained) == (False, False)


@pytest.mark.parametrize(
    ("text", "language"),
    [("Quels sont les meilleurs robots pour la maison ?", "fr"), ("What are the best robots for the home?", "en")],
)
def test_guess_language(text: str, language: str) -> None:
    """French and English tasks are told apart."""
    assert guess_language(text) == language


def test_report_lists_failures_with_arguments() -> None:
    """The report shows a failed run's actual call."""
    question = _question(("delegate",))
    report = render_report(
        [question], [score(question, _probe(ToolCall("get_time", {"timezone": "Europe/Paris"})))], "# t"
    )
    assert "get_time" in report and "Europe/Paris" in report


def test_call_markup_marks_the_probe_malformed() -> None:
    """A call spoken as text, or with markup left in its arguments, is flagged."""
    assert Probe("q", "with_search", 1, transcript="Je regarde. <call:search_web{query:x}>").malformed
    assert Probe(
        "q", "with_search", 1, calls=[ToolCall("delegate", {"kind": "research", 'x<|"|>,task': "t"})]
    ).malformed
    assert not _probe(ToolCall("delegate", {"task": "t"})).malformed
