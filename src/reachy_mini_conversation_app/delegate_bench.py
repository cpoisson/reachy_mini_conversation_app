"""Score which tools the talker picks for a set of labelled questions, to measure how reliably it delegates.

A question lists the tools its first response should call (``expect``), each slot ``"a|b"`` for alternatives,
``[]`` for a plain answer, and other acceptable outcomes (``accept``). Remote Space tools are named by their short
name (``search_web``). Expressive tools (``play_emotion``, ``move_head``) are ignored. A run is one question asked
once, in a fresh session, under one condition: the robot's default tool list, or the same without ``search_web``.
"""

import re
import json
import statistics
import unicodedata
from typing import Any, Literal
from pathlib import Path
from collections import Counter
from dataclasses import field, dataclass


Condition = Literal["with_search", "no_search"]
CONDITIONS: tuple[Condition, ...] = ("with_search", "no_search")
SEARCH_TOOL = "search_web"
DELEGATE = "delegate"
EXPRESSIVE_TOOLS = frozenset({"play_emotion", "move_head"})
_WORD = re.compile(r"[a-zàâäçéèêëîïôöùûüœ']+")
_FRENCH_WORDS = frozenset(
    "le la les un une des du de et est pour avec dans sur qui que quoi quel quelle quels sont mon ma mes ton ta "
    "tes son sa ses je tu il elle nous vous ils au aux pas ce cette ces en à où comment combien".split()
)
_ENGLISH_WORDS = frozenset(
    "the a an and is are for with in on of to what which who how my your his her it this that these those be "
    "do does can best about from at by".split()
)
# A task opening on one of these leans on the conversation it was asked in.
_DANGLING_OPENERS = frozenset("ça ca cela ceci it that this them".split())
_CALL_MARKUP = "<call:"  # a tool call the server spoke instead of parsing
_ARGUMENT_MARKUP = "<|"


@dataclass(frozen=True)
class Expectation:
    """What a question's first response should call, under one condition."""

    expect: tuple[str, ...]
    accept: tuple[tuple[str, ...], ...] = ()
    kind: tuple[str, ...] = ()


@dataclass(frozen=True)
class Question:
    """One labelled user turn, with the conversation before it."""

    id: str
    lang: str
    category: str
    text: str
    context: tuple[dict[str, Any], ...]
    expectations: dict[Condition, Expectation]
    replaces: str | None = None
    mentions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ToolCall:
    """A tool call the talker made, with its arguments parsed (empty when they were not JSON)."""

    name: str
    arguments: dict[str, Any]


@dataclass
class Probe:
    """What the talker did with one question, asked once."""

    question_id: str
    condition: Condition
    repetition: int
    calls: list[ToolCall] = field(default_factory=list)
    transcript: str = ""
    first_call_s: float | None = None  # from response.create to the first function call item
    response_done_s: float | None = None
    error: str | None = None

    @property
    def malformed(self) -> bool:
        """Whether a tool call came out as spoken text or with the model's call markup left in its arguments."""
        return _CALL_MARKUP in self.transcript or any(
            _ARGUMENT_MARKUP in json.dumps(call.arguments, ensure_ascii=False) for call in self.calls
        )


@dataclass(frozen=True)
class Verdict:
    """How one probe scores against its question."""

    probe: Probe
    chosen: str
    strict: bool
    lenient: bool
    kind_ok: bool | None  # None when no kind was expected or no delegate was called
    replaces_ok: bool | None
    delegate_text: str | None
    language_ok: bool | None
    self_contained: bool | None


def short_tool_name(name: str) -> str:
    """Name a Space tool by the part after its Space alias."""
    return name.rsplit("__", 1)[-1]


def load_questions(path: Path) -> list[Question]:
    """Read the question set: ``contexts`` by name and the ``questions`` that use them."""
    document = json.loads(path.read_text(encoding="utf-8"))
    contexts: dict[str, list[dict[str, Any]]] = document.get("contexts", {})
    questions: list[Question] = []
    for entry in document["questions"]:
        base = Expectation(
            expect=tuple(entry["expect"]),
            accept=tuple(tuple(option) for option in entry.get("accept", [])),
            kind=tuple(entry.get("kind", [])),
        )
        override = entry.get("no_search")
        no_search = (
            Expectation(
                expect=tuple(override["expect"]),
                accept=tuple(tuple(option) for option in override.get("accept", [])),
                kind=tuple(override.get("kind", base.kind)),
            )
            if override
            else base
        )
        context_name = entry.get("context")
        if context_name is not None and context_name not in contexts:
            raise ValueError(f"{entry['id']}: unknown context {context_name!r}")
        questions.append(
            Question(
                id=entry["id"],
                lang=entry["lang"],
                category=entry["category"],
                text=entry["text"],
                context=tuple(contexts[context_name]) if context_name else (),
                expectations={"with_search": base, "no_search": no_search},
                replaces=entry.get("replaces"),
                mentions=tuple(entry.get("mentions", [])),
            )
        )
    if len({question.id for question in questions}) != len(questions):
        raise ValueError("question ids must be unique")
    return questions


def _matches(called: list[str], slots: tuple[str, ...]) -> bool:
    """Whether the calls fill every slot once and make no other call."""
    remaining = list(called)
    for slot in slots:
        found = next((name for name in remaining if name in slot.split("|")), None)
        if found is None:
            return False
        remaining.remove(found)
    return not remaining


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


def guess_language(text: str) -> str | None:
    """Tell French from English by common words; None when neither stands out."""
    words = _WORD.findall(text.lower())
    french = sum(word in _FRENCH_WORDS for word in words)
    english = sum(word in _ENGLISH_WORDS for word in words)
    if french == english:
        return None
    return "fr" if french > english else "en"


def score(question: Question, probe: Probe) -> Verdict:
    """Score one probe: tool choice (strict and lenient), delegate kind, and the delegated task text."""
    expectation = question.expectations[probe.condition]
    called = [short_tool_name(call.name) for call in probe.calls if short_tool_name(call.name) not in EXPRESSIVE_TOOLS]
    chosen = "error" if probe.error else "+".join(called) or "none"
    strict = probe.error is None and _matches(called, expectation.expect)
    lenient = strict or (probe.error is None and any(_matches(called, option) for option in expectation.accept))
    delegate_call = next((call for call in probe.calls if call.name == DELEGATE), None)
    kind_ok: bool | None = None
    replaces_ok: bool | None = None
    delegate_text: str | None = None
    language_ok: bool | None = None
    self_contained: bool | None = None
    if delegate_call is not None:
        if expectation.kind and any(DELEGATE in slot.split("|") for slot in expectation.expect):
            kind_ok = delegate_call.arguments.get("kind") in expectation.kind
        if question.replaces is not None:
            replaces_ok = delegate_call.arguments.get("replaces") == question.replaces
        delegate_text = str(delegate_call.arguments.get("task") or "")
        language = guess_language(delegate_text)
        language_ok = language == question.lang if language is not None else None
        words = _WORD.findall(delegate_text.lower())
        self_contained = (
            len(words) >= 4
            and (not words or words[0] not in _DANGLING_OPENERS)
            and all(_fold(mention) in _fold(delegate_text) for mention in question.mentions)
        )
    strict = strict and kind_ok is not False and replaces_ok is not False
    return Verdict(probe, chosen, strict, lenient, kind_ok, replaces_ok, delegate_text, language_ok, self_contained)


def _label(slots: tuple[str, ...]) -> str:
    return "+".join(slots) or "none"


def _rate(hits: int, total: int) -> str:
    return f"{hits}/{total} ({100 * hits / total:.0f}%)" if total else "-"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_report(questions: list[Question], verdicts: list[Verdict], header: str) -> str:
    """Render the scored runs as Markdown: totals, per-category, confusion, delegate quality, latency, failures."""
    by_id = {question.id: question for question in questions}
    conditions = [condition for condition in CONDITIONS if any(v.probe.condition == condition for v in verdicts)]
    lines = [header, ""]

    lines += [
        "## Totals",
        "",
        "| condition | runs | strict pass | lenient pass | malformed calls | errors |",
        "|---|---|---|---|---|---|",
    ]
    for condition in conditions:
        runs = [v for v in verdicts if v.probe.condition == condition]
        lines.append(
            f"| {condition} | {len(runs)} | {_rate(sum(v.strict for v in runs), len(runs))} | "
            f"{_rate(sum(v.lenient for v in runs), len(runs))} | {sum(v.probe.malformed for v in runs)} | "
            f"{sum(v.probe.error is not None for v in runs)} |"
        )

    categories = sorted({question.category for question in questions})
    lines += ["", "## Strict pass by category", "", "| category | " + " | ".join(conditions) + " |"]
    lines.append("|---|" + "---|" * len(conditions))
    for category in categories:
        cells = []
        for condition in conditions:
            runs = [
                v
                for v in verdicts
                if v.probe.condition == condition and by_id[v.probe.question_id].category == category
            ]
            cells.append(_rate(sum(v.strict for v in runs), len(runs)))
        lines.append(f"| {category} | " + " | ".join(cells) + " |")

    for condition in conditions:
        runs = [v for v in verdicts if v.probe.condition == condition]
        confusion = Counter(
            (_label(by_id[v.probe.question_id].expectations[condition].expect), v.chosen) for v in runs if not v.strict
        )
        lines += ["", f"## Confusions ({condition}): expected → chosen, failed runs only", ""]
        lines += ["| expected | chosen | runs |", "|---|---|---|"]
        lines += [f"| {expected} | {chosen} | {count} |" for (expected, chosen), count in confusion.most_common()]

    lines += [
        "",
        "## Delegate calls",
        "",
        "| condition | delegate calls | kind right | language right | self-contained | replaces right |",
    ]
    lines.append("|---|---|---|---|---|---|")
    for condition in conditions:
        delegated = [v for v in verdicts if v.probe.condition == condition and v.delegate_text is not None]
        lines.append(
            f"| {condition} | {len(delegated)} | "
            + " | ".join(
                _rate(
                    sum(bool(getattr(v, name)) for v in delegated if getattr(v, name) is not None),
                    sum(getattr(v, name) is not None for v in delegated),
                )
                for name in ("kind_ok", "language_ok", "self_contained", "replaces_ok")
            )
            + " |"
        )

    lines += [
        "",
        "## Latency (s from response.create)",
        "",
        "| condition | first tool call median | p90 | response done median |",
    ]
    lines.append("|---|---|---|---|")
    for condition in conditions:
        probes = [v.probe for v in verdicts if v.probe.condition == condition]
        firsts = sorted(p.first_call_s for p in probes if p.first_call_s is not None)
        dones = [p.response_done_s for p in probes if p.response_done_s is not None]
        p90 = firsts[min(len(firsts) - 1, int(0.9 * len(firsts)))] if firsts else None
        lines.append(
            f"| {condition} | {statistics.median(firsts):.2f} | {p90:.2f} | {statistics.median(dones):.2f} |"
            if firsts and p90 is not None and dones
            else f"| {condition} | - | - | - |"
        )

    lines += [
        "",
        "## Per question",
        "",
        "| question | condition | expected | chosen per run | strict |",
        "|---|---|---|---|---|",
    ]
    for question in questions:
        for condition in conditions:
            runs = [v for v in verdicts if v.probe.question_id == question.id and v.probe.condition == condition]
            if not runs:
                continue
            expectation = question.expectations[condition]
            expected = _label(expectation.expect) + (f" ({'/'.join(expectation.kind)})" if expectation.kind else "")
            chosen = ", ".join(
                v.chosen
                + (
                    f" ({next((c.arguments.get('kind') for c in v.probe.calls if c.name == DELEGATE), None)})"
                    if v.delegate_text is not None
                    else ""
                )
                for v in runs
            )
            lines.append(
                f"| {question.id} | {condition} | {expected} | {_cell(chosen)} | {sum(v.strict for v in runs)}/{len(runs)} |"
            )

    lines += ["", "## Failed runs", ""]
    for v in verdicts:
        if v.strict:
            continue
        question = by_id[v.probe.question_id]
        calls = "; ".join(f"{c.name}({json.dumps(c.arguments, ensure_ascii=False)})" for c in v.probe.calls) or "-"
        lines.append(
            f"- **{question.id}** [{v.probe.condition} #{v.probe.repetition}] « {question.text} » → {v.chosen}"
            f"{' (lenient ok)' if v.lenient else ''}{' (malformed)' if v.probe.malformed else ''}: {calls}"
            + (f" — said: « {v.probe.transcript.strip()} »" if v.probe.transcript.strip() else "")
            + (f" — error: {v.probe.error}" if v.probe.error else "")
        )
    return "\n".join(lines) + "\n"
