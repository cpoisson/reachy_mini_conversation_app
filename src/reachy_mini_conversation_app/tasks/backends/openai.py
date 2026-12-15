"""One chat completion on an ``openai`` backend, asked for a short spoken answer, and its cleaning for speech."""

import re

import httpx

from reachy_mini_conversation_app.tasks.backends.config import OpenAIBackend


_UNDETERMINED_LANGUAGE = "und"
_MAX_TOKENS = 300
MAX_SENTENCES = 3
_SENTENCE_END = re.compile(r"(?<=[.!?…。！？])\s+")

ANSWER_PROMPT = (
    "You are the reasoning backend of a voice assistant. Your answer is read aloud by a speech synthesizer. "
    "Answer the task {language}. Use at most three short, plain sentences. No markdown, no lists, no headings, "
    "no links, no code, no emojis. If you cannot answer, say so in one sentence."
)


class ChatError(Exception):
    """A chat completions endpoint refused the request or answered without text."""

    def __init__(self, message: str, *, rejected: bool) -> None:
        """Describe the failure; ``rejected`` when asking again cannot help."""
        super().__init__(message)
        self.rejected = rejected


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
