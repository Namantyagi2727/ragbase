"""
evals/meter.py — Measures what an answer costs: search time, model time and prompt size.

The runner wraps the retriever and the model in these two classes, so every
approach, including the agent, is measured in the same way without changing it.
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional

from langchain_core.retrievers import BaseRetriever

from llm import ChatModel, LLMError, LLMResult, LLMTimeoutError, Message
from llm.structured import clean_text

# A piece is up to six letters of a word (three if they are capitals), one digit,
# one symbol, a line break or a run of spaces.
_PIECE_RE = re.compile(r"[A-Z]?[a-z]{1,6}|[A-Z]{1,3}|[ \t]{2,}|[^A-Za-z\s]|\n")
_PROMPT_OVERHEAD = 64      # what a chat template adds around the messages
MAX_FAILED_IN_A_ROW = 3    # answers that fail twice although the server works. Then something else is wrong
_THINKING_RE = re.compile(r"</?think|<\|?channel", re.I)


def estimate_tokens(messages: list[Message]) -> int:
    """Tokens in a prompt, guessed high on purpose.

    No tokenizer is installed for the models under test, so this counts pieces that are smaller
    than most real tokens: common words are one token whatever their length, and digits are often
    grouped. Characters outside ASCII count once per byte, which no tokenizer exceeds. On the 126
    single-search prompts saved in October 2026 it is 1.3 to 1.4 times the count llama3.2 reported.
    A prompt that only just fits can therefore be called too long, but not the other way round.
    """
    text = "\n".join(m["content"] for m in messages)
    return _PROMPT_OVERHEAD + len(_PIECE_RE.findall(text)) + len(text.encode()) - len(text)


def has_thinking(answer: str) -> bool:
    return bool(_THINKING_RE.search(answer))


def timed_out(calls: list[dict]) -> bool:
    return any(c.get("error") == LLMTimeoutError.__name__ for c in calls)


def server_failure(calls: list[dict]) -> Optional[dict]:
    """The first call that failed because of the server: a lost connection, an HTTP error or a reply that
    isn't in its format, but not a timeout."""
    return next((c for c in calls if c.get("error") not in (None, LLMTimeoutError.__name__)), None)


def failure_kind(rec: dict) -> Optional[str]:
    """Why an answer failed, so that a fault of ours or the server's never looks like the model's. None if it didn't."""
    error = str(rec.get("error") or "")
    if rec.get("status") == "does_not_fit":
        return None
    if error.startswith("ProgramError"):
        return "our own fault"
    if rec.get("server_failed"):
        return "server"
    if error.startswith(PromptTooLongError.__name__):
        return "prompt too long"
    if not error:                                # a model can also reply with nothing at all
        return None if (rec.get("answer") or "").strip() else "broken reply"
    if rec.get("status") == "timeout" or LLMTimeoutError.__name__ in error:
        return "timeout"
    return "broken reply" if "invalid structured output" in error or "the answer was empty" in error else "other"


class PromptTooLongError(RuntimeError):
    """A prompt leaves too little room for its answer. Not an LLMError, so no approach can absorb it."""


class TimedRetriever(BaseRetriever):
    """Passes searches to `inner`, adds up the time they take and keeps the last error."""

    inner: Any
    seconds: float = 0.0
    searches: int = 0
    error: Any = None

    def sources(self) -> list[str]:
        return self.inner.sources()

    def search(self, query: str, k: Optional[int] = None, sources=None) -> list:
        start = time.perf_counter()
        self.searches += 1
        try:
            return self.inner.search(query, k=k, sources=sources)
        except Exception as e:
            self.error = e
            raise
        finally:
            self.seconds += time.perf_counter() - start

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list:
        return self.search(query)


def _may_be_cut(call: dict, window: int) -> bool:
    """Whether the server may have dropped part of this prompt.

    Ollama can shorten a prompt without saying so. The signs are a window with no room left, or
    far fewer tokens read than were sent. If the server gives no count, only the estimate is left.
    """
    read = call["prompt_tokens"]
    if not read:
        return call["estimated_tokens"] > window
    if read + (call["completion_tokens"] or 0) >= window:
        return True
    return read + (call["cached_prompt_tokens"] or 0) < call["estimated_tokens"] / 2


class MeteredModel:
    """Passes calls to `model` and keeps one entry per call in `calls`.

    first_line: put at the very start of every prompt. Servers reuse the part of a prompt that
        matches the one before, so a different first line stops one answer from speeding up the next.
    answer_room: when given, a prompt that leaves fewer tokens than this in the window is not sent.
    """

    def __init__(self, model: ChatModel, window: int, first_line: str = "", answer_room: Optional[int] = None):
        self.backend, self.model = model.backend, model.model
        self._inner = model
        self.window = window
        self.first_line = first_line
        self.answer_room = answer_room
        self.calls: list[dict] = []

    @property
    def seconds(self) -> float:
        return sum(c["time_s"] for c in self.calls)

    def _with_first_line(self, messages: list[Message]) -> list[Message]:
        if not self.first_line:
            return messages
        first = messages[0]
        return [{**first, "content": f"{self.first_line}\n\n{first['content']}"}, *messages[1:]]

    def estimate(self, messages: list[Message]) -> int:
        """Tokens in the prompt as it would be sent."""
        return estimate_tokens(self._with_first_line(messages))

    def complete(self, messages: list[Message], *, json_schema: Optional[dict[str, Any]] = None,
                 temperature: Optional[float] = None, timeout_s: Optional[float] = None) -> LLMResult:
        messages = self._with_first_line(messages)
        estimate = estimate_tokens(messages)
        if self.answer_room is not None and estimate + self.answer_room > self.window:
            raise PromptTooLongError(
                f"a prompt of about {estimate:,} tokens leaves less than {self.answer_room:,} tokens for the answer in a "
                f"window of {self.window:,}. It was not sent. Use a larger --num-ctx or fewer --passages.")
        call: dict[str, Any] = {"estimated_tokens": estimate}
        start = time.perf_counter()
        try:
            result = self._inner.complete(messages, json_schema=json_schema, temperature=temperature,
                                          timeout_s=timeout_s)
        except LLMError as e:
            call["error"] = type(e).__name__
            if getattr(e, "http_status", None):
                call.update(http_status=e.http_status, server_said=e.detail)
            raise
        finally:
            call["time_s"] = round(time.perf_counter() - start, 3)
            self.calls.append(call)
        result.text = clean_text(result.text)
        for name in ("prompt_tokens", "cached_prompt_tokens", "completion_tokens", "load_s", "prompt_s", "answer_s",
                     "stop_reason", "thinking"):
            value = getattr(result, name)
            call[name] = round(value, 3) if isinstance(value, float) else value
        call["prompt_may_be_cut"] = _may_be_cut(call, self.window)
        return result
