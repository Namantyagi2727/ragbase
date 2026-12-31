"""llm/ollama.py — Direct local Ollama backend (fully offline)."""

from __future__ import annotations

import time
from typing import Any

import httpx

import config
from llm.base import (
    LLMResponseError,
    LLMResult,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
)


def _seconds(nanoseconds: int | None) -> float | None:
    return None if nanoseconds is None else nanoseconds / 1e9


def _error_text(resp: httpx.Response) -> str:
    """What the server says went wrong, or the start of a reply that isn't in Ollama's format."""
    try:
        text = resp.json()["error"]
    except (ValueError, KeyError, TypeError):
        text = resp.text
    return str(text)[:300]


class OllamaChatModel:
    backend = "ollama"

    def __init__(
        self,
        model: str = config.OLLAMA_MODEL,
        base_url: str = config.OLLAMA_BASE_URL,
        temperature: float = config.LLM_TEMPERATURE,
        num_ctx: int = config.LLM_NUM_CTX,
        timeout_s: float = config.LLM_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
        request: dict[str, Any] | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout_s = timeout_s
        self.seed = seed  # passed to Ollama when set (reproducible sampling for evaluations)
        self.options = dict(options or {})   # more model options, e.g. num_predict or top_p
        self.request = dict(request or {})   # more request fields, e.g. think or truncate
        self._transport = transport

    def _effective_timeout(self, timeout_s: float | None) -> float:
        """A caller's limit (e.g. the agent's remaining budget) can shorten, never extend, the configured timeout."""
        return min(timeout_s, self.timeout_s) if timeout_s else self.timeout_s

    def complete(
        self,
        messages: list[Message],
        *,
        json_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        timeout_s: float | None = None,
    ) -> LLMResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            **self.request,
            "options": {
                **self.options,
                "temperature": self.temperature if temperature is None else temperature,
                "num_ctx": self.num_ctx,
            },
        }
        if self.seed is not None:
            payload["options"]["seed"] = self.seed
        if json_schema is not None:
            # Ollama constrains decoding to the schema (structured outputs).
            payload["format"] = json_schema

        start = time.perf_counter()
        try:
            with httpx.Client(
                timeout=self._effective_timeout(timeout_s), transport=self._transport
            ) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.TimeoutException as e:
            raise LLMTimeoutError(
                f"Ollama did not respond within {self._effective_timeout(timeout_s):.0f}s"
            ) from e
        except httpx.TransportError as e:
            raise LLMUnavailableError(
                f"Cannot reach Ollama at {self.base_url} — is `ollama serve` running?"
            ) from e
        latency = time.perf_counter() - start

        if resp.status_code >= 400:
            message = (f"Ollama model '{self.model}' not found — run `ollama pull {self.model}`"
                       if resp.status_code == 404 else f"Ollama returned HTTP {resp.status_code}")
            raise LLMResponseError(message, http_status=resp.status_code, detail=_error_text(resp))

        try:
            data = resp.json()
            text = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as e:
            raise LLMResponseError("Malformed response from Ollama") from e

        return LLMResult(
            text=text,
            model=self.model,
            backend=self.backend,
            latency_s=latency,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            metadata={
                "inference_mode": "local_direct",
                "structured_output": "native" if json_schema is not None else None,
            },
            load_s=_seconds(data.get("load_duration")),
            prompt_s=_seconds(data.get("prompt_eval_duration")),
            answer_s=_seconds(data.get("eval_duration")),
            cached_prompt_tokens=data.get("prompt_eval_cached_count"),
            stop_reason=data.get("done_reason"),
            thinking=bool(data["message"].get("thinking")),
        )
