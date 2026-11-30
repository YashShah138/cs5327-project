"""Open-source LLM access via a local Ollama server (default model: qwen2.5:7b).

Ollama is required; there is no mock fallback. ``check_ollama`` fails fast with setup
instructions if the server or model is missing.
"""

from __future__ import annotations

import json
import logging
from typing import Any, TypeVar

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from . import config

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    pass


class LLMOutputError(RuntimeError):
    pass


def check_ollama(model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST) -> None:
    try:
        tags = httpx.get(f"{host}/api/tags", timeout=5).json()
    except Exception as exc:
        raise LLMUnavailable(
            f"Ollama is not reachable at {host} ({exc}). Install and start it:\n"
            "  brew install ollama && brew services start ollama\n"
            f"  ollama pull {model}"
        ) from exc
    names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        raise LLMUnavailable(f"Model {model!r} not found in Ollama. Run: ollama pull {model}")


def get_chat_model(temperature: float = 0.0, **kw: Any) -> ChatOllama:
    return ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_HOST,
        temperature=temperature,
        seed=config.LLM_SEED,
        num_ctx=config.LLM_NUM_CTX,
        **kw,
    )


class LLM:
    """Thin wrapper the nodes use. Tests can substitute any object with the same methods."""

    def __init__(self, chat: ChatOllama | None = None):
        self.chat = chat or get_chat_model()
        self.model_name = getattr(self.chat, "model", "unknown")

    def structured(
        self,
        schema: type[T],
        system: str,
        user: str,
        retries: int = 2,
        validate=None,
    ) -> T:
        """Schema-constrained generation (Ollama JSON-schema mode) + pydantic validation.

        ``validate(obj)`` may raise ValueError with a message; the error is fed back to the
        model and the call retried. After ``retries`` failures the error propagates loudly.
        """
        runnable = self.chat.with_structured_output(schema, method="json_schema")
        messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(user)]
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                obj = runnable.invoke(messages)
                if obj is None:
                    raise ValueError("model returned no parseable JSON")
                if validate:
                    validate(obj)
                return obj
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last = exc
                log.warning("%s attempt %d rejected: %s", schema.__name__, attempt + 1, exc)
                messages = messages[:2] + [
                    HumanMessage(f"Your previous answer was invalid: {exc}. Return corrected JSON only.")
                ]
        raise LLMOutputError(f"{schema.__name__}: no valid output after {retries + 1} attempts: {last}")

    def tool_call(self, tools: list[dict], system: str, user: str) -> AIMessage:
        """One ReAct 'act' step with native tool calling; returns the AI message (may hold tool_calls)."""
        return self.chat.bind_tools(tools).invoke([SystemMessage(system), HumanMessage(user)])
