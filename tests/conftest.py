"""Shared fixtures: the synthetic dataset, an in-process risk client, and a scripted LLM.

The scripted model returns queued objects (or callables of the prompt) so graph tests can
drive PASS, revision, and fail-safe paths without Ollama. Validators still run.
"""

from __future__ import annotations

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from gridagent import data
from gridagent import risk_server


@pytest.fixture(scope="session")
def synth_ds() -> pd.DataFrame:
    return data.synthetic_dataset()


class InProcessRiskClient:
    """Calls the MCP tool functions directly (the stdio transport is covered in test_mcp.py)."""

    def __init__(self, ds: pd.DataFrame):
        self.ds = ds
        self.calls: list[tuple[str, dict]] = []

    def list_tools(self):
        return [{"type": "function", "function": {"name": n, "description": "", "parameters": {"type": "object"}}}
                for n in ("historical_var", "monte_carlo_var", "spread_window_summary")]

    def call(self, name, args):
        self.calls.append((name, args))
        risk_server._dataset.cache_clear()
        orig = risk_server.data.load_dataset
        risk_server.data.load_dataset = lambda **kw: self.ds
        try:
            return getattr(risk_server, name)(**args)
        finally:
            risk_server.data.load_dataset = orig
            risk_server._dataset.cache_clear()


class ScriptedLLM:
    """Deterministic stand-in for the Ollama model, used only by tests.

    ``script`` maps schema name -> list of objects (or callables(user_text) -> object) returned in order.
    The node's validator still runs, exactly as with the real model.
    """

    model_name = "scripted-test-llm"

    def __init__(self, script: dict[str, list], tool_args=None):
        self.script = {k: list(v) for k, v in script.items()}
        self.tool_args = tool_args
        self.seen: list[str] = []

    def structured(self, schema, system, user, retries=2, validate=None):
        from gridagent.llm import LLMOutputError

        self.seen.append(schema.__name__)
        queue = self.script.get(schema.__name__, [])
        last = None
        for _ in range(retries + 1):
            if not queue:
                break
            item = queue.pop(0)
            obj = item(user) if callable(item) else schema.model_validate(item)
            try:
                if validate:
                    validate(obj)
                return obj
            except ValueError as exc:
                last = exc
        raise LLMOutputError(f"{schema.__name__}: scripted outputs exhausted ({last})")

    def tool_call(self, tools, system, user):
        calls = [] if self.tool_args is None else [{"name": "historical_var", "args": self.tool_args, "id": "t1"}]
        return AIMessage(content="I need the VaR before judging.", tool_calls=calls)


@pytest.fixture
def risk_client(synth_ds):
    return InProcessRiskClient(synth_ds)
