"""Synchronous MCP client for the Quantitative Risk Tool (spawns the stdio server)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
from typing import Any

from mcp import Client, StdioServerParameters

from . import config


class RiskToolError(RuntimeError):
    pass


def _params() -> StdioServerParameters:
    env = dict(os.environ)
    env.setdefault("GRIDAGENT_DATA_DIR", str(config.DATA_DIR))
    return StdioServerParameters(command=sys.executable, args=["-m", "gridagent.risk_server"], env=env)


def _run(coro):
    """Run a coroutine from sync code, even when an event loop is already running (Jupyter)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


def _payload(result) -> dict[str, Any]:
    if getattr(result, "isError", False) or getattr(result, "is_error", False):
        text = " ".join(getattr(c, "text", "") for c in result.content)
        raise RiskToolError(text or "MCP tool returned an error")
    structured = getattr(result, "structuredContent", None) or getattr(result, "structured_content", None)
    if structured:
        # Non-object return types are wrapped as {"result": ...}
        return structured.get("result", structured) if set(structured) == {"result"} else structured
    for c in result.content:
        if getattr(c, "text", None):
            return json.loads(c.text)
    raise RiskToolError("Empty MCP tool result")


class RiskToolClient:
    """Each call starts the MCP server over stdio, performs the request, and shuts it down."""

    def __init__(self, timeout_s: float = 120.0):
        self.timeout_s = timeout_s

    async def _list(self):
        async with Client(_params(), read_timeout_seconds=self.timeout_s) as c:
            return (await c.list_tools()).tools

    async def _call(self, name: str, args: dict):
        async with Client(_params(), read_timeout_seconds=self.timeout_s) as c:
            return await c.call_tool(name, args)

    def list_tools(self) -> list[dict[str, Any]]:
        """Tool specs in OpenAI/Ollama function-calling format, discovered over MCP."""
        tools = _run(self._list())
        out = []
        for t in tools:
            schema = getattr(t, "inputSchema", None) or getattr(t, "input_schema", None) or {}
            out.append({
                "type": "function",
                "function": {"name": t.name, "description": t.description or "", "parameters": schema},
            })
        return out

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return _payload(_run(self._call(name, args)))
