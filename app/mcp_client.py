"""Async MCP client that connects to the standalone FastMCP Postgres server."""

from __future__ import annotations

import json
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from app.config import get_settings


def _extract_tool_payload(result: Any) -> dict[str, Any]:
    """Parse structured or text JSON content returned by an MCP tool call."""
    if getattr(result, "structuredContent", None):
        sc = result.structuredContent
        if isinstance(sc, dict):
            return sc
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
                return {"result": parsed}
            except json.JSONDecodeError:
                return {"text": text}
    return {"raw": str(result)}


async def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Invoke a tool on the configured FastMCP server over Streamable HTTP."""
    settings = get_settings()
    async with streamablehttp_client(settings.mcp_server_url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            return _extract_tool_payload(result)


async def list_mcp_tools() -> list[str]:
    """Return available tool names exposed by the MCP server."""
    settings = get_settings()
    async with streamablehttp_client(settings.mcp_server_url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            response = await session.list_tools()
            return [t.name for t in response.tools]
