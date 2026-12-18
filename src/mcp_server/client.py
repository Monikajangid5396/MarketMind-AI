"""Official MCP client wrapper for MarketMind AI (compatible with mcp 2.x SDK)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import anyio
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client
from mcp.shared.memory import create_client_server_memory_streams

from src.mcp_server.server import mcp as local_mcp_server


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _extract_call_tool_result(result: Any, tool_name: str) -> Dict[str, Any]:
    """Extract dict payload from an mcp 2.x CallToolResult (with v1 attribute fallback)."""
    is_err = getattr(result, "is_error", getattr(result, "isError", False))
    if is_err:
        texts = [getattr(c, "text", str(c)) for c in (result.content or [])]
        raise RuntimeError(" | ".join(texts) or f"MCP tool '{tool_name}' failed.")

    structured = getattr(
        result, "structured_content", getattr(result, "structuredContent", None)
    )
    if structured is not None:
        return dict(structured)

    for item in result.content or []:
        text_val = getattr(item, "text", None)
        if text_val:
            try:
                return json.loads(text_val)
            except json.JSONDecodeError:
                return {"raw_text": text_val}
    return {}


async def list_mcp_tools_async(use_stdio: bool = True, timeout_sec: float = 12.0) -> List[Dict[str, str]]:
    """Connect to the MarketMind MCP server and list registered tools."""
    if use_stdio:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-u", "-m", "src.mcp_server.server"],
            cwd=str(PROJECT_ROOT),
            env=get_default_environment()
            | {
                "PYTHONPATH": str(PROJECT_ROOT),
                "PYTHONUNBUFFERED": "1",
            },
        )
        with anyio.fail_after(timeout_sec):
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    response = await session.list_tools()
                    return [
                        {"name": t.name, "description": t.description or ""}
                        for t in response.tools
                    ]

    with anyio.fail_after(timeout_sec):
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            c_read, c_write = client_streams
            s_read, s_write = server_streams
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    local_mcp_server._lowlevel_server.run,
                    s_read,
                    s_write,
                    local_mcp_server._lowlevel_server.create_initialization_options(),
                )
                async with ClientSession(c_read, c_write) as session:
                    await session.initialize()
                    response = await session.list_tools()
                    out = [
                        {"name": t.name, "description": t.description or ""}
                        for t in response.tools
                    ]
                tg.cancel_scope.cancel()
            return out


async def call_mcp_tool_async(
    tool_name: str,
    arguments: Dict[str, Any],
    use_stdio: bool = True,
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    """Invoke a named tool on the MarketMind MCP server via ClientSession."""
    if use_stdio:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-u", "-m", "src.mcp_server.server"],
            cwd=str(PROJECT_ROOT),
            env=get_default_environment()
            | {
                "PYTHONPATH": str(PROJECT_ROOT),
                "PYTHONUNBUFFERED": "1",
            },
        )
        with anyio.fail_after(timeout_sec):
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments=arguments)
                    return _extract_call_tool_result(result, tool_name)

    with anyio.fail_after(timeout_sec):
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            c_read, c_write = client_streams
            s_read, s_write = server_streams
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    local_mcp_server._lowlevel_server.run,
                    s_read,
                    s_write,
                    local_mcp_server._lowlevel_server.create_initialization_options(),
                )
                async with ClientSession(c_read, c_write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments=arguments)
                    payload = _extract_call_tool_result(result, tool_name)
                tg.cancel_scope.cancel()
            return payload


def list_mcp_tools(use_stdio: bool = True) -> List[Dict[str, str]]:
    """Synchronous wrapper for listing MarketMind MCP server tools."""
    return anyio.run(list_mcp_tools_async, use_stdio)


def call_mcp_tool(
    tool_name: str, arguments: Dict[str, Any], use_stdio: bool = True
) -> Dict[str, Any]:
    """Synchronous wrapper for invoking a MarketMind MCP server tool."""
    return anyio.run(call_mcp_tool_async, tool_name, arguments, use_stdio)
