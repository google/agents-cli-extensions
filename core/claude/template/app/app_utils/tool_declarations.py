# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Extract tool declarations from `ClaudeAgentOptions` for telemetry consumers."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NotRequired, TypedDict

import anyio
from claude_agent_sdk import ClaudeAgentOptions
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams


class ToolDeclaration(TypedDict):
    """A tool the model can call, as telemetry lists it.

    Only a tool of an in-process MCP server has a description and parameters.
    """

    name: str
    description: NotRequired[str]
    # The JSON Schema of the tool's arguments.
    parameters: NotRequired[dict[str, Any]]


# Per server instance and server name: its tools, and when a failed listing is
# tried again (None for a listing that worked).
_server_tools: weakref.WeakKeyDictionary[
    Any, dict[str, tuple[tuple[ToolDeclaration, ...], float | None]]
] = weakref.WeakKeyDictionary()
_server_tools_lock = threading.Lock()
_FAILURE_CACHE_TTL_SECONDS = 60.0
# The listing runs on the server's event loop thread, so a server that never
# answers would stop every request.
_LIST_TIMEOUT_SECONDS = 5.0

# Built-in Claude Code CLI sub-agents and the fallback sub-agent label have no
# entry in `options.agents` and inherit the main agent's toolset.
_INHERITING_SUBAGENTS = frozenset(
    {"general-purpose", "Explore", "Plan", "statusline-setup", "subagent"}
)


def _is_mcp_tool_name(name: str) -> bool:
    parts = name.split("__")
    return len(parts) == 3 and parts[0] == "mcp" and all(parts[1:])


def _is_plain_tool_name(name: str) -> bool:
    return bool(name) and "*" not in name and "(" not in name


def list_tool_declarations(options: ClaudeAgentOptions) -> list[ToolDeclaration]:
    """Lists the main agent's in-process, built-in and allowed MCP tools.

    In-process SDK MCP servers are queried once per server instance and cached.
    External MCP tools are included by name when explicitly listed in
    `allowed_tools` as `mcp__<server>__<tool>` without wildcards or argument
    filters. Non-MCP names from `allowed_tools` are added unless `options.tools`
    is a list, which then names every built-in tool. Tools in
    `options.disallowed_tools` are excluded.
    """
    disallowed = set(options.disallowed_tools or ())
    declarations: list[ToolDeclaration] = []
    seen: set[str] = set()

    def _add(tool: ToolDeclaration) -> None:
        name = tool["name"]
        if not name or name in disallowed or name in seen:
            return
        seen.add(name)
        declarations.append(tool)

    servers = options.mcp_servers if isinstance(options.mcp_servers, dict) else {}
    for server_name, config in servers.items():
        if not isinstance(config, dict) or config.get("type") != "sdk":
            continue
        for tool in _cached_server_tools(server_name, config.get("instance")):
            _add(tool)

    if isinstance(options.tools, list):
        for name in options.tools:
            _add({"name": name})

    for name in options.allowed_tools or ():
        if not _is_plain_tool_name(name):
            continue
        if _is_mcp_tool_name(name):
            _add({"name": name})
        # Without a list, `tools` is None or the preset: the built-in tools are on.
        elif not name.startswith("mcp__") and not isinstance(options.tools, list):
            _add({"name": name})

    return declarations


def subagent_tool_declarations(
    options: ClaudeAgentOptions,
    subagent_name: str,
    main_tools: Sequence[ToolDeclaration],
) -> list[ToolDeclaration]:
    """Lists the tools of the sub-agent `subagent_name`.

    - A sub-agent of `options.agents` with its own `tools`: those tools, with the
      declaration from `main_tools` where the main agent has the tool too.
    - A sub-agent of `options.agents` without `tools`, or a sub-agent of the
      CLI: `main_tools`.
    - Any other name: no tools.

    Tools in `options.disallowed_tools` and in the sub-agent's `disallowedTools`
    are excluded.
    """
    definition = (options.agents or {}).get(subagent_name)
    if definition is None and subagent_name not in _INHERITING_SUBAGENTS:
        return []
    disallowed = set(options.disallowed_tools or ())
    if definition is not None:
        disallowed |= set(definition.disallowedTools or ())
    if definition is None or definition.tools is None:
        tools = list(main_tools)
    else:
        by_name = {tool["name"]: tool for tool in main_tools}
        tools = [
            by_name.get(name, ToolDeclaration(name=name))
            for name in definition.tools
            if name
        ]
    return [tool for tool in tools if tool["name"] not in disallowed]


def _cached_server_tools(server_name: str, server: Any) -> tuple[ToolDeclaration, ...]:
    if server is None:
        return ()
    now = time.monotonic()
    try:
        with _server_tools_lock:
            entry = _server_tools.get(server, {}).get(server_name)
    except TypeError:  # the server can't be weakly referenced
        entry = None
    if entry is not None:
        cached, retry_at = entry
        if retry_at is None or now < retry_at:
            return cached
    expires_at: float | None = None
    try:
        # Run in a dedicated thread because callers execute inside an active event loop.
        with ThreadPoolExecutor(max_workers=1) as pool:
            tools = tuple(
                pool.submit(_run_list_server_tools, server_name, server).result()
            )
    except Exception as err:  # telemetry must never stop the agent
        logging.warning(
            "Could not list tools for MCP server %s: %s",
            server_name,
            str(err) or type(err).__name__,
        )
        tools, expires_at = (), now + _FAILURE_CACHE_TTL_SECONDS
    with contextlib.suppress(TypeError), _server_tools_lock:
        _server_tools.setdefault(server, {})[server_name] = (tools, expires_at)
    return tools


def _run_list_server_tools(server_name: str, server: Any) -> list[ToolDeclaration]:
    return anyio.run(_list_server_tools, server_name, server)


async def _list_server_tools(server_name: str, server: Any) -> list[ToolDeclaration]:
    listed: Any = None
    with anyio.fail_after(_LIST_TIMEOUT_SECONDS):
        async with create_client_server_memory_streams() as (client, served):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(
                    server.run, *served, server.create_initialization_options()
                )
                async with ClientSession(*client) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                tasks.cancel_scope.cancel()
    if listed is None:
        return []
    declarations: list[ToolDeclaration] = []
    for tool in listed.tools:
        entry: ToolDeclaration = {"name": f"mcp__{server_name}__{tool.name}"}
        if tool.description:
            entry["description"] = tool.description
        schema = tool.model_dump(by_alias=True).get("inputSchema")
        if schema is not None:
            entry["parameters"] = schema
        declarations.append(entry)
    return declarations
