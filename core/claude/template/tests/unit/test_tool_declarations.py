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

"""The tools telemetry lists for an agent and its sub-agents."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from claude_agent_sdk import (
    AgentDefinition,
    ClaudeAgentOptions,
    create_sdk_mcp_server,
    tool,
)

from app.app_utils import tool_declarations
from app.app_utils.tool_declarations import (
    ToolDeclaration,
    list_tool_declarations,
    subagent_tool_declarations,
)

_WEATHER = "mcp__weather__get_weather"
_MAIN_TOOLS: list[ToolDeclaration] = [
    {"name": _WEATHER, "description": "Get weather."},
    {"name": "Read"},
]


@tool("get_weather", "Get weather.", {"city": str})
async def _get_weather(args: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": "sunny"}]}


def _weather_server() -> Any:
    return create_sdk_mcp_server(name="weather", tools=[_get_weather])


def _names(tools: list[ToolDeclaration]) -> list[str]:
    return [declared["name"] for declared in tools]


class _NoWeakReference:
    __slots__ = ()


class _SlottedServer:
    """A working server that can't be weakly referenced."""

    __slots__ = ("_server",)

    def __init__(self) -> None:
        self._server = _weather_server()["instance"]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._server, name)


class _HungServer:
    async def run(self, *_streams: Any) -> None:
        await anyio.sleep_forever()

    def create_initialization_options(self) -> None:
        return None


def test_an_in_process_tool_has_its_description_and_schema():
    options = ClaudeAgentOptions(mcp_servers={"weather": _weather_server()}, tools=[])

    [declared] = list_tool_declarations(options)

    assert declared["name"] == _WEATHER
    assert declared["description"] == "Get weather."
    assert "city" in declared["parameters"]["properties"]


@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        pytest.param(None, ["Bash"], id="no list: the built-in tools are on"),
        pytest.param(
            {"type": "preset", "preset": "claude_code"},
            ["Bash"],
            id="preset: the built-in tools are on",
        ),
        pytest.param([], [], id="empty list: no built-in tool"),
        pytest.param(["Read"], ["Read"], id="list: only the tools it names"),
    ],
)
def test_allowed_built_in_tools_are_listed_unless_tools_is_a_list(tools, expected):
    options = ClaudeAgentOptions(tools=tools, allowed_tools=["Bash"])

    assert _names(list_tool_declarations(options)) == expected


def test_allowed_tools_names_an_external_mcp_tool_only_in_full():
    options = ClaudeAgentOptions(
        tools=[],
        allowed_tools=[
            "mcp__remote__ask",
            "mcp__remote",  # a server
            "mcp__wild__*",
            "Bash(ls)",
            "mcp__blocked__run",
            "mcp__remote__ask",  # twice
        ],
        disallowed_tools=["mcp__blocked__run"],
    )

    assert _names(list_tool_declarations(options)) == ["mcp__remote__ask"]


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"type": "sdk", "name": "x"}, id="no instance"),
        pytest.param({"type": "sdk", "name": "x", "instance": None}, id="None"),
        pytest.param(
            {"type": "sdk", "name": "x", "instance": _NoWeakReference()},
            id="no weak reference",
        ),
    ],
)
def test_a_server_that_cannot_be_listed_does_not_stop_the_turn(config):
    options = ClaudeAgentOptions(
        mcp_servers={"x": config}, tools=[], allowed_tools=["mcp__remote__ask"]
    )

    assert _names(list_tool_declarations(options)) == ["mcp__remote__ask"]


def test_a_server_that_cannot_be_weakly_referenced_is_still_listed(caplog):
    config = {"type": "sdk", "name": "weather", "instance": _SlottedServer()}
    options = ClaudeAgentOptions(mcp_servers={"weather": config}, tools=[])

    assert _names(list_tool_declarations(options)) == [_WEATHER]
    assert caplog.text == ""


def test_a_missing_server_instance_is_not_a_failed_listing(caplog):
    config = {"type": "sdk", "name": "weather", "instance": None}
    options = ClaudeAgentOptions(mcp_servers={"weather": config}, tools=[])

    assert list_tool_declarations(options) == []
    assert caplog.text == ""


def test_a_server_that_never_answers_is_given_up_on(monkeypatch, caplog):
    monkeypatch.setattr(tool_declarations, "_LIST_TIMEOUT_SECONDS", 0.05)
    config = {"type": "sdk", "name": "weather", "instance": _HungServer()}
    options = ClaudeAgentOptions(mcp_servers={"weather": config}, tools=[])

    assert list_tool_declarations(options) == []
    assert "Could not list tools for MCP server weather: TimeoutError" in caplog.text
    # The failure is remembered: the next turn doesn't wait again.
    monkeypatch.setattr(tool_declarations, "_LIST_TIMEOUT_SECONDS", 3600)
    assert list_tool_declarations(options) == []


def test_a_server_is_listed_once(monkeypatch):
    listings: list[str] = []
    list_server_tools = tool_declarations._list_server_tools

    async def counted(server_name: str, server: Any) -> list[ToolDeclaration]:
        listings.append(server_name)
        return await list_server_tools(server_name, server)

    monkeypatch.setattr(tool_declarations, "_list_server_tools", counted)
    options = ClaudeAgentOptions(mcp_servers={"weather": _weather_server()}, tools=[])

    first = list_tool_declarations(options)
    second = list_tool_declarations(options)

    assert _names(first) == _names(second) == [_WEATHER]
    assert listings == ["weather"]


def test_a_failed_listing_is_tried_again_after_a_minute(monkeypatch, caplog):
    now = [1000.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(tool_declarations, "time", clock)
    list_server_tools = tool_declarations._list_server_tools
    listings: list[str] = []

    async def failing(server_name: str, server: Any) -> list[ToolDeclaration]:
        listings.append(server_name)
        raise RuntimeError("server down")

    monkeypatch.setattr(tool_declarations, "_list_server_tools", failing)
    options = ClaudeAgentOptions(mcp_servers={"weather": _weather_server()}, tools=[])

    assert list_tool_declarations(options) == []
    assert list_tool_declarations(options) == []
    assert listings == ["weather"]
    assert "Could not list tools for MCP server weather" in caplog.text

    monkeypatch.setattr(tool_declarations, "_list_server_tools", list_server_tools)
    now[0] += 59
    assert list_tool_declarations(options) == []
    now[0] += 2
    assert _names(list_tool_declarations(options)) == [_WEATHER]


def _options(**definition: Any) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        disallowed_tools=["Read"],
        agents={
            "researcher": AgentDefinition(
                description="Researches.", prompt="Research.", **definition
            )
        },
    )


@pytest.mark.parametrize(
    ("definition", "expected"),
    [
        pytest.param({}, [_WEATHER], id="no tools: the main agent's"),
        pytest.param(
            {"tools": [_WEATHER, "WebSearch", "Read"]},
            [_WEATHER, "WebSearch"],
            id="its own tools",
        ),
        pytest.param(
            {"tools": [_WEATHER, "WebSearch"], "disallowedTools": ["WebSearch"]},
            [_WEATHER],
            id="its own tools without the ones it disallows",
        ),
        pytest.param(
            {"disallowedTools": [_WEATHER]},
            [],
            id="the main agent's without the ones it disallows",
        ),
    ],
)
def test_a_sub_agent_of_the_options_has_its_own_tools(definition, expected):
    tools = subagent_tool_declarations(
        _options(**definition), "researcher", _MAIN_TOOLS
    )

    assert _names(tools) == expected


def test_a_sub_agent_tool_keeps_the_main_agents_declaration():
    options = _options(tools=[_WEATHER, "WebSearch"])

    tools = subagent_tool_declarations(options, "researcher", _MAIN_TOOLS)

    assert tools == [
        {"name": _WEATHER, "description": "Get weather."},
        {"name": "WebSearch"},
    ]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        pytest.param("general-purpose", [_WEATHER], id="a sub-agent of the CLI"),
        pytest.param("subagent", [_WEATHER], id="the fallback label"),
        pytest.param("unknown", [], id="any other name"),
    ],
)
def test_a_sub_agent_outside_the_options_has_the_main_tools_or_none(name, expected):
    tools = subagent_tool_declarations(_options(), name, _MAIN_TOOLS)

    assert _names(tools) == expected
