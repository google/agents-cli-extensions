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

"""The REST API for sessions and turns.

`agents-cli run --url <server> --mode adk` calls these routes: the agent's
description (`/app-info`), the server's version, the sessions, their artifacts
and `/run_sse`. The routes, the status codes and the camelCase keys are those of
ADK's `api_server`, so a client written for an ADK agent works with this one.
`/list-apps` is in `reasoning_engine.py`; `/run_live` is not served.

A session id is a conversation id. A session is the user's who created it, and
`user_id` is the caller's choice, as in the Agent Runtime methods.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from typing import Any

import anyio
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from google.api_core.exceptions import InvalidArgument
from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from app.agent import root_agent
from app.app_utils import rest_sessions
from app.app_utils.a2a import APP_NAME
from app.app_utils.reasoning_engine import message_text, turn_events
from app.app_utils.rest_sessions import SessionNotFoundError
from app.app_utils.telemetry import debug_traces
from app.app_utils.telemetry.config import agent_name
from app.app_utils.tool_declarations import (
    ToolDeclaration,
    list_tool_declarations,
    subagent_tool_declarations,
)
from app.app_utils.turn_events import system_prompt_text
from app.app_utils.turn_options import session_id_for

_SESSIONS = "/apps/{app_name}/users/{user_id}/sessions"
_ARTIFACTS = _SESSIONS + "/{session_id}/artifacts"

# The keys that differ between the events the sessions keep and the REST API's.
_EVENT_KEYS = {
    "invocation_id": "invocationId",
    "error_code": "errorCode",
    "error_message": "errorMessage",
}
_ACTION_KEYS = {
    "state_delta": "stateDelta",
    "artifact_delta": "artifactDelta",
    "requested_auth_configs": "requestedAuthConfigs",
    "requested_tool_confirmations": "requestedToolConfirmations",
}
_PART_KEYS = {"function_call": "functionCall", "function_response": "functionResponse"}

_NO_EARLIER_EVENTS = (
    "A session cannot be created with events: the Claude Code CLI continues only a "
    "conversation that it ran itself. Create the session without events."
)


class _AdkRequest(BaseModel):
    """A request body with the REST API's camelCase keys. snake_case keys work too."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class _CreateSessionRequest(_AdkRequest):
    session_id: str | None = None
    state: dict[str, Any] | None = None
    # Earlier turns to start the session with, which this server refuses.
    events: list[dict[str, Any]] | None = None


class _UpdateSessionRequest(_AdkRequest):
    state_delta: dict[str, Any]


class _RunRequest(_AdkRequest):
    app_name: str | None = None
    user_id: str
    session_id: str
    # A REST API `Content`: a role and parts.
    new_message: dict[str, Any] = Field(default_factory=dict)
    state_delta: dict[str, Any] | None = None


def add_rest_routes(app: FastAPI) -> None:
    """Mount the routes of the REST API."""
    router = APIRouter()

    @router.get("/version")
    async def version() -> dict[str, str]:
        return {
            # Clients read these three keys. The version is the SDK's.
            "version": importlib.metadata.version("claude-agent-sdk"),
            "language": "python",
            "language_version": platform.python_version(),
        }

    @router.get("/apps/{app_name}/app-info")
    async def app_info(app_name: str) -> dict[str, Any]:
        _check_app(app_name)
        # The first call lists the in-process MCP tools, which blocks.
        return await anyio.to_thread.run_sync(_app_info)

    @router.post(_SESSIONS)
    async def create_session(
        app_name: str, user_id: str, body: _CreateSessionRequest | None = None
    ) -> dict[str, Any]:
        _check_app(app_name)
        body = body or _CreateSessionRequest()
        if body.events:
            raise HTTPException(400, _NO_EARLIER_EVENTS)
        try:
            session = await rest_sessions.create(user_id, body.session_id, body.state)
        except rest_sessions.SessionExistsError as err:
            raise HTTPException(
                409, f"Session already exists: {body.session_id}"
            ) from err
        except InvalidArgument as err:
            raise HTTPException(400, err.message) from err
        return _rest_session(session)

    @router.get(_SESSIONS)
    async def list_sessions(app_name: str, user_id: str) -> list[dict[str, Any]]:
        _check_app(app_name)
        sessions = await rest_sessions.list_sessions(user_id)
        return [_rest_session(session) for session in sessions]

    @router.get(_SESSIONS + "/{session_id}")
    async def get_session(
        app_name: str, user_id: str, session_id: str
    ) -> dict[str, Any]:
        _check_app(app_name)
        return _rest_session(await _session(user_id, session_id))

    @router.patch(_SESSIONS + "/{session_id}")
    async def update_session(
        app_name: str, user_id: str, session_id: str, body: _UpdateSessionRequest
    ) -> dict[str, Any]:
        _check_app(app_name)
        await _check_session(user_id, session_id)
        await _update_state(user_id, session_id, body.state_delta)
        return _rest_session(await _session(user_id, session_id))

    @router.delete(_SESSIONS + "/{session_id}")
    async def delete_session(app_name: str, user_id: str, session_id: str) -> None:
        # No error for a session that doesn't exist, as clients expect.
        _check_app(app_name)
        try:
            await rest_sessions.delete(user_id, session_id)
        except InvalidArgument as err:
            raise HTTPException(400, err.message) from err

    # A Claude agent has no artifact service, so a session has no artifacts:
    # the lists are empty and an artifact is not found.
    @router.get(_ARTIFACTS)
    async def list_artifacts(app_name: str, user_id: str, session_id: str) -> list[str]:
        _check_app(app_name)
        return []

    # Before the artifact route: a name may have slashes, so that route would
    # take these paths too.
    @router.get(_ARTIFACTS + "/{artifact_name:path}/versions/{version_id}")
    async def get_artifact_version(
        app_name: str,
        user_id: str,
        session_id: str,
        artifact_name: str,
        version_id: int,
    ) -> None:
        _check_app(app_name)
        raise HTTPException(404, "Artifact not found")

    @router.get(_ARTIFACTS + "/{artifact_name:path}/versions")
    async def list_artifact_versions(
        app_name: str, user_id: str, session_id: str, artifact_name: str
    ) -> list[int]:
        _check_app(app_name)
        return []

    @router.get(_ARTIFACTS + "/{artifact_name:path}")
    async def get_artifact(
        app_name: str, user_id: str, session_id: str, artifact_name: str
    ) -> None:
        _check_app(app_name)
        raise HTTPException(404, "Artifact not found")

    @router.post("/run_sse")
    async def run_sse(body: _RunRequest) -> StreamingResponse:
        _check_app(body.app_name or APP_NAME)
        user_id, session_id = body.user_id, body.session_id
        not_found = f"Session not found: {session_id}"
        await _check_session(user_id, session_id, not_found)
        text = message_text(body.new_message)
        if body.state_delta:
            await _update_state(user_id, session_id, body.state_delta, not_found)
        events = turn_events(text, body.new_message, user_id, session_id)
        return StreamingResponse(_frames(events), media_type="text/event-stream")

    if debug_traces.enabled():
        _add_debug_routes(router)
    app.include_router(router)


def _add_debug_routes(router: APIRouter) -> None:
    """The routes of the spans of recent turns, at both paths that clients use."""

    @router.get("/debug/trace/session/{session_id}")
    @router.get("/dev/apps/{app_name}/debug/trace/session/{session_id}")
    async def session_trace(session_id: str) -> list[dict[str, Any]]:
        # Spans carry the Claude session id, which differs for an id that is no UUID.
        return debug_traces.session_spans({session_id, session_id_for(session_id)})

    @router.get("/debug/trace/{event_id}")
    @router.get("/dev/apps/{app_name}/debug/trace/{event_id}")
    async def event_trace(event_id: str) -> dict[str, Any]:
        span = debug_traces.event_span(event_id)
        if span is None:
            raise HTTPException(404, "Trace not found")
        return span


def _check_app(app_name: str) -> None:
    if app_name != APP_NAME:
        raise HTTPException(
            404, f"App {app_name!r} not found. This server serves {APP_NAME!r}."
        )


async def _check_session(
    user_id: str, session_id: str, detail: str = "Session not found"
) -> None:
    try:
        found = await rest_sessions.exists(user_id, session_id)
    except InvalidArgument as err:
        raise HTTPException(400, err.message) from err
    if not found:
        raise HTTPException(404, detail)


async def _update_state(
    user_id: str,
    session_id: str,
    delta: Mapping[str, Any],
    detail: str = "Session not found",
) -> None:
    try:
        await rest_sessions.update_state(user_id, session_id, delta)
    except SessionNotFoundError as err:
        # Deleted since the route checked it.
        raise HTTPException(404, detail) from err
    except InvalidArgument as err:
        raise HTTPException(400, err.message) from err


async def _session(user_id: str, session_id: str) -> dict[str, Any]:
    try:
        session = await rest_sessions.get(user_id, session_id)
    except InvalidArgument as err:
        raise HTTPException(400, err.message) from err
    if session is None:
        raise HTTPException(404, "Session not found")
    return session


def _app_info() -> dict[str, Any]:
    """The agent and its sub-agents, in the shape of ADK's `AppInfo`."""
    name = agent_name()
    tools = list_tool_declarations(root_agent)
    sub_agents = root_agent.agents or {}
    agents = {
        name: _agent_info(
            name, "", system_prompt_text(root_agent.system_prompt), tools, sub_agents
        )
    }
    for sub_name, definition in sub_agents.items():
        sub_tools = subagent_tool_declarations(root_agent, sub_name, tools)
        agents.setdefault(
            sub_name,
            _agent_info(sub_name, definition.description, definition.prompt, sub_tools),
        )
    return {
        "name": APP_NAME,
        "rootAgentName": name,
        "description": "",
        "language": "python",
        "isComputerUse": False,
        "agents": agents,
    }


def _agent_info(
    name: str,
    description: str,
    instruction: str,
    tools: Sequence[ToolDeclaration],
    sub_agents: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # These keys are snake_case in the response: clients read them so.
    return {
        "name": name,
        "description": description,
        "instruction": instruction,
        "tools": [_tool(tool) for tool in tools],
        "sub_agents": list(sub_agents or ()),
    }


def _tool(tool: ToolDeclaration) -> dict[str, Any]:
    """The tool as a Gemini `Tool` with one function declaration."""
    declaration: dict[str, Any] = {
        "name": tool["name"],
        "description": tool.get("description", ""),
    }
    if "parameters" in tool:
        declaration["parametersJsonSchema"] = tool["parameters"]
    return {"functionDeclarations": [declaration]}


def _rest_session(session: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": session["id"],
        "appName": APP_NAME,
        "userId": session["user_id"],
        "state": session["state"],
        "events": [_rest_event(view) for view in session["events"]],
        "lastUpdateTime": session["last_update_time"],
    }


def _rest_event(view: Mapping[str, Any]) -> dict[str, Any]:
    """An event that a session keeps, with the REST API's keys.

    Tool arguments and results are the tool's, and keep their keys.
    """
    renamed = {_EVENT_KEYS.get(key, key): value for key, value in view.items()}
    actions, content = renamed.get("actions"), renamed.get("content")
    if isinstance(actions, Mapping):
        renamed["actions"] = {_ACTION_KEYS.get(k, k): v for k, v in actions.items()}
    if isinstance(content, Mapping) and isinstance(content.get("parts"), list):
        parts = [
            {_PART_KEYS.get(k, k): v for k, v in part.items()}
            if isinstance(part, Mapping)
            else part
            for part in content["parts"]
        ]
        renamed["content"] = {**content, "parts": parts}
    return renamed


async def _frames(events: AsyncGenerator[dict[str, Any], None]) -> AsyncIterator[str]:
    """The events of a turn as server-sent events.

    Closing the stream, as the server does when the client disconnects, ends
    the turn.
    """
    async with aclosing(events):
        async for view in events:
            event = _rest_event(view)
            yield _frame(event)
            if "errorCode" in event:
                # The error event, then the frame that tells a client the turn ended.
                code, message = event["errorCode"], event.get("errorMessage", "")
                details = {"error_type": code, "error_message": message}
                yield _frame({"error": f"{code}: {message}", "error_details": details})


def _frame(payload: Mapping[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
