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

"""The REST API for sessions and turns, in `rest_api.py`."""

from __future__ import annotations

import json
import os
import uuid
from unittest.mock import patch

import anyio
import pytest
from claude_agent_sdk.types import (
    AgentDefinition,
    AssistantMessage,
    ClaudeAgentOptions,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.api_core.exceptions import InvalidArgument
from opentelemetry.sdk.trace import TracerProvider

from app.app_utils import reasoning_engine, rest_api, rest_sessions, turn_options
from app.app_utils.a2a import APP_NAME
from app.app_utils.telemetry import debug_traces

_AGENT = reasoning_engine.agent_name()
_SESSIONS = f"/apps/{APP_NAME}/users/u1/sessions"
_HELLO = {"role": "user", "parts": [{"text": "Hello"}]}
_REPLY = AssistantMessage(content=[TextBlock(text="Hi there.")], model="m")


@pytest.fixture
def client(monkeypatch) -> TestClient:
    monkeypatch.setattr(rest_sessions, "_sessions", {})
    app = FastAPI()
    rest_api.add_rest_routes(app)
    return TestClient(app)


class _FakeTurns:
    """Stands in for `stream_turn`: replays `messages` and records each prompt."""

    def __init__(self, messages: list) -> None:
        self.messages = messages
        self.prompts: list[str] = []

    async def __call__(self, prompt, options, conversation_id, user_id=None):
        self.prompts.append(prompt)
        for message in self.messages:
            if isinstance(message, Exception):
                raise message
            yield message


def _run(client: TestClient, session_id: str, messages: list, **body) -> list[dict]:
    """Runs a turn that replays `messages`, and returns the frames of `/run_sse`."""
    request = {"appName": APP_NAME, "userId": "u1", "sessionId": session_id}
    request |= {"newMessage": _HELLO} | body
    with patch.object(reasoning_engine, "stream_turn", _FakeTurns(messages)):
        response = client.post("/run_sse", json=request)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = response.text.split("\n\n")
    return [json.loads(frame.removeprefix("data: ")) for frame in frames if frame]


def test_version_names_the_sdk_and_the_language(client):
    version = client.get("/version").json()

    assert sorted(version) == ["language", "language_version", "version"]
    assert version["language"] == "python"


def test_app_info_describes_the_agent_with_its_tools(client):
    info = client.get(f"/apps/{APP_NAME}/app-info").json()

    assert (info["name"], info["rootAgentName"]) == (APP_NAME, _AGENT)
    agent = info["agents"][_AGENT]
    assert "get_weather" in agent["instruction"]
    [declaration] = agent["tools"][0]["functionDeclarations"]
    assert declaration["name"] == "mcp__weather__get_weather"
    assert declaration["description"] == "Get the current weather for a city."
    assert "city" in declaration["parametersJsonSchema"]["properties"]


def test_app_info_lists_the_sub_agents_with_their_own_tools(client):
    options = ClaudeAgentOptions(
        system_prompt="Lead.",
        tools=["WebFetch", "Bash"],
        agents={
            "researcher": AgentDefinition(
                description="Looks things up.", prompt="Search.", tools=["WebFetch"]
            )
        },
    )
    with patch.object(rest_api, "root_agent", options):
        agents = client.get(f"/apps/{APP_NAME}/app-info").json()["agents"]

    assert agents[_AGENT]["sub_agents"] == ["researcher"]
    researcher = agents["researcher"]
    assert (researcher["description"], researcher["instruction"]) == (
        "Looks things up.",
        "Search.",
    )
    assert researcher["tools"] == [
        {"functionDeclarations": [{"name": "WebFetch", "description": ""}]}
    ]


@pytest.mark.parametrize(
    "method, path",
    [
        ("get", "/apps/other/app-info"),
        ("get", "/apps/other/users/u1/sessions"),
        ("post", "/apps/other/users/u1/sessions"),
        ("get", "/apps/other/users/u1/sessions/s1/artifacts"),
    ],
)
def test_another_app_is_not_found(client, method, path):
    response = client.request(method, path)

    assert response.status_code == 404
    assert f"serves {APP_NAME!r}" in response.json()["detail"]


def test_sessions_are_created_read_listed_changed_and_deleted(client):
    created = client.post(_SESSIONS, json={}).json()
    assert (created["appName"], created["userId"]) == (APP_NAME, "u1")
    assert (created["state"], created["events"]) == ({}, [])

    named = client.post(_SESSIONS, json={"sessionId": "s1", "state": {"k": 1}}).json()
    assert (named["id"], named["state"]) == ("s1", {"k": 1})
    taken = client.post(_SESSIONS, json={"sessionId": "s1"})
    assert (taken.status_code, taken.json()["detail"]) == (
        409,
        "Session already exists: s1",
    )

    assert [s["id"] for s in client.get(_SESSIONS).json()] == [created["id"], "s1"]
    assert client.get(f"/apps/{APP_NAME}/users/u2/sessions").json() == []
    assert client.get(f"{_SESSIONS}/s1").json()["state"] == {"k": 1}
    # A session is its user's.
    assert client.get(f"/apps/{APP_NAME}/users/u2/sessions/s1").status_code == 404

    changed = client.patch(f"{_SESSIONS}/s1", json={"stateDelta": {"k": 2, "n": "x"}})
    assert changed.json()["state"] == {"k": 2, "n": "x"}
    missing = client.patch(f"{_SESSIONS}/nope", json={"stateDelta": {"k": 2}})
    assert (missing.status_code, missing.json()) == (
        404,
        {"detail": "Session not found"},
    )

    assert client.delete(f"{_SESSIONS}/s1").status_code == 200
    assert client.get(f"{_SESSIONS}/s1").status_code == 404
    # Deleting a session that doesn't exist is no error.
    assert client.delete(f"{_SESSIONS}/s1").status_code == 200


def test_run_sse_streams_the_turn_with_the_rest_apis_keys(client):
    client.post(_SESSIONS, json={"sessionId": "s1"})
    call = ToolUseBlock(id="c1", name="get_weather", input={"city_name": "SF"})
    result = ToolResultBlock(tool_use_id="c1", content="Foggy")
    messages = [
        AssistantMessage(content=[call], model="m"),
        UserMessage(content=[result]),
        AssistantMessage(content=[TextBlock(text="It is foggy.")], model="m"),
    ]

    events = _run(client, "s1", messages)

    # The tool's arguments keep their keys.
    called = {"id": "c1", "name": "get_weather", "args": {"city_name": "SF"}}
    found = {"id": "c1", "name": "get_weather", "response": {"result": "Foggy"}}
    assert [(e["content"]["role"], e["content"]["parts"]) for e in events] == [
        ("model", [{"functionCall": called}]),
        ("user", [{"functionResponse": found}]),
        ("model", [{"text": "It is foggy."}]),
    ]
    assert len({e["invocationId"] for e in events}) == 1
    assert {e["author"] for e in events} == {_AGENT}
    assert sorted(events[0]["actions"]) == [
        "artifactDelta",
        "requestedAuthConfigs",
        "requestedToolConfirmations",
        "stateDelta",
    ]
    # The session has the user's message, then what the turn streamed.
    kept = client.get(f"{_SESSIONS}/s1").json()["events"]
    assert [e["author"] for e in kept] == ["user", _AGENT, _AGENT, _AGENT]
    assert kept[0]["content"] == {"parts": [{"text": "Hello"}], "role": "user"}
    assert kept[1:] == events


def test_run_sse_changes_the_state_before_the_turn(client):
    client.post(_SESSIONS, json={"sessionId": "s1", "state": {"k": 1}})

    _run(client, "s1", [_REPLY], stateDelta={"k": 2})

    assert client.get(f"{_SESSIONS}/s1").json()["state"] == {"k": 2}


def test_a_state_change_the_backend_refuses_is_a_bad_request(client):
    client.post(_SESSIONS, json={"sessionId": "s1"})

    turn = {"appName": APP_NAME, "userId": "u1", "sessionId": "s1"}
    turns = _FakeTurns([])
    with (
        patch.object(rest_sessions, "update_state", side_effect=InvalidArgument("bad")),
        patch.object(reasoning_engine, "stream_turn", turns),
    ):
        changed = client.patch(f"{_SESSIONS}/s1", json={"stateDelta": {"k": 2}})
        ran = client.post(
            "/run_sse", json=turn | {"newMessage": _HELLO, "stateDelta": {"k": 2}}
        )

    assert (changed.status_code, changed.json()) == (400, {"detail": "bad"})
    assert (ran.status_code, ran.json()) == (400, {"detail": "bad"})
    assert turns.prompts == []


def test_a_failed_turn_ends_with_the_error_event_and_an_error_frame(client):
    client.post(_SESSIONS, json={"sessionId": "s1"})

    event, last = _run(client, "s1", [RuntimeError("model unreachable")])

    assert (event["errorCode"], event["errorMessage"]) == (
        "AGENT_ERROR",
        "model unreachable",
    )
    assert last["error"] == "AGENT_ERROR: model unreachable"


@pytest.mark.parametrize(
    "body, status, detail",
    [
        ({"sessionId": "nope"}, 404, "Session not found: nope"),
        ({"appName": "other"}, 404, "App 'other' not found"),
        ({"newMessage": {"role": "user", "parts": []}}, 400, "no text"),
        ({"userId": None}, 422, "userId"),
    ],
)
def test_run_sse_refuses_bad_calls_before_a_turn_runs(client, body, status, detail):
    client.post(_SESSIONS, json={"sessionId": "s1"})
    request = {"appName": APP_NAME, "userId": "u1", "sessionId": "s1"}
    turns = _FakeTurns([])
    with patch.object(reasoning_engine, "stream_turn", turns):
        response = client.post("/run_sse", json=request | {"newMessage": _HELLO} | body)

    assert response.status_code == status
    assert detail in response.text
    assert turns.prompts == []


def test_a_session_is_not_created_with_events(client):
    earlier = [{"content": {"role": "user", "parts": [{"text": "I'm Ada."}]}}]
    refused = client.post(_SESSIONS, json={"sessionId": "s1", "events": earlier})

    assert refused.status_code == 400
    assert "events" in refused.json()["detail"]
    assert client.get(f"{_SESSIONS}/s1").status_code == 404
    empty = client.post(_SESSIONS, json={"sessionId": "s1", "events": []})
    assert empty.status_code == 200


def test_a_session_has_no_artifacts(client):
    client.post(_SESSIONS, json={"sessionId": "s1"})
    artifacts = f"{_SESSIONS}/s1/artifacts"

    assert client.get(artifacts).json() == []
    assert client.get(f"{artifacts}/dir/a.txt/versions").json() == []
    for path in (f"{artifacts}/dir/a.txt", f"{artifacts}/dir/a.txt/versions/0"):
        response = client.get(path)
        assert (response.status_code, response.json()) == (
            404,
            {"detail": "Artifact not found"},
        )


def test_sessions_live_in_agent_platform_sessions(client, sessions_api):
    body = {"sessionId": "s1", "state": {"k": 1}}
    created = client.post(_SESSIONS, json=body).json()
    assert (created["id"], created["appName"]) == ("s1", APP_NAME)
    assert client.post(_SESSIONS, json={"sessionId": "s1"}).status_code == 409
    assert client.post(_SESSIONS, json={"sessionId": "Bad_Id"}).status_code == 400

    turns = _FakeTurns([_REPLY])
    request = {"appName": APP_NAME, "userId": "u1", "sessionId": "s1"}
    with patch.object(reasoning_engine, "stream_turn", turns):
        client.post("/run_sse", json=request | {"newMessage": _HELLO})
    assert turns.prompts == ["Hello"]

    changed = client.patch(f"{_SESSIONS}/s1", json={"stateDelta": {"k": 2}}).json()
    assert changed["state"] == {"k": 2}
    # The state change is no event of the session.
    assert [e["author"] for e in changed["events"]] == ["user", _AGENT]
    assert changed["events"][1]["content"]["parts"] == [{"text": "Hi there."}]

    assert [(s["id"], s["events"]) for s in client.get(_SESSIONS).json()] == [
        ("s1", [])
    ]
    assert client.get(f"/apps/{APP_NAME}/users/u2/sessions/s1").status_code == 404
    # Another user's delete leaves the session.
    client.delete(f"/apps/{APP_NAME}/users/u2/sessions/s1")
    assert client.get(f"{_SESSIONS}/s1").status_code == 200
    client.delete(f"{_SESSIONS}/s1")
    assert client.get(f"{_SESSIONS}/s1").status_code == 404


_postgres = pytest.mark.skipif(
    not os.environ.get("SESSION_STORE_POSTGRES_URL"),
    reason="set SESSION_STORE_POSTGRES_URL to a Postgres database to run",
)


@pytest.fixture
def cloud_sql(client, monkeypatch):
    """Serves the sessions from a schema of its own in Postgres.

    Call it for the store of another server on the same database.
    """
    import asyncpg

    from app.app_utils.session_store import PostgresSessionStore

    dsn = os.environ["SESSION_STORE_POSTGRES_URL"]
    schema = f"test_rest_sessions_{os.getpid()}"
    stores: list[PostgresSessionStore] = []

    def new_store() -> PostgresSessionStore:
        settings = {"search_path": schema}
        stores.append(PostgresSessionStore(dsn=dsn, server_settings=settings))
        return stores[-1]

    async def execute(*statements: str) -> None:
        conn = await asyncpg.connect(dsn)
        for statement in statements:
            await conn.execute(statement)
        await conn.close()

    drop = f"DROP SCHEMA IF EXISTS {schema} CASCADE"
    anyio.run(execute, drop, f"CREATE SCHEMA {schema}")
    new_store()
    monkeypatch.setenv("SESSION_TYPE", "cloud_sql")
    monkeypatch.setattr(turn_options, "_cloud_sql_store", lambda: stores[-1])
    # One event loop for all requests, as on a server: a pool belongs to its loop.
    with client:
        yield new_store
    anyio.run(execute, drop)


@_postgres
def test_sessions_live_in_cloud_sql_and_outlive_the_server(client, cloud_sql):
    s1, s2 = f"s1-{uuid.uuid4()}", f"s2-{uuid.uuid4()}"
    sessions = f"/apps/{APP_NAME}/users/u-{s1}/sessions"

    try:
        body = {"sessionId": s1, "state": {"k": 1, "kept": True}}
        created = client.post(sessions, json=body).json()
        assert (created["id"], created["appName"]) == (s1, APP_NAME)
        assert (created["state"], created["events"]) == ({"k": 1, "kept": True}, [])
        assert client.post(sessions, json={"sessionId": s1}).status_code == 409
        client.post(sessions, json={"sessionId": s2})

        turns = _FakeTurns([_REPLY])
        request = {"appName": APP_NAME, "userId": f"u-{s1}", "sessionId": s1}
        with patch.object(reasoning_engine, "stream_turn", turns):
            for delta in ({"k": 2}, None):
                turn = request | {"newMessage": _HELLO, "stateDelta": delta}
                assert client.post("/run_sse", json=turn).status_code == 200
        changed = client.patch(f"{sessions}/{s1}", json={"stateDelta": {"n": "x"}})
        assert changed.json()["state"] == {"k": 2, "kept": True, "n": "x"}

        cloud_sql()  # another server on the same database
        kept = client.get(f"{sessions}/{s1}").json()
        assert kept["state"] == {"k": 2, "kept": True, "n": "x"}
        assert [e["author"] for e in kept["events"]] == [
            "user",
            _AGENT,
            "user",
            _AGENT,
        ]
        assert kept["events"][1]["content"]["parts"] == [{"text": "Hi there."}]
        assert kept["lastUpdateTime"] > created["lastUpdateTime"]
        assert [(s["id"], s["events"]) for s in client.get(sessions).json()] == [
            (s1, []),
            (s2, []),
        ]

        # A session is its user's: another user can't read, change or delete it.
        other = f"/apps/{APP_NAME}/users/u2/sessions/{s1}"
        assert client.get(other).status_code == 404
        assert client.patch(other, json={"stateDelta": {"k": 9}}).status_code == 404
        assert client.delete(other).status_code == 200
        assert client.get(f"{sessions}/{s1}").json()["state"]["k"] == 2
        assert rest_sessions._sessions == {}
    finally:
        for session_id in (s1, s2):
            client.delete(f"{sessions}/{session_id}")
    assert client.get(f"{sessions}/{s1}").status_code == 404


@_postgres
def test_cloud_sql_sessions_are_the_agents(client, cloud_sql, monkeypatch):
    session_id = f"s-{uuid.uuid4()}"
    sessions = f"/apps/{APP_NAME}/users/u-{session_id}/sessions"
    client.post(sessions, json={"sessionId": session_id})

    try:
        # Another agent on the same database, served under the same app name.
        with patch.object(rest_sessions, "agent_name", lambda: "another_agent"):
            assert client.get(sessions).json() == []
            assert client.get(f"{sessions}/{session_id}").status_code == 404
        assert [s["id"] for s in client.get(sessions).json()] == [session_id]
    finally:
        client.delete(f"{sessions}/{session_id}")


@pytest.fixture(
    params=[
        "in_memory",
        "agent_platform_sessions",
        pytest.param("cloud_sql", marks=_postgres),
    ]
)
def store(request, client) -> str:
    """The backend of the sessions; `client` serves it."""
    if request.param == "agent_platform_sessions":
        request.getfixturevalue("sessions_api")
    elif request.param == "cloud_sql":
        request.getfixturevalue("cloud_sql")
    return request.param


def test_a_session_is_only_its_users(client, store):
    client.post(_SESSIONS, json={"sessionId": "s1", "state": {"k": 1}})
    others = f"/apps/{APP_NAME}/users/u2/sessions/s1"
    turn = {"appName": APP_NAME, "userId": "u2", "sessionId": "s1"}
    turns = _FakeTurns([_REPLY])

    with patch.object(reasoning_engine, "stream_turn", turns):
        ran = client.post("/run_sse", json=turn | {"newMessage": _HELLO})
    changed = client.patch(others, json={"stateDelta": {"k": 2}})
    deleted = client.delete(others)

    assert (ran.status_code, changed.status_code) == (404, 404)
    # A delete is no error; it leaves the other user's session.
    assert deleted.status_code == 200
    assert turns.prompts == []
    session = client.get(f"{_SESSIONS}/s1").json()
    assert (session["state"], session["events"]) == ({"k": 1}, [])


def test_a_session_deleted_during_a_request_is_not_found(client, store):
    exists = rest_sessions.exists

    async def exists_then_deleted(user_id: str, session_id: str) -> bool:
        found = await exists(user_id, session_id)
        # The other request's delete, between this request's check and its write.
        with patch.object(rest_sessions, "exists", exists):
            await rest_sessions.delete(user_id, session_id)
        return found

    turn = {"appName": APP_NAME, "userId": "u1", "newMessage": _HELLO}
    with patch.object(rest_sessions, "exists", exists_then_deleted):
        client.post(_SESSIONS, json={"sessionId": "s1"})
        changed = client.patch(f"{_SESSIONS}/s1", json={"stateDelta": {"k": 2}})
        client.post(_SESSIONS, json={"sessionId": "s2"})
        ran = client.post(
            "/run_sse", json=turn | {"sessionId": "s2", "stateDelta": {"k": 2}}
        )

    assert (changed.status_code, changed.json()) == (
        404,
        {"detail": "Session not found"},
    )
    assert (ran.status_code, ran.json()) == (
        404,
        {"detail": "Session not found: s2"},
    )


def test_the_debug_routes_are_off_by_default(client):
    assert client.get("/debug/trace/session/s1").status_code == 404
    assert client.get(f"/dev/apps/{APP_NAME}/debug/trace/e1").status_code == 404


def test_the_debug_routes_show_the_spans_of_a_session_and_of_an_event(monkeypatch):
    monkeypatch.setenv("INCLUDE_DEBUG_API", "true")
    monkeypatch.setattr(debug_traces, "_store", debug_traces._SpanStore())
    monkeypatch.setattr(debug_traces, "_links", {})
    provider = TracerProvider()
    provider.add_span_processor(debug_traces._store)
    tracer = provider.get_tracer(__name__)
    # A session id that is no UUID: the spans carry the Claude session id.
    claude_session = rest_api.session_id_for("s1")
    with tracer.start_as_current_span("turn") as turn:
        turn.set_attribute("gen_ai.conversation.id", claude_session)
        # The tool span has no session id: it is the turn's by its trace.
        with tracer.start_as_current_span("get_weather") as tool:
            tool.set_attribute("gen_ai.tool.call.id", "c1")
    with tracer.start_as_current_span("another session") as other:
        other.set_attribute("gen_ai.conversation.id", "s2")
    debug_traces.link("e1", "c1")
    app = FastAPI()
    rest_api.add_rest_routes(app)
    client = TestClient(app)

    spans = client.get("/debug/trace/session/s1").json()
    assert [s["name"] for s in spans] == ["get_weather", "turn"]
    tool_span, turn_span = spans
    assert tool_span["parent_span_id"] == turn_span["span_id"]
    assert turn_span["parent_span_id"] is None
    assert turn_span["attributes"] == {"gen_ai.conversation.id": claude_session}
    assert sorted(turn_span) == [
        "attributes",
        "end_time",
        "logs",
        "name",
        "parent_span_id",
        "span_id",
        "start_time",
        "trace_id",
    ]
    assert client.get(f"/dev/apps/{APP_NAME}/debug/trace/session/s1").json() == spans

    event = client.get("/debug/trace/e1").json()
    assert event == {
        "gen_ai.tool.call.id": "c1",
        "trace_id": tool_span["trace_id"],
        "span_id": tool_span["span_id"],
    }
    assert client.get(f"/dev/apps/{APP_NAME}/debug/trace/e1").json() == event
    unknown = client.get("/debug/trace/e2")
    assert (unknown.status_code, unknown.json()) == (404, {"detail": "Trace not found"})
