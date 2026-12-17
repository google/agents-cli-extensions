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

"""The sessions that the REST API serves.

With `SESSION_TYPE=agent_platform_sessions` they are Agent Platform Sessions,
and with `cloud_sql` rows of the Cloud SQL database. Otherwise they are kept in
memory: the session, its state and the events of its turns. A session is a dict
in the shape of `agent_platform_sessions.session_json`.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from google.api_core.exceptions import NotFound

from app.agent import root_agent
from app.app_utils import agent_platform_sessions, turn_options
from app.app_utils.agent_platform_sessions import SessionExistsError
from app.app_utils.session_store import PostgresRestSessions, PostgresSessionStore
from app.app_utils.telemetry.config import agent_name

__all__ = ["SessionExistsError", "SessionNotFoundError"]


class SessionNotFoundError(Exception):
    """The user has no such session, or no longer has it."""


# shortcut: one process and no limit. Use another session type if the REST API
# is served from more than one instance.
_sessions: dict[tuple[str, str], dict[str, Any]] = {}


def _cloud_sql() -> PostgresRestSessions | None:
    """The sessions in Cloud SQL, or None when they are kept elsewhere."""
    if agent_platform_sessions.session_type() != "cloud_sql":
        return None
    # The agent's own store has the connection that works where the agent runs.
    store = root_agent.session_store
    if not isinstance(store, PostgresSessionStore):
        store = turn_options._cloud_sql_store()
    return PostgresRestSessions(store, agent_name()) if store else None


async def create(
    user_id: str,
    session_id: str | None,
    state: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Create a session.

    Raises:
        SessionExistsError: A session with `session_id` exists.
    """
    if agent_platform_sessions.enabled():
        session = await agent_platform_sessions.create_session(
            user_id, session_id, state
        )
        return agent_platform_sessions.session_json(session, [])
    session_id = session_id or str(uuid.uuid4())
    if cloud_sql := _cloud_sql():
        stored = await cloud_sql.create(user_id, session_id, state or {})
        if stored is None:
            raise SessionExistsError(f"Session {session_id} exists already.")
        return stored
    key = (user_id, session_id)
    if key in _sessions:
        raise SessionExistsError(f"Session {session_id} exists already.")
    _sessions[key] = {
        "id": session_id,
        "app_name": agent_name(),
        "user_id": user_id,
        "state": dict(state or {}),
        "events": [],
        "last_update_time": time.time(),
    }
    return _sessions[key]


async def exists(user_id: str, session_id: str) -> bool:
    """Whether the user has the session."""
    if agent_platform_sessions.enabled():
        session = await agent_platform_sessions.get_session(user_id, session_id)
        return session is not None
    if cloud_sql := _cloud_sql():
        return await cloud_sql.exists(user_id, session_id)
    return (user_id, session_id) in _sessions


async def get(user_id: str, session_id: str) -> dict[str, Any] | None:
    """The user's session with its events, or None when the user has no such session."""
    if not agent_platform_sessions.enabled():
        if cloud_sql := _cloud_sql():
            return await cloud_sql.get(user_id, session_id)
        return _sessions.get((user_id, session_id))
    session = await agent_platform_sessions.get_session(user_id, session_id)
    if session is None:
        return None
    try:
        views = await agent_platform_sessions.views(session_id)
    except NotFound:  # deleted since the read above
        return None
    return agent_platform_sessions.session_json(session, views)


async def list_sessions(user_id: str) -> list[dict[str, Any]]:
    """The user's sessions, without their events."""
    if agent_platform_sessions.enabled():
        sessions = await agent_platform_sessions.list_sessions(user_id)
        return [agent_platform_sessions.session_json(s, []) for s in sessions]
    if cloud_sql := _cloud_sql():
        return await cloud_sql.list_sessions(user_id)
    return [
        {**session, "events": []}
        for (owner, _), session in _sessions.items()
        if owner == user_id
    ]


async def delete(user_id: str, session_id: str) -> None:
    """Delete the user's session, if there is one."""
    if agent_platform_sessions.enabled():
        if await exists(user_id, session_id):
            try:
                await agent_platform_sessions.delete_session(session_id)
            except NotFound:  # deleted since the check above
                pass
    elif cloud_sql := _cloud_sql():
        await cloud_sql.delete(user_id, session_id)
    else:
        _sessions.pop((user_id, session_id), None)


async def update_state(user_id: str, session_id: str, delta: Mapping[str, Any]) -> None:
    """Merge `delta` into the state of the user's session.

    Agent Platform Sessions find the session by its id alone: the caller checks
    first that it is the user's.

    Raises:
        SessionNotFoundError: The user has no such session.
    """
    if agent_platform_sessions.enabled():
        try:
            await agent_platform_sessions.update_state(session_id, delta)
        except NotFound as err:
            raise SessionNotFoundError(session_id) from err
        return
    if cloud_sql := _cloud_sql():
        if not await cloud_sql.update_state(user_id, session_id, delta):
            raise SessionNotFoundError(session_id)
        return
    session = _sessions.get((user_id, session_id))
    if session is None:
        raise SessionNotFoundError(session_id)
    session["state"].update(delta)
    session["last_update_time"] = time.time()


async def append_views(
    user_id: str, session_id: str, views: Sequence[Mapping[str, Any]]
) -> None:
    """Append the events of a turn to its session, when the session is kept."""
    if agent_platform_sessions.enabled():
        await agent_platform_sessions.append_views(session_id, views)
        return
    if cloud_sql := _cloud_sql():
        await cloud_sql.append_views(user_id, session_id, views)
        return
    session = _sessions.get((user_id, session_id))
    if session is not None:
        session["events"].extend(dict(view) for view in views)
        session["last_update_time"] = time.time()
