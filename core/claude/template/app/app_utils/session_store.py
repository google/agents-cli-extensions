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

"""Keep Claude session transcripts in Cloud SQL, so any instance can resume them.

Adapted from the Claude Agent SDK's reference Postgres adapter.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

import asyncpg
from claude_agent_sdk import SessionKey, SessionListSubkeysKey, SessionStoreEntry

# The table name is interpolated into SQL (identifiers can't be parameters).
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Per instance; Cloud SQL's connection limit is shared by all instances.
POOL_SIZE = 5

# The sessions of the REST API and the events of their turns. An event is a row
# with the list '' and a null item.
_REST_SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_sessions (
  id          text        PRIMARY KEY,
  app         text        NOT NULL,
  user_id     text        NOT NULL,
  state       jsonb       NOT NULL DEFAULT '{}',
  create_time timestamptz NOT NULL DEFAULT now(),
  update_time timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS agent_sessions_app_user ON agent_sessions (app, user_id);
CREATE TABLE IF NOT EXISTS agent_session_items (
  session_id text   NOT NULL REFERENCES agent_sessions (id) ON DELETE CASCADE,
  list       text   NOT NULL,
  seq        bigserial,
  item       jsonb  NOT NULL,
  adk_view   jsonb,
  PRIMARY KEY (session_id, seq)
);
"""


class PostgresSessionStore:
    """A `SessionStore` over a Postgres table, created on first use.

    One row per transcript entry; the main transcript has `subpath = ''`. Its
    database also holds the REST API's sessions (see `PostgresRestSessions`).
    """

    def __init__(
        self,
        table: str = "claude_session_store",
        **connect: Any,
    ) -> None:
        """`connect` is passed to `asyncpg.create_pool` (host, user, ...)."""
        if not _IDENT_RE.match(table):
            raise ValueError(f"table {table!r} must match [A-Za-z_][A-Za-z0-9_]*")
        self._table = table
        self._connect = connect
        self._pool: asyncpg.Pool | None = None
        self._pool_loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def from_env(cls) -> PostgresSessionStore | None:
        """A store for the Cloud SQL instance in the environment, or None."""
        instance = os.environ.get("INSTANCE_CONNECTION_NAME")
        password = os.environ.get("DB_PASS")
        user = os.environ.get("DB_USER")
        database = os.environ.get("DB_NAME", "postgres")
        if not instance or not password:
            return None
        return cls(
            host=f"/cloudsql/{instance}",
            user=user or "postgres",
            password=password,
            database=database,
        )

    async def _get_pool(self) -> asyncpg.Pool:
        # A pool belongs to the event loop that created it, so a new loop
        # (e.g. `anyio.run` per turn) gets a new pool.
        loop = asyncio.get_running_loop()
        if self._pool is not None and self._pool_loop is loop:
            return self._pool
        if self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        async with self._lock:
            if self._pool is not None and self._pool_loop is loop:
                return self._pool
            if self._pool is not None:
                # Its loop is gone, so it can't be closed gracefully.
                self._pool.terminate()
            pool = await asyncpg.create_pool(
                min_size=1, max_size=POOL_SIZE, **self._connect
            )
            async with pool.acquire() as conn, conn.transaction():
                # Serializes instances that start at once: concurrent
                # CREATE TABLE IF NOT EXISTS can still collide in Postgres.
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtext($1))", self._table
                )
                await conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self._table} (
                      project_key text   NOT NULL,
                      session_id  text   NOT NULL,
                      subpath     text   NOT NULL DEFAULT '',
                      seq         bigserial,
                      entry       jsonb  NOT NULL,
                      mtime       bigint NOT NULL,
                      PRIMARY KEY (project_key, session_id, subpath, seq)
                    )
                    """
                )
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtext('agent_sessions'))"
                )
                await conn.execute(_REST_SCHEMA)
            self._pool, self._pool_loop = pool, loop
            return pool

    async def append(self, key: SessionKey, entries: list[SessionStoreEntry]) -> None:
        if not entries:
            return
        pool = await self._get_pool()
        # One multi-row INSERT per batch: atomic, and in batch order.
        await pool.execute(
            f"""
            INSERT INTO {self._table} (project_key, session_id, subpath, entry, mtime)
            SELECT $1, $2, $3, e,
                   (EXTRACT(EPOCH FROM clock_timestamp()) * 1000)::bigint
            FROM unnest($4::jsonb[]) WITH ORDINALITY AS t(e, ord)
            ORDER BY ord
            """,
            key["project_key"],
            key["session_id"],
            key.get("subpath") or "",
            [json.dumps(e) for e in entries],
        )

    async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
        pool = await self._get_pool()
        rows = await pool.fetch(
            f"""
            SELECT entry FROM {self._table}
            WHERE project_key = $1 AND session_id = $2 AND subpath = $3
            ORDER BY seq
            """,
            key["project_key"],
            key["session_id"],
            key.get("subpath") or "",
        )
        # jsonb reorders object keys; the SessionStore contract allows that.
        return [json.loads(row["entry"]) for row in rows] or None

    async def list_subkeys(self, key: SessionListSubkeysKey) -> list[str]:
        """Subagent transcripts of a session, so they are restored on resume."""
        pool = await self._get_pool()
        rows = await pool.fetch(
            f"""
            SELECT DISTINCT subpath FROM {self._table}
            WHERE project_key = $1 AND session_id = $2 AND subpath <> ''
            """,
            key["project_key"],
            key["session_id"],
        )
        return [row["subpath"] for row in rows]

    async def exists(self, key: SessionKey) -> bool:
        """Whether the key has a transcript, without loading it."""
        pool = await self._get_pool()
        return await pool.fetchval(
            f"""
            SELECT EXISTS (
              SELECT 1 FROM {self._table}
              WHERE project_key = $1 AND session_id = $2 AND subpath = $3
            )
            """,
            key["project_key"],
            key["session_id"],
            key.get("subpath") or "",
        )


class PostgresRestSessions:
    """The sessions of the REST API, in the database of a `PostgresSessionStore`.

    A session is a dict in the shape of `agent_platform_sessions.session_json`.
    A session id is unique in the database, whatever its user.
    """

    def __init__(self, store: PostgresSessionStore, agent: str) -> None:
        """`agent` is the name the sessions are stored under and report."""
        self._store = store
        self._agent = agent

    async def create(
        self, user_id: str, session_id: str, state: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Creates the session, or returns None if a session has the id."""
        pool = await self._store._get_pool()
        row = await pool.fetchrow(
            """
            INSERT INTO agent_sessions (id, app, user_id, state)
            VALUES ($1, $2, $3, $4)
            ON CONFLICT (id) DO NOTHING
            RETURNING state, EXTRACT(EPOCH FROM update_time)::float8 AS updated
            """,
            session_id,
            self._agent,
            user_id,
            json.dumps(state),
        )
        if row is None:
            return None
        return self._session(session_id, user_id, row["state"], row["updated"], [])

    async def get(self, user_id: str, session_id: str) -> dict[str, Any] | None:
        """The user's session with its events, or None if the user has none such."""
        pool = await self._store._get_pool()
        # One statement, so a delete can't land between the session and its events.
        row = await pool.fetchrow(
            """
            SELECT s.state, EXTRACT(EPOCH FROM s.update_time)::float8 AS updated,
              ARRAY(
                SELECT i.adk_view FROM agent_session_items i
                WHERE i.session_id = s.id AND i.adk_view IS NOT NULL
                ORDER BY i.seq
              ) AS views
            FROM agent_sessions s
            WHERE s.id = $1 AND s.app = $2 AND s.user_id = $3
            """,
            session_id,
            self._agent,
            user_id,
        )
        if row is None:
            return None
        views = [json.loads(view) for view in row["views"]]
        return self._session(session_id, user_id, row["state"], row["updated"], views)

    async def exists(self, user_id: str, session_id: str) -> bool:
        """Whether the user has the session."""
        pool = await self._store._get_pool()
        return await pool.fetchval(
            """
            SELECT EXISTS (
              SELECT 1 FROM agent_sessions WHERE id = $1 AND app = $2 AND user_id = $3
            )
            """,
            session_id,
            self._agent,
            user_id,
        )

    async def list_sessions(self, user_id: str) -> list[dict[str, Any]]:
        """The user's sessions, without their events."""
        pool = await self._store._get_pool()
        rows = await pool.fetch(
            """
            SELECT id, state, EXTRACT(EPOCH FROM update_time)::float8 AS updated
            FROM agent_sessions WHERE app = $1 AND user_id = $2
            ORDER BY create_time, id
            """,
            self._agent,
            user_id,
        )
        return [
            self._session(row["id"], user_id, row["state"], row["updated"], [])
            for row in rows
        ]

    async def delete(self, user_id: str, session_id: str) -> None:
        """Deletes the user's session and its events, if there is one."""
        pool = await self._store._get_pool()
        await pool.execute(
            "DELETE FROM agent_sessions WHERE id = $1 AND app = $2 AND user_id = $3",
            session_id,
            self._agent,
            user_id,
        )

    async def update_state(
        self, user_id: str, session_id: str, delta: Mapping[str, Any]
    ) -> bool:
        """Merges `delta` into the state of the user's session, if there is one.

        Returns whether the user has the session.
        """
        pool = await self._store._get_pool()
        updated = await pool.fetchval(
            """
            UPDATE agent_sessions SET state = state || $4::jsonb, update_time = now()
            WHERE id = $1 AND app = $2 AND user_id = $3
            RETURNING id
            """,
            session_id,
            self._agent,
            user_id,
            json.dumps(delta),
        )
        return updated is not None

    async def append_views(
        self, user_id: str, session_id: str, views: Sequence[Mapping[str, Any]]
    ) -> None:
        """Appends the events of a turn to the user's session, if there is one."""
        if not views:
            return
        pool = await self._store._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            session = await conn.fetchval(
                """
                UPDATE agent_sessions SET update_time = now()
                WHERE id = $1 AND app = $2 AND user_id = $3
                RETURNING id
                """,
                session_id,
                self._agent,
                user_id,
            )
            if session is None:
                return
            await conn.execute(
                """
                INSERT INTO agent_session_items (session_id, list, item, adk_view)
                SELECT $1, '', 'null'::jsonb, view
                FROM unnest($2::jsonb[]) WITH ORDINALITY AS t(view, ord)
                ORDER BY ord
                """,
                session_id,
                [json.dumps(view) for view in views],
            )

    def _session(
        self,
        session_id: str,
        user_id: str,
        state: str,
        updated: float,
        views: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        return {
            "id": session_id,
            "app_name": self._agent,
            "user_id": user_id,
            "state": json.loads(state),
            "events": [dict(view) for view in views],
            "last_update_time": updated,
        }
