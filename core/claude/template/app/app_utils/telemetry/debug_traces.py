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

"""The spans of recent turns, kept in memory for the REST API's debug routes.

Off unless `INCLUDE_DEBUG_API` is set: the routes show the spans of every
session, with its prompts and replies when span capture is on, to anyone who
can reach the server.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider

# shortcut: the last spans of one process, enough for a local debugging session.
_MAX_SPANS = 5000
_MAX_LINKS = 5000

_SESSION_KEYS = ("gen_ai.conversation.id", "session.id")
# The span attributes that name what an event came from: a model call's
# response id, a tool call's id.
_EVENT_KEYS = ("gen_ai.response.id", "gen_ai.tool.call.id", "tool.id")


class _SpanStore(SpanProcessor):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: deque[ReadableSpan] = deque(maxlen=_MAX_SPANS)

    def on_end(self, span: ReadableSpan) -> None:
        with self._lock:
            self._spans.append(span)

    def spans(self) -> list[ReadableSpan]:
        with self._lock:
            return list(self._spans)


_store = _SpanStore()
# Event id -> what the event came from, as one of the _EVENT_KEYS attributes has it.
_links: dict[str, str] = {}


def enabled() -> bool:
    return os.environ.get("INCLUDE_DEBUG_API", "").lower() in ("true", "1")


def install() -> None:
    """Keep the spans of the tracer provider, or of a new one that exports nothing."""
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(_store)


def link(event_id: str, source_id: str | None) -> None:
    """Remember that the event came from the model or tool call `source_id`."""
    if not source_id or not enabled():
        return
    if len(_links) >= _MAX_LINKS:
        del _links[next(iter(_links))]
    _links[event_id] = source_id


def session_spans(session_ids: set[str]) -> list[dict[str, Any]]:
    """The spans of the turns of a session, as ADK's server lists them.

    Args:
        session_ids: The ids the session's spans may carry.
    """
    ids = session_ids
    spans = _store.spans()
    traces = {
        span.context.trace_id
        for span in spans
        if any((span.attributes or {}).get(key) in ids for key in _SESSION_KEYS)
    }
    return [_span_json(span) for span in spans if span.context.trace_id in traces]


def event_span(event_id: str) -> dict[str, Any] | None:
    """The span of the model or tool call the event came from, as ADK's server has it."""
    source_id = _links.get(event_id)
    if source_id is None:
        return None
    for span in _store.spans():
        attributes = span.attributes or {}
        if any(attributes.get(key) == source_id for key in _EVENT_KEYS):
            context = span.context
            return {
                **dict(attributes),
                "trace_id": context.trace_id,
                "span_id": context.span_id,
            }
    return None


def _span_json(span: ReadableSpan) -> dict[str, Any]:
    return {
        "name": span.name,
        "start_time": span.start_time,
        "end_time": span.end_time,
        "trace_id": span.context.trace_id,
        "span_id": span.context.span_id,
        "parent_span_id": span.parent.span_id if span.parent else None,
        "attributes": dict(span.attributes or {}),
        "logs": [],
    }
