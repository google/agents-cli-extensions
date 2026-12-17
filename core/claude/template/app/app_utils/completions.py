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

"""Prompt-response logging for model calls (completion hook and GenAI events).

Runs when Cloud telemetry export is enabled and either
`OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK` resolves an active hook or
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` enables span or event capture.
A call's logged inputs cover only the current turn, not earlier ones.
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

from claude_agent_sdk import (
    ClaudeAgentOptions,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)
from opentelemetry import trace
from opentelemetry._logs import LogRecord
from opentelemetry.util.genai.completion_hook import (
    CompletionHook,
    load_completion_hook,
)
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    FunctionToolDefinition,
    InputMessage,
    MessagePart,
    OutputMessage,
    TextPart,
    ToolCallRequestPart,
    ToolCallResponsePart,
    ToolDefinition,
)
from opentelemetry.util.genai.utils import gen_ai_json_dumps

from app.app_utils import telemetry
from app.app_utils.telemetry import config
from app.app_utils.telemetry.subagent_spans import SubagentSpans
from app.app_utils.tool_declarations import (
    ToolDeclaration,
    list_tool_declarations,
    subagent_tool_declarations,
)
from app.app_utils.turn_events import (
    Event,
    ModelCallEnded,
    SubagentPrompt,
    ToolCallEnded,
    system_prompt_text,
)

EVENT_NAME = "gen_ai.client.inference.operation.details"


class PromptLog:
    """Logs each model call of one turn, with the inputs that led to it."""

    def __init__(
        self,
        hook: CompletionHook,
        tracer: trace.Tracer,
        prompt: str,
        options: ClaudeAgentOptions,
        session_id: str,
        agent_name: Callable[[str | None], str],
        subagent_spans: SubagentSpans,
        *,
        mode: ContentCapturingMode | None = None,
    ) -> None:
        self._hook = hook
        self._tracer = tracer
        self._mode = config.capture_mode() if mode is None else mode
        self._emits_events = _is_active_hook(hook) or self._mode in (
            ContentCapturingMode.EVENT_ONLY,
            ContentCapturingMode.SPAN_AND_EVENT,
        )
        self._options = options
        self._tools = list_tool_declarations(options)
        self._system = _system_instruction(options.system_prompt)
        self._attributes = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "gcp.vertex_ai",
            # OpenTelemetry's conversation is the Claude session.
            "gen_ai.conversation.id": session_id,
        }
        # Per agent: the messages of earlier calls, and those since the last call.
        self._history: dict[str | None, list[InputMessage]] = {}
        self._new: dict[str | None, list[InputMessage]] = {
            None: [InputMessage(role="user", parts=[TextPart(content=prompt)])]
        }
        # Per agent: the SDK message the last tool result in _new came in.
        self._results_from: dict[str | None, int] = {}
        self._agent_name = agent_name
        self._subagent_spans = subagent_spans

    def handle(self, event: Event) -> None:
        try:
            if isinstance(event, ModelCallEnded):
                self._log(event)
            elif isinstance(event, ToolCallEnded):
                self._add_result(event)
            elif isinstance(event, SubagentPrompt):
                self._new.setdefault(event.agent, []).append(
                    InputMessage(role="user", parts=[TextPart(content=event.text)])
                )
        except Exception:  # logging must never fail a turn
            logging.warning("Couldn't log a model call", exc_info=True)

    def _add_result(self, event: ToolCallEnded) -> None:
        part = ToolCallResponsePart(
            response=_response(event.content, event.is_error), id=event.id
        )
        new = self._new.setdefault(event.agent, [])
        if new and self._results_from.get(event.agent) == event.message_index:
            new[-1].parts.append(part)
        else:
            new.append(InputMessage(role="tool", parts=[part]))
        self._results_from[event.agent] = event.message_index

    def _log(self, event: ModelCallEnded) -> None:
        agent = event.agent
        history = self._history.setdefault(agent, [])
        history.extend(self._new.pop(agent, []))
        self._results_from.pop(agent, None)
        inputs = list(history)
        parts = _parts(event.blocks)
        outputs = [OutputMessage(role="assistant", parts=parts)]
        system_instruction = self._system if agent is None else []
        history.append(InputMessage(role="assistant", parts=parts))

        subagent = (
            self._subagent_spans.subagent_span(agent) if agent is not None else None
        )
        agent_name = self._agent_name(agent)
        tools = _tool_definitions(
            self._tools
            if agent is None
            else subagent_tool_declarations(self._options, agent_name, self._tools)
        )
        span = self._tracer.start_span(
            f"chat {event.model}",
            context=trace.set_span_in_context(subagent)
            if subagent is not None
            else None,
            kind=trace.SpanKind.CLIENT,
            start_time=event.started_ns,
        )
        attributes: dict[str, Any] = {
            **self._attributes,
            "gen_ai.request.model": event.model,
            "gen_ai.response.model": event.model,
            "gen_ai.agent.name": agent_name,
        }
        if event.message_id:
            attributes["gen_ai.response.id"] = event.message_id
        if event.stop_reason:
            attributes["gen_ai.response.finish_reasons"] = [event.stop_reason]
        for key in ("input_tokens", "output_tokens"):
            if event.usage.get(key) is not None:
                attributes[f"gen_ai.usage.{key}"] = event.usage[key]
        if event.error:
            attributes["error.type"] = event.error
            span.set_status(trace.Status(trace.StatusCode.ERROR, event.error))
        try:
            span.set_attributes(
                {
                    **attributes,
                    **_content_attributes(
                        inputs,
                        outputs,
                        system_instruction,
                        tools,
                        for_span=True,
                        mode=self._mode,
                    ),
                }
            )
            record = None
            if self._emits_events:
                record = LogRecord(
                    attributes={
                        "event.name": EVENT_NAME,
                        **attributes,
                        **_content_attributes(
                            inputs,
                            outputs,
                            system_instruction,
                            tools,
                            for_span=False,
                            mode=self._mode,
                        ),
                    },
                    context=trace.set_span_in_context(span),
                )
            self._hook.on_completion(
                inputs=inputs,
                outputs=outputs,
                system_instruction=system_instruction,
                tool_definitions=tools or None,
                span=span,
                log_record=record,
            )
            if record is not None:
                telemetry.emit_event(record)
        finally:
            span.end()


def start_turn(
    prompt: str,
    options: ClaudeAgentOptions,
    session_id: str,
    agent_name: Callable[[str | None], str],
    subagent_spans: SubagentSpans,
) -> PromptLog | None:
    """A recorder for one turn's model calls, or None when logging is off."""
    if not config.cloud_export_enabled():
        return None
    hook = _current_hook()
    mode = config.capture_mode()
    if not _is_active_hook(hook) and mode is ContentCapturingMode.NO_CONTENT:
        return None
    return PromptLog(
        hook,
        trace.get_tracer(__name__),
        prompt,
        options,
        session_id,
        agent_name,
        subagent_spans,
        mode=mode,
    )


def _system_instruction(system_prompt: Any) -> list[MessagePart]:
    """The system prompt the model got; with a preset, only what it appends."""
    text = system_prompt_text(system_prompt)
    return [TextPart(content=text)] if text else []


def _response(content: Any, is_error: bool) -> dict[str, Any]:
    """A tool result as an object: the Console's viewer rejects other shapes."""
    if isinstance(content, list) and all(
        isinstance(item, dict) and item.get("type") == "text" for item in content
    ):
        content = "".join(item.get("text", "") for item in content)
    return {"error" if is_error else "result": content}


def _parts(blocks: tuple[Any, ...]) -> list[MessagePart]:
    parts: list[MessagePart] = []
    for block in blocks:
        if isinstance(block, TextBlock):
            parts.append(TextPart(content=block.text))
        elif isinstance(block, ThinkingBlock):
            # As text: the Console's message viewer rejects "reasoning" parts.
            parts.append(TextPart(content=block.thinking))
        elif isinstance(block, ToolUseBlock):
            parts.append(
                ToolCallRequestPart(arguments=block.input, name=block.name, id=block.id)
            )
    return parts


def _tool_definitions(tools: Sequence[ToolDeclaration]) -> list[ToolDefinition]:
    return [
        FunctionToolDefinition(
            name=tool["name"],
            description=tool.get("description"),
            parameters=tool.get("parameters"),
        )
        for tool in tools
    ]


def _content_attributes(
    inputs: Sequence[InputMessage],
    outputs: Sequence[OutputMessage],
    system_instruction: Sequence[MessagePart],
    tools: Sequence[ToolDefinition],
    *,
    for_span: bool,
    mode: ContentCapturingMode,
) -> dict[str, Any]:
    allowed = (
        (ContentCapturingMode.SPAN_ONLY, ContentCapturingMode.SPAN_AND_EVENT)
        if for_span
        else (ContentCapturingMode.EVENT_ONLY, ContentCapturingMode.SPAN_AND_EVENT)
    )
    if mode not in allowed:
        return {}
    result: dict[str, Any] = {}
    for key, items in (
        ("gen_ai.input.messages", inputs),
        ("gen_ai.output.messages", outputs),
        ("gen_ai.system_instructions", system_instruction),
        ("gen_ai.tool.definitions", tools),
    ):
        if items:
            dicts = [asdict(item) for item in items]
            result[key] = gen_ai_json_dumps(dicts) if for_span else dicts
    return result


def _current_hook() -> CompletionHook:
    return _hook(
        os.environ.get("OTEL_INSTRUMENTATION_GENAI_COMPLETION_HOOK", ""),
        os.environ.get("OTEL_INSTRUMENTATION_GENAI_UPLOAD_BASE_PATH", ""),
        os.environ.get("OTEL_INSTRUMENTATION_GENAI_UPLOAD_FORMAT", ""),
    )


@functools.cache
def _hook(hook_name: str, base_path: str, upload_format: str) -> CompletionHook:
    # Keyed on the upload env vars so one hook (and its upload thread) is reused
    # per configuration while still picking up environment changes.
    del hook_name, base_path, upload_format
    return load_completion_hook()


def _is_active_hook(hook: CompletionHook) -> bool:
    return type(getattr(hook, "_wrapped", hook)).__name__ != "_NoOpCompletionHook"
