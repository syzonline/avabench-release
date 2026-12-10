"""Tool-call protocol and replay helpers shared by the Stage 3 code.

Verbatim copies of the helpers that Stage 3 used from the earlier action-scoring code
(`ToolProtocolAdapter`, `merge_instruction_roles`, `_append_call` and their dependencies),
kept here so that this package has no other dependency than `envtoolbench`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable

from envtoolbench.v2.agent_environment import EnvironmentCall
from envtoolbench.v2.agent_harness import HarnessConfig
from envtoolbench.v2.types import JsonObject

QWEN_PROTOCOL = "qwen3"
GRANITE_PROTOCOL = "granite-3.3"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def merge_instruction_roles(messages: Iterable[JsonObject]) -> list[JsonObject]:
    """Match the benchmark's Chat Completions system/developer normalization."""

    copied = [copy.deepcopy(item) for item in messages]
    system_parts = [
        str(item.get("content", ""))
        for item in copied
        if item.get("role") in {"system", "developer"}
    ]
    body = [item for item in copied if item.get("role") not in {"system", "developer"}]
    if system_parts:
        body.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
    return body


def _normalize_arguments(value: Any) -> str:
    if isinstance(value, str):
        parsed = json.loads(value)
    else:
        parsed = value
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def _call_id(name: str, arguments: str, generated: str) -> str:
    digest = hashlib.sha256(f"{name}\n{arguments}\n{generated}".encode()).hexdigest()
    return f"local-tool-{digest[:20]}"


@dataclass(frozen=True)
class ToolProtocolAdapter:
    protocol: str

    def template_kwargs(self) -> JsonObject:
        if self.protocol == QWEN_PROTOCOL:
            return {"enable_thinking": False}
        if self.protocol == GRANITE_PROTOCOL:
            return {"thinking": False}
        raise ValueError(f"unsupported local protocol: {self.protocol}")

    def candidate_text(self, function_name: str) -> str:
        if self.protocol == QWEN_PROTOCOL:
            return f'<tool_call>\n{{"name": "{function_name}"'
        if self.protocol == GRANITE_PROTOCOL:
            return f'<|tool_call|>[{{"name": "{function_name}"'
        raise ValueError(f"unsupported local protocol: {self.protocol}")

    def normalize_messages(self, messages: Iterable[JsonObject]) -> list[JsonObject]:
        normalized = merge_instruction_roles(messages)
        if self.protocol == QWEN_PROTOCOL:
            return normalized
        if self.protocol != GRANITE_PROTOCOL:
            raise ValueError(f"unsupported local protocol: {self.protocol}")

        converted: list[JsonObject] = []
        for message in normalized:
            item = copy.deepcopy(message)
            if item.get("role") == "assistant" and item.get("tool_calls"):
                calls = []
                for call in item["tool_calls"]:
                    function = call.get("function", {})
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    calls.append({"name": function.get("name"), "arguments": arguments})
                item = {
                    "role": "assistant",
                    "content": "<|tool_call|>" + json.dumps(calls, ensure_ascii=False),
                }
            else:
                item.pop("tool_calls", None)
                if item.get("content") is None:
                    item["content"] = ""
            converted.append(item)
        return converted

    def parse_generated_tool_call(
        self, generated: str
    ) -> tuple[tuple[JsonObject, ...], JsonObject]:
        if self.protocol == QWEN_PROTOCOL:
            opening = "<tool_call>"
            closing = "</tool_call>"
            if generated.count(opening) != 1 or generated.count(closing) != 1:
                return (), {"role": "assistant", "content": generated, "tool_calls": []}
            body = generated.split(opening, 1)[1].split(closing, 1)[0].strip()
            payload = json.loads(body)
            objects = [payload]
        elif self.protocol == GRANITE_PROTOCOL:
            marker = "<|tool_call|>"
            if marker not in generated:
                return (), {"role": "assistant", "content": generated}
            tail = generated.split(marker, 1)[1].lstrip()
            payload, _ = json.JSONDecoder().raw_decode(tail)
            objects = payload if isinstance(payload, list) else [payload]
            if len(objects) != 1:
                return (), {"role": "assistant", "content": generated}
        else:
            raise ValueError(f"unsupported local protocol: {self.protocol}")

        payload = objects[0]
        if not isinstance(payload, dict):
            return (), {"role": "assistant", "content": generated}
        name = payload.get("name")
        arguments = payload.get("arguments")
        if not isinstance(name, str) or not name:
            return (), {"role": "assistant", "content": generated}
        arguments_text = _normalize_arguments(arguments)
        call: JsonObject = {
            "id": _call_id(name, arguments_text, generated),
            "type": "function",
            "function": {"name": name, "arguments": arguments_text},
        }
        history = {
            "role": "assistant",
            "content": "",
            "tool_calls": [copy.deepcopy(call)],
        }
        return (call,), history


def _tool_call_message(
    call_id: str, operation_id: str, arguments: JsonObject
) -> JsonObject:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": operation_id,
                    "arguments": json.dumps(
                        arguments, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            }
        ],
    }


def _observation(
    call: EnvironmentCall,
    *,
    turn: int,
    harness_config: HarnessConfig,
) -> JsonObject:
    value: JsonObject = {
        "status": "success" if call.success else "error",
        "call_id": call.call_id,
        "operation_id": call.operation_id,
        "output": call.output if call.success else None,
        "error_category": call.error_category,
        "error": call.error,
        "remaining_budget": {
            "model_turns": max(harness_config.max_model_turns - turn, 0),
            "environment_calls": max(harness_config.max_environment_calls - turn, 0),
            "restarts": harness_config.max_restarts,
        },
    }
    if call.success:
        value["payload_ref"] = {"ref": call.payload_transport["issued_ref"]}
        if call.changed_resources:
            value["state_delta"] = {
                "changed_resources": list(call.changed_resources),
                "state_digest_before": call.state_digest_before,
                "state_digest_after": call.state_digest_after,
            }
    return value


def _append_call(
    messages: list[JsonObject],
    *,
    call: EnvironmentCall,
    arguments: JsonObject,
    turn: int,
    harness_config: HarnessConfig,
) -> None:
    messages.append(_tool_call_message(call.call_id, call.operation_id, arguments))
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call.call_id,
            "content": json.dumps(
                _observation(call, turn=turn, harness_config=harness_config),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        }
    )
