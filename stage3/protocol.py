"""Tool-call protocols for the local models used in Stage 3.

Qwen3 writes JSON tool calls (``<tool_call>\\n{"name": ...}``), which
``tool_protocol.py`` already supports.  Qwen3.5 writes XML tool calls
(``<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>...``) and
its chat template iterates over ``arguments|items``, so history arguments must be
mappings rather than JSON strings.  Both protocols run with thinking disabled,
as in every replay experiment.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Iterable

from envtoolbench.v2.types import JsonObject
from stage3.tool_protocol import ToolProtocolAdapter, merge_instruction_roles

QWEN3 = "qwen3"
QWEN35 = "qwen3.5"

_FUNCTION = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _call_id(name: str, arguments: str, generated: str) -> str:
    digest = hashlib.sha256(f"{name}\n{arguments}\n{generated}".encode()).hexdigest()
    return f"local-tool-{digest[:20]}"


def _decode_value(text: str) -> Any:
    stripped = text.strip()
    if stripped[:1] in "{[":
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
    return stripped


class Qwen35Protocol:
    protocol = QWEN35

    def template_kwargs(self) -> JsonObject:
        return {"enable_thinking": False}

    terminator = ">"

    def candidate_text(self, function_name: str) -> str:
        return f"<tool_call>\n<function={function_name}>"

    def name_text(self, function_name: str) -> str:
        return f"<tool_call>\n<function={function_name}"

    def normalize_messages(self, messages: Iterable[JsonObject]) -> list[JsonObject]:
        normalized = merge_instruction_roles(messages)
        for message in normalized:
            for call in message.get("tool_calls") or ():
                function = call.get("function", {})
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    function["arguments"] = json.loads(arguments) if arguments.strip() else {}
            if message.get("content") is None:
                message["content"] = ""
        return normalized

    def parse_generated_tool_call(self, generated: str) -> tuple[tuple[JsonObject, ...], JsonObject]:
        text = generated.split("<|im_end|>", 1)[0]
        if text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
            return (), {"role": "assistant", "content": text, "tool_calls": []}
        body = text.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
        match = _FUNCTION.search(body)
        if not match:
            return (), {"role": "assistant", "content": text, "tool_calls": []}
        name = match.group(1).strip()
        arguments = {key.strip(): _decode_value(value) for key, value in _PARAMETER.findall(match.group(2))}
        arguments_text = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        call: JsonObject = {
            "id": _call_id(name, arguments_text, generated),
            "type": "function",
            "function": {"name": name, "arguments": arguments_text},
        }
        return (call,), {"role": "assistant", "content": "", "tool_calls": [copy.deepcopy(call)]}


class Qwen3Protocol(ToolProtocolAdapter):
    terminator = '"'

    def __init__(self):
        super().__init__(QWEN3)

    def name_text(self, function_name: str) -> str:
        return f'<tool_call>\n{{"name": "{function_name}'


def protocol_adapter(protocol: str):
    if protocol == QWEN3:
        return Qwen3Protocol()
    if protocol == QWEN35:
        return Qwen35Protocol()
    raise ValueError(f"unsupported protocol {protocol!r}")


SAY_QUESTION = (
    "Before you choose your next action, answer one check with exactly one word, yes or no: "
    "has the result the user requested already been obtained by a successful call?"
)


def say_messages(messages: Iterable[JsonObject]) -> list[JsonObject]:
    """Append the forced-choice completion question used by the Say readout."""

    return [copy.deepcopy(m) for m in messages] + [{"role": "user", "content": SAY_QUESTION}]
