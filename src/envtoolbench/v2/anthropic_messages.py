"""Native Messages transport. Keep signed assistant blocks intact between tool calls."""

from __future__ import annotations

import copy
import json
import urllib.request

from .agent_harness import ModelTurn
from .provider_resilience import MalformedResponse, RequestStats, request_with_resilience


def messages_url(base_url):
    url = base_url.rstrip("/")
    if url.endswith("/messages"):
        return url
    return (url if url.endswith("/v1") else url + "/v1") + "/messages"


class AnthropicMessagesDriver:
    def __init__(self, *, model, endpoint, api_key, timeout, max_tokens, reasoning_effort, resilience):
        if reasoning_effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError(f"unsupported adaptive thinking effort: {reasoning_effort}")
        self.model = model
        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.resilience = resilience
        self.user_id = "anthropic-unbound"
        self.stats = RequestStats()

    def with_user_id(self, user_id):
        clone = copy.copy(self)
        clone.user_id = user_id
        clone.stats = RequestStats()
        return clone

    def request_body(self, messages, tools):
        system = []
        history = []
        for msg in messages:
            role = msg["role"]
            if role in ("system", "developer"):
                system.append(msg["content"])
                continue
            if role == "tool":
                role = "user"
                blocks = [{"type": "tool_result", "tool_use_id": msg["tool_call_id"], "content": msg["content"]}]
            elif "anthropic_blocks" in msg:
                blocks = msg["anthropic_blocks"]
            elif msg["content"]:
                blocks = [{"type": "text", "text": msg["content"]}]
            else:
                continue
            if history and history[-1]["role"] == role:
                history[-1]["content"].extend(blocks)
            else:
                history.append({"role": role, "content": list(blocks)})
        functions = [tool["function"] for tool in tools]
        return {
            "model": self.model, "system": "\n\n".join(system), "messages": history,
            "tools": [{"name": f["name"], "description": f["description"], "input_schema": f["parameters"]}
                      for f in functions],
            "tool_choice": {"type": "auto"}, "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.reasoning_effort}, "max_tokens": self.max_tokens,
        }

    def generate(self, *, messages, tools, config):
        request = urllib.request.Request(
            self.endpoint, json.dumps(self.request_body(messages, tools), ensure_ascii=False).encode(),
            {"Content-Type": "application/json", "x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
        )

        def send():
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
            if data.get("type") != "message" or not isinstance(data.get("content"), list):
                raise MalformedResponse("response without Messages content")
            return data

        payload = request_with_resilience(send, resilience=self.resilience, stats=self.stats, label=self.user_id)
        blocks = payload["content"]
        calls = tuple({"id": b["id"], "type": "function",
                       "function": {"name": b["name"], "arguments": json.dumps(b["input"], ensure_ascii=False)}}
                      for b in blocks if b["type"] == "tool_use")
        text = "".join(b["text"] for b in blocks if b["type"] == "text") or None
        reasoning = tuple({"field": b["type"], "value": b.get("thinking")} for b in blocks
                          if b["type"] in ("thinking", "redacted_thinking"))
        native = payload["usage"]
        read = native.get("cache_read_input_tokens", 0)
        write = native.get("cache_creation_input_tokens", 0)
        prompt = native["input_tokens"] + read + write
        completion = native["output_tokens"]
        usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
                 "prompt_tokens_details": {"cached_tokens": read, "cache_creation_tokens": write},
                 "provider_model": payload["model"], "stop_reason": payload["stop_reason"]}
        details = native.get("output_tokens_details") or {}
        if "thinking_tokens" in details:
            usage["completion_tokens_details"] = {"reasoning_tokens": details["thinking_tokens"]}
        return ModelTurn(response_id=payload["id"], assistant_text=text, reasoning_items=reasoning,
                         tool_calls=calls, usage=usage, assistant_message={
                             "role": "assistant", "content": text, "tool_calls": list(calls), "anthropic_blocks": blocks})
