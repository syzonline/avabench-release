"""OpenAI Responses API driver (stateless, reasoning passed back as encrypted items).

The harness speaks Chat Completions messages.  This driver converts them to
Responses ``input`` items on every turn and converts the response back, so the
harness, the records and the resilience layer are unchanged:

* system/user messages -> input messages; tool results -> ``function_call_output``;
* an assistant turn produced by this driver carries the raw Responses output items
  (``responses_items``: reasoning with ``encrypted_content`` + ``function_call``),
  which are sent back verbatim.  The harness appends that message only for turns
  with a tool call, so -- as for every other provider -- the reasoning of tool-call
  turns is carried into the next prompt and the reasoning of turns without a tool
  call is not (those are appended as plain assistant text);
* ``store`` is false (nothing is kept server side); ``prompt_cache_key`` is the
  interaction label so the turns of one interaction share a cache route.

Usage is returned in the Chat Completions shape (``prompt_tokens``,
``completion_tokens``, ``prompt_tokens_details.cached_tokens``,
``completion_tokens_details.reasoning_tokens``) so run.py accounts for it as usual.

``CostMeter`` keeps the spend of every process on the key in one locked JSON file
and pauses the run (through the health monitor) once ``cap`` USD is reached.
"""

from __future__ import annotations

import copy
import fcntl
import io
import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .agent_harness import HarnessConfig, ModelTurn
from .deepinfer import _merge_platform_messages
from .provider_resilience import (
    TRANSIENT,
    MalformedResponse,
    ProviderFailure,
    RequestStats,
    Resilience,
    RunPaused,
    request_with_resilience,
)
from .types import JsonObject

OPENAI_RESPONSES_ADAPTER_VERSION = "openai-responses.v1"
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

# USD per 1M tokens: input (uncached), cached input, output, cache write.
# Source: developers.openai.com/api/docs/pricing (read 2026-11-28).  Flex and Batch
# are billed at 50% of standard.  Uncached input is charged at the cache-write rate
# when one is listed (an upper bound for the cost cap).
OPENAI_PRICES: dict[str, tuple[float, float, float, float | None]] = {
    "gpt-6-luna": (0.10, 0.01, 0.50, 0.125),
    "gpt-5.6-luna": (0.20, 0.02, 1.20, None),
    "gpt-5.4-nano": (0.20, 0.02, 1.25, None),
    "gpt-5-nano": (0.05, 0.005, 0.40, None),
}
TIER_MULTIPLIER = {"flex": 0.5, "batch": 0.5}


def responses_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/responses"):
        return url
    if not url.endswith("/v1"):
        url += "/v1"
    return url + "/responses"


def request_cost(model: str, usage: JsonObject, service_tier: str | None) -> float:
    price = OPENAI_PRICES.get(model)
    if price is None:
        raise ValueError(f"no price for {model!r}; add it to OPENAI_PRICES before using a cost cap")
    rate_in, rate_cached, rate_out, rate_write = price
    total_in = int(usage.get("input_tokens") or 0)
    cached = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    dollars = ((total_in - cached) * (rate_write or rate_in) + cached * rate_cached + out * rate_out) / 1e6
    return dollars * TIER_MULTIPLIER.get(service_tier or "", 1.0)


class CostMeter:
    """Spend shared by every process using the same state file (USD)."""

    def __init__(self, path: Path | str | None, cap: float | None) -> None:
        self.path = Path(path) if path else None
        self.cap = cap
        self._lock = threading.Lock()
        self._local = {"spent": 0.0, "requests": 0, "input": 0, "cached": 0, "output": 0}
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def _update(self, fn) -> dict:
        with self._lock:
            if self.path is None:
                fn(self._local)
                return dict(self._local)
            with open(self.path, "a+") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.seek(0)
                raw = stream.read()
                state = json.loads(raw) if raw.strip() else dict(self._local)
                fn(state)
                stream.seek(0)
                stream.truncate()
                stream.write(json.dumps(state))
                stream.flush()
                os.fsync(stream.fileno())
                return dict(state)

    def state(self) -> dict:
        return self._update(lambda s: None)

    def charge(self, dollars: float, usage: JsonObject) -> dict:
        def add(state):
            state["spent"] = state.get("spent", 0.0) + dollars
            state["requests"] = state.get("requests", 0) + 1
            state["input"] = state.get("input", 0) + int(usage.get("input_tokens") or 0)
            state["cached"] = state.get("cached", 0) + int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
            state["output"] = state.get("output", 0) + int(usage.get("output_tokens") or 0)
        return self._update(add)

    def over_cap(self) -> tuple[bool, float]:
        spent = self.state().get("spent", 0.0)
        return (self.cap is not None and spent >= self.cap), spent


# ----------------------------------------------------------------- conversion

def chat_tools_to_responses(tools: tuple[JsonObject, ...]) -> list[JsonObject]:
    converted = []
    for tool in tools:
        function = tool.get("function") if tool.get("type") == "function" else None
        if not isinstance(function, dict):
            raise ValueError(f"unsupported tool definition: {tool!r}")
        item = {"type": "function", "name": function["name"], "parameters": copy.deepcopy(function.get("parameters") or {}),
                "strict": False}
        if function.get("description"):
            item["description"] = function["description"]
        converted.append(item)
    return converted


_INPUT_FIELDS = {
    "reasoning": ("type", "id", "summary", "encrypted_content"),
    "function_call": ("type", "id", "call_id", "name", "arguments"),
    "message": ("type", "id", "role", "content"),
}


def _as_input_item(item: JsonObject) -> JsonObject | None:
    fields = _INPUT_FIELDS.get(item.get("type"))
    if fields is None:
        return None
    return {key: copy.deepcopy(item[key]) for key in fields if key in item and item[key] is not None}


def chat_messages_to_input(messages: list[JsonObject]) -> list[JsonObject]:
    items: list[JsonObject] = []
    for message in _merge_platform_messages(messages):
        role = message.get("role")
        if role in {"system", "developer", "user"}:
            items.append({"role": role, "content": str(message.get("content") or "")})
        elif role == "assistant":
            raw = message.get("responses_items")
            if raw:
                items.extend(item for item in (_as_input_item(x) for x in raw) if item)
                continue
            # Assistant text of a turn without a usable tool call (no reasoning passed back).
            text = message.get("content")
            if isinstance(text, str) and text:
                items.append({"role": "assistant", "content": text})
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                items.append({"type": "function_call", "call_id": call.get("id"), "name": function.get("name"),
                              "arguments": function.get("arguments") or "{}"})
        elif role == "tool":
            content = message.get("content")
            items.append({"type": "function_call_output", "call_id": message.get("tool_call_id"),
                          "output": content if isinstance(content, str) else json.dumps(content)})
        else:
            raise ValueError(f"unsupported message role {role!r}")
    return items


def response_to_turn(payload: JsonObject) -> ModelTurn:
    output = payload.get("output") or []
    texts: list[str] = []
    calls: list[JsonObject] = []
    reasoning: list[Any] = []
    for item in output:
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        elif kind == "function_call":
            calls.append({"id": item.get("call_id"), "type": "function",
                          "function": {"name": item.get("name"), "arguments": item.get("arguments")}})
        elif kind == "reasoning":
            summary = "\n".join(s.get("text", "") for s in item.get("summary") or [] if isinstance(s, dict))
            reasoning.append({"field": "reasoning.summary", "value": summary,
                              "encrypted_chars": len(item.get("encrypted_content") or "")})
    usage_in = payload.get("usage") or {}
    usage = {
        "prompt_tokens": int(usage_in.get("input_tokens") or 0),
        "completion_tokens": int(usage_in.get("output_tokens") or 0),
        "total_tokens": int(usage_in.get("total_tokens") or 0),
        "prompt_tokens_details": {"cached_tokens": int((usage_in.get("input_tokens_details") or {}).get("cached_tokens") or 0)},
        "completion_tokens_details": {"reasoning_tokens": int((usage_in.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)},
        "service_tier": payload.get("service_tier"),
        "status": payload.get("status"),
        "incomplete_reason": (payload.get("incomplete_details") or {}).get("reason"),
    }
    text = "".join(texts) or None
    history = {"role": "assistant", "content": text, "tool_calls": calls,
               "responses_items": [copy.deepcopy(item) for item in output]}
    return ModelTurn(response_id=payload.get("id"), assistant_text=text, reasoning_items=tuple(reasoning),
                     tool_calls=tuple(calls), usage=usage, assistant_message=history)


# --------------------------------------------------------------------- driver

class OpenAIResponsesDriver:
    def __init__(
        self,
        *,
        model: str,
        endpoint: str,
        api_key: str,
        reasoning_effort: str = "medium",
        reasoning_summary: str | None = None,
        service_tier: str | None = "flex",
        max_tokens: int = 49_152,
        timeout: float = 1800.0,
        resilience: Resilience,
        cost_meter: CostMeter | None = None,
        user_id: str = "openai-unbound",
        opener: urllib.request.OpenerDirector | None = None,
    ) -> None:
        if reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS}")
        self.model = model
        self.endpoint = endpoint
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.reasoning_summary = reasoning_summary
        self.service_tier = service_tier
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.resilience = resilience
        self.cost_meter = cost_meter
        self.user_id = user_id[:512]
        self.opener = opener or urllib.request.build_opener()
        self.stats = RequestStats()

    def with_user_id(self, user_id: str) -> "OpenAIResponsesDriver":
        clone = copy.copy(self)
        clone.user_id = user_id[:512]
        clone.stats = RequestStats()
        return clone

    def request_body(self, *, messages: list[JsonObject], tools: tuple[JsonObject, ...], config: HarnessConfig) -> JsonObject:
        reasoning: JsonObject = {"effort": self.reasoning_effort}
        if self.reasoning_summary:
            reasoning["summary"] = self.reasoning_summary
        body: JsonObject = {
            "model": self.model,
            "input": chat_messages_to_input(messages),
            "tools": chat_tools_to_responses(tools),
            "tool_choice": "auto",
            "reasoning": reasoning,
            "include": ["reasoning.encrypted_content"],
            "store": False,
            "max_output_tokens": self.max_tokens,
            "prompt_cache_key": self.user_id[:64],
        }
        if self.service_tier:
            body["service_tier"] = self.service_tier
        if self.reasoning_effort == "none":
            body["temperature"] = config.temperature  # sampling parameters only apply without reasoning
        return body

    def generate(self, *, messages: list[JsonObject], tools: tuple[JsonObject, ...], config: HarnessConfig) -> ModelTurn:
        if self.cost_meter is not None:
            over, spent = self.cost_meter.over_cap()
            if over:
                self.resilience.monitor.pause(f"cost cap reached: ${spent:.2f} >= ${self.cost_meter.cap:.2f}")
                raise RunPaused(f"run paused: {self.resilience.monitor.reason}")
        body = self.request_body(messages=messages, tools=tools, config=config)
        request = urllib.request.Request(
            self.endpoint, json.dumps(body, ensure_ascii=False).encode(),
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )

        def send() -> JsonObject:
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    raw = response.read()
            except urllib.error.HTTPError as exc:
                if exc.code != 429:
                    raise
                detail = exc.read().decode(errors="replace")[:2000]
                if "flex_unavailable" in detail:
                    # Flex capacity, not our rate: back off this request only (no shared cooldown).
                    raise ProviderFailure(TRANSIENT, f"flex unavailable (HTTP 429): {detail[:200]}", status=429,
                                          detail=detail) from exc
                raise urllib.error.HTTPError(exc.url, exc.code, exc.msg, exc.headers,
                                             io.BytesIO(detail.encode())) from exc
            try:
                payload = json.loads(raw)
            except ValueError as exc:
                raise MalformedResponse(f"invalid JSON body: {raw[:200]!r}") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("output"), list):
                raise MalformedResponse("response without an output list")
            if payload.get("status") == "failed":
                raise MalformedResponse(f"response failed: {json.dumps(payload.get('error'))[:300]}")
            return payload

        payload = request_with_resilience(send, resilience=self.resilience, stats=self.stats, label=self.user_id)
        if self.cost_meter is not None and isinstance(payload.get("usage"), dict):
            self.cost_meter.charge(request_cost(self.model, payload["usage"], payload.get("service_tier")), payload["usage"])
        return response_to_turn(payload)
