from __future__ import annotations

import copy
import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

from .agent_harness import HarnessConfig, ModelTurn
from .provider_resilience import (
    MalformedResponse,
    RequestStats,
    Resilience,
    request_with_resilience,
)
from .types import JsonObject


DEEPINFER_ADAPTER_VERSION = "deepinfer-chat.v1"
DEEPINFER_DEFAULT_MAX_TOKENS = 16_384
DEEPINFER_DEFAULT_MODELS = (
    "deepseek-v4-flash",
    "glm-5.2",
    "deepseek-v4.1-flash",
    "glm-5.3",
    "minimax-m2.7",
    "minimax-m3",
    "kimi-k2.6",
)
DEEPINFER_THINKING_MODES = ("disabled", "enabled")


class DeepInferCapabilityError(RuntimeError):
    """The route responded but did not satisfy the harness protocol."""


@dataclass(frozen=True)
class DeepInferModelProfile:
    model_id: str
    disabled_temperature: float
    enabled_temperature: float
    thinking_modes: tuple[str, ...] = DEEPINFER_THINKING_MODES
    max_tokens: int = DEEPINFER_DEFAULT_MAX_TOKENS

    def temperature(self, thinking_mode: str) -> float:
        if thinking_mode not in self.thinking_modes:
            raise ValueError(
                f"{self.model_id} does not declare DeepInfer thinking mode "
                f"{thinking_mode!r}"
            )
        return (
            self.enabled_temperature
            if thinking_mode == "enabled"
            else self.disabled_temperature
        )

    def to_dict(self) -> JsonObject:
        result = asdict(self)
        result["thinking_modes"] = list(self.thinking_modes)
        return result


DEEPINFER_MODEL_PROFILES: dict[str, DeepInferModelProfile] = {
    profile.model_id: profile
    for profile in (
        DeepInferModelProfile("deepseek-v4-flash", 0.0, 0.0),
        DeepInferModelProfile("glm-5.2", 0.0, 0.0),
        # Paper runs: the routes serving the paper's two API models were replaced
        # by these versions; same temperatures as their predecessors.
        DeepInferModelProfile("deepseek-v4.1-flash", 0.0, 0.0),
        DeepInferModelProfile("glm-5.3", 0.0, 0.0),
        DeepInferModelProfile("minimax-m2.7", 1.0, 1.0),
        DeepInferModelProfile("minimax-m3", 1.0, 1.0),
        DeepInferModelProfile("kimi-k2.6", 0.6, 1.0),
    )
}


def get_deepinfer_profile(model_id: str) -> DeepInferModelProfile:
    try:
        return DEEPINFER_MODEL_PROFILES[model_id]
    except KeyError as exc:
        supported = ", ".join(DEEPINFER_MODEL_PROFILES)
        raise ValueError(
            f"unknown DeepInfer model {model_id!r}; supported models: {supported}"
        ) from exc


def deepinfer_profile_manifest() -> JsonObject:
    return {
        "adapter_version": DEEPINFER_ADAPTER_VERSION,
        "models": [
            DEEPINFER_MODEL_PROFILES[model_id].to_dict()
            for model_id in DEEPINFER_DEFAULT_MODELS
        ],
    }


def deepinfer_chat_completions_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if not url.endswith("/v1"):
        url += "/v1"
    return url + "/chat/completions"


def deepinfer_models_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    if not url.endswith("/v1"):
        url += "/v1"
    return url + "/models"


def _merge_platform_messages(messages: list[JsonObject]) -> list[JsonObject]:
    system_parts = [
        str(item["content"])
        for item in messages
        if item.get("role") in {"system", "developer"}
    ]
    chat_messages = [
        copy.deepcopy(item)
        for item in messages
        if item.get("role") not in {"system", "developer"}
    ]
    if system_parts:
        chat_messages.insert(
            0,
            {"role": "system", "content": "\n\n".join(system_parts)},
        )
    return chat_messages


_THINKING_TAGS = (
    ("<mm:think>", "</mm:think>"),
    ("<think>", "</think>"),
)


def split_embedded_thinking(content: str) -> tuple[str, str]:
    if not any(start in content or end in content for start, end in _THINKING_TAGS):
        return content, ""
    visible: list[str] = []
    reasoning: list[str] = []
    cursor = 0
    while cursor < len(content):
        match: tuple[int, str, str] | None = None
        for start, end in _THINKING_TAGS:
            index = content.find(start, cursor)
            if index >= 0 and (match is None or index < match[0]):
                match = (index, start, end)
        if match is None:
            visible.append(content[cursor:])
            break
        index, start, end = match
        visible.append(content[cursor:index])
        reasoning_start = index + len(start)
        reasoning_end = content.find(end, reasoning_start)
        if reasoning_end < 0:
            reasoning.append(content[reasoning_start:])
            cursor = len(content)
            break
        reasoning.append(content[reasoning_start:reasoning_end])
        cursor = reasoning_end + len(end)
    return "".join(visible).strip(), "\n".join(
        item.strip() for item in reasoning if item.strip()
    )


def _request_json(
    *,
    opener: urllib.request.OpenerDirector,
    request: urllib.request.Request,
    timeout: float,
    retries: int,
    retry_backoff_base: float = 1.0,
    retry_backoff_max: float = 30.0,
    provider_name: str = "DeepInfer",
) -> JsonObject:
    if retries < 0:
        raise ValueError("retries must be non-negative")
    if retry_backoff_base < 0 or retry_backoff_max < 0:
        raise ValueError("retry backoff values must be non-negative")
    if retry_backoff_max < retry_backoff_base:
        raise ValueError("retry_backoff_max must be >= retry_backoff_base")
    for attempt in range(retries + 1):
        try:
            with opener.open(request, timeout=timeout) as response:
                payload = json.load(response)
            if not isinstance(payload, dict):
                raise RuntimeError(f"{provider_name} returned a non-object response")
            return payload
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:2000]
            retryable = exc.code in {408, 409, 429, 500, 502, 503, 504}
            if attempt == retries or not retryable:
                raise RuntimeError(f"{provider_name} HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError(f"{provider_name} network error: {exc}") from exc
        time.sleep(min(retry_backoff_base * (2**attempt), retry_backoff_max))
    raise RuntimeError(f"{provider_name} returned no response")


def _read_stream(
    opener: urllib.request.OpenerDirector,
    request: urllib.request.Request,
    idle_timeout: float,
    deadline: float | None,
) -> JsonObject:
    """Read an SSE chat completion and return it in the non-streamed shape.

    The socket timeout bounds the silence between chunks.  A stream that ends
    without ``[DONE]`` or a finish reason, or that carries an error object, is a
    MalformedResponse (retried as transient).
    """
    started = time.time()
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, JsonObject] = {}
    finish_reason = None
    usage = None
    meta: JsonObject = {}
    done = False
    with opener.open(request, timeout=idle_timeout) as response:
        for raw in response:
            if deadline is not None and time.time() - started > deadline:
                raise MalformedResponse(f"stream exceeded the request deadline of {deadline:.0f} s")
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            try:
                chunk = json.loads(data)
            except ValueError as exc:
                raise MalformedResponse(f"invalid stream chunk: {data[:200]!r}") from exc
            if chunk.get("error"):
                raise MalformedResponse(f"error in stream: {json.dumps(chunk['error'])[:300]}")
            for key in ("id", "model", "created"):
                if key in chunk and key not in meta:
                    meta[key] = chunk[key]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    content.append(delta["content"])
                for key in ("reasoning_content", "reasoning"):
                    if isinstance(delta.get(key), str):
                        reasoning.append(delta[key])
                for item in delta.get("tool_calls") or []:
                    slot = calls.setdefault(
                        int(item.get("index", 0)),
                        {"id": None, "type": "function", "function": {"name": None, "arguments": ""}},
                    )
                    if item.get("id"):
                        slot["id"] = item["id"]
                    if item.get("type"):
                        slot["type"] = item["type"]
                    function = item.get("function") or {}
                    if function.get("name"):
                        slot["function"]["name"] = function["name"]
                    if isinstance(function.get("arguments"), str):
                        slot["function"]["arguments"] += function["arguments"]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    if not done and finish_reason is None:
        raise MalformedResponse("stream ended before completion")
    message: JsonObject = {
        "role": "assistant",
        "content": "".join(content) or None,
        "refusal": None,
        "annotations": None,
        "audio": None,
        "function_call": None,
        "tool_calls": [calls[index] for index in sorted(calls)],
        "reasoning_content": "".join(reasoning) or None,
    }
    return {
        **meta,
        "object": "chat.completion",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage,
        "streamed": True,
    }


class DeepInferChatDriver:
    """DeepInfer's documented OpenAI-compatible Chat Completions protocol."""

    def __init__(
        self,
        *,
        model: str,
        endpoint: str,
        api_key: str,
        thinking_mode: str,
        max_tokens: int = DEEPINFER_DEFAULT_MAX_TOKENS,
        user_id: str = "deepinfer-unbound",
        timeout: float = 180.0,
        opener: urllib.request.OpenerDirector | None = None,
        provider_retries: int = 2,
        resilience: Resilience | None = None,
        stream: bool = False,
        request_deadline: float | None = None,
    ) -> None:
        self._check_model(model)
        if thinking_mode not in DEEPINFER_THINKING_MODES:
            raise ValueError(
                "DeepInfer thinking mode must be 'disabled' or 'enabled'"
            )
        if max_tokens < 1:
            raise ValueError("DeepInfer max_tokens must be positive")
        self.model = model
        self.endpoint = endpoint
        self.api_key = api_key
        self.thinking_mode = thinking_mode
        self.max_tokens = max_tokens
        self.user_id = self._normalize_user_id(user_id)
        self.timeout = timeout
        self.opener = opener or urllib.request.build_opener()
        self.provider_retries = provider_retries
        # With ``resilience`` every request goes through the shared rate gate and
        # retry policy; ``stats`` accounts for this driver instance (one per
        # interaction when created through ``with_user_id``).
        self.resilience = resilience
        self.stats = RequestStats()
        # Streaming changes only the transport: the assembled message has the same
        # fields as a non-streamed one.  ``timeout`` then bounds the silence between
        # chunks and ``request_deadline`` the whole request.
        self.stream = stream
        self.request_deadline = request_deadline
        if stream and resilience is None:
            raise ValueError("streaming requires the resilience layer")

    @staticmethod
    def _check_model(model: str) -> None:
        get_deepinfer_profile(model)

    @staticmethod
    def _normalize_user_id(value: str) -> str:
        if len(value) <= 512:
            return value
        suffix = hashlib.sha256(value.encode()).hexdigest()
        return value[: 512 - len(suffix) - 1] + ":" + suffix

    def with_user_id(self, user_id: str) -> DeepInferChatDriver:
        # Same settings, transport and shared resilience; fresh per-interaction stats.
        clone = copy.copy(self)
        clone.user_id = self._normalize_user_id(user_id)
        clone.stats = RequestStats()
        return clone

    def request_body(
        self,
        *,
        messages: list[JsonObject],
        tools: tuple[JsonObject, ...],
        config: HarnessConfig,
    ) -> JsonObject:
        body = {
            "model": self.model,
            "messages": _merge_platform_messages(messages),
            "tools": copy.deepcopy(list(tools)),
            "tool_choice": "auto",
            "thinking": {"type": self.thinking_mode},
            "temperature": config.temperature,
            "max_tokens": self.max_tokens,
            "stream": self.stream,
            "user_id": self.user_id,
        }
        if self.stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def generate(
        self,
        *,
        messages: list[JsonObject],
        tools: tuple[JsonObject, ...],
        config: HarnessConfig,
    ) -> ModelTurn:
        body = self.request_body(messages=messages, tools=tools, config=config)
        request = urllib.request.Request(
            self.endpoint,
            json.dumps(body, ensure_ascii=False).encode(),
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        if self.resilience is None:
            provider = _request_json(
                opener=self.opener,
                request=request,
                timeout=self.timeout,
                retries=self.provider_retries,
            )
            choices = provider.get("choices", [])
            if not choices or not isinstance(choices[0].get("message"), dict):
                raise RuntimeError("DeepInfer returned no assistant message")
        elif self.stream:
            def send() -> JsonObject:
                return _read_stream(self.opener, request, self.timeout, self.request_deadline)

            provider = request_with_resilience(
                send, resilience=self.resilience, stats=self.stats, label=self.user_id
            )
        else:
            def send() -> JsonObject:
                with self.opener.open(request, timeout=self.timeout) as response:
                    raw = response.read()
                try:
                    payload = json.loads(raw)
                except ValueError as exc:
                    raise MalformedResponse(f"invalid JSON body: {raw[:200]!r}") from exc
                if not isinstance(payload, dict):
                    raise MalformedResponse("non-object response")
                found = payload.get("choices") or []
                if not found or not isinstance(found[0].get("message"), dict):
                    raise MalformedResponse("DeepInfer returned no assistant message")
                return payload

            provider = request_with_resilience(
                send, resilience=self.resilience, stats=self.stats, label=self.user_id
            )
        message = provider["choices"][0]["message"]
        calls = tuple(
            {
                "id": item.get("id"),
                "type": "function",
                "function": {
                    "name": item.get("function", {}).get("name"),
                    "arguments": item.get("function", {}).get("arguments"),
                },
            }
            for item in message.get("tool_calls", [])
            if item.get("type") == "function"
            and isinstance(item.get("function"), dict)
        )
        reasoning: list[Any] = []
        for key in ("reasoning_content", "reasoning", "reasoning_details"):
            if message.get(key) is not None:
                reasoning.append(
                    {"field": key, "value": copy.deepcopy(message[key])}
                )
        if provider.get("reasoning") is not None:
            reasoning.append(
                {
                    "field": "response.reasoning",
                    "value": copy.deepcopy(provider["reasoning"]),
                }
            )
        content = message.get("content")
        visible_content = content if isinstance(content, str) else None
        if isinstance(content, str):
            visible_content, embedded = split_embedded_thinking(content)
            if embedded:
                reasoning.append(
                    {"field": "content.thinking_tags", "value": embedded}
                )
        history_message = copy.deepcopy(message)
        history_message.setdefault("role", "assistant")
        return ModelTurn(
            response_id=provider.get("id"),
            assistant_text=visible_content,
            reasoning_items=tuple(reasoning),
            tool_calls=calls,
            usage=(
                provider.get("usage")
                if isinstance(provider.get("usage"), dict)
                else None
            ),
            assistant_message=history_message,
        )


def _reasoning_locations(message: JsonObject) -> list[str]:
    locations: list[str] = []
    for key in ("reasoning_content", "reasoning", "reasoning_details"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            locations.append(key)
        elif isinstance(value, (list, dict)) and value:
            locations.append(key)
    content = message.get("content")
    if isinstance(content, str):
        _, embedded = split_embedded_thinking(content)
        if embedded:
            locations.append("content.thinking_tags")
    return locations


def probe_deepinfer_capability(
    *,
    model: str,
    base_url: str,
    api_key: str,
    thinking_mode: str,
    opener: urllib.request.OpenerDirector,
    timeout: float = 60.0,
    retries: int = 1,
) -> JsonObject:
    profile = get_deepinfer_profile(model)
    models_request = urllib.request.Request(
        deepinfer_models_url(base_url),
        headers={"Authorization": f"Bearer {api_key}"},
    )
    models_payload = _request_json(
        opener=opener,
        request=models_request,
        timeout=timeout,
        retries=retries,
    )
    model_ids = {
        str(item.get("id"))
        for item in models_payload.get("data", [])
        if isinstance(item, dict) and item.get("id")
    }
    if model not in model_ids:
        return {
            "status": "unsupported",
            "adapter_version": DEEPINFER_ADAPTER_VERSION,
            "model": model,
            "thinking_mode": thinking_mode,
            "route_listed": False,
            "available_model_ids": sorted(model_ids),
            "reason": "model is not listed by DeepInfer /v1/models",
        }

    tool = {
        "type": "function",
        "function": {
            "name": "deepinfer_capability_probe",
            "description": "Return the supplied probe token.",
            "parameters": {
                "type": "object",
                "properties": {"token": {"type": "string"}},
                "required": ["token"],
                "additionalProperties": False,
            },
        },
    }
    user_id = f"deepinfer-preflight:{model}:{thinking_mode}"
    first_body: JsonObject = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Call the available probe tool exactly once.",
            },
            {
                "role": "user",
                "content": (
                    "Analyze the request and call deepinfer_capability_probe "
                    "with token 'ok'."
                ),
            },
        ],
        "tools": [tool],
        "tool_choice": "auto",
        "thinking": {"type": thinking_mode},
        "temperature": profile.temperature(thinking_mode),
        "max_tokens": profile.max_tokens,
        "stream": False,
        "user_id": user_id,
    }
    endpoint = deepinfer_chat_completions_url(base_url)

    def post(body: JsonObject) -> JsonObject:
        request = urllib.request.Request(
            endpoint,
            json.dumps(body, ensure_ascii=False).encode(),
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        return _request_json(
            opener=opener,
            request=request,
            timeout=timeout,
            retries=retries,
        )

    first = post(first_body)
    first_choices = first.get("choices", [])
    if not first_choices or not isinstance(
        first_choices[0].get("message"), dict
    ):
        raise DeepInferCapabilityError(
            "DeepInfer preflight returned no first assistant message"
        )
    assistant = first_choices[0]["message"]
    calls = assistant.get("tool_calls", [])
    if (
        len(calls) != 1
        or not calls[0].get("id")
        or calls[0].get("function", {}).get("name")
        != "deepinfer_capability_probe"
    ):
        raise DeepInferCapabilityError(
            "DeepInfer preflight did not return exactly one valid tool call"
        )
    arguments = calls[0].get("function", {}).get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise DeepInferCapabilityError(
                "DeepInfer preflight returned invalid JSON tool arguments"
            ) from exc
    if not isinstance(arguments, dict):
        raise DeepInferCapabilityError(
            "DeepInfer preflight returned non-object tool arguments"
        )

    second_body = {
        **first_body,
        "messages": [
            *first_body["messages"],
            copy.deepcopy(assistant),
            {
                "role": "tool",
                "tool_call_id": calls[0]["id"],
                "content": json.dumps(
                    {"status": "success", "token": "ok"},
                    separators=(",", ":"),
                ),
            },
        ],
        "tool_choice": "none",
    }
    second = post(second_body)
    second_choices = second.get("choices", [])
    if not second_choices or not isinstance(
        second_choices[0].get("message"), dict
    ):
        raise DeepInferCapabilityError(
            "DeepInfer preflight returned no follow-up message"
        )

    first_reasoning_locations = _reasoning_locations(assistant)
    second_reasoning_locations = _reasoning_locations(
        second_choices[0]["message"]
    )
    reasoning_observed = bool(
        first_reasoning_locations or second_reasoning_locations
    )
    effective_models = [
        value
        for value in (first.get("model"), second.get("model"))
        if isinstance(value, str) and value
    ]
    model_matches = len(effective_models) == 2 and all(
        value.casefold() == model.casefold()
        for value in effective_models
    )
    mode_respected = not (
        thinking_mode == "disabled" and reasoning_observed
    )
    status = "passed" if model_matches and mode_respected else "incompatible"
    reason = None
    if not model_matches:
        reason = "DeepInfer response model does not match requested model"
    elif not mode_respected:
        reason = "reasoning was observed while thinking was disabled"
    return {
        "status": status,
        "adapter_version": DEEPINFER_ADAPTER_VERSION,
        "model": model,
        "thinking_mode": thinking_mode,
        "route_listed": True,
        "tool_call": True,
        "multi_turn_tool_history": True,
        "reasoning_observed": reasoning_observed,
        "reasoning_locations": {
            "tool_call_turn": first_reasoning_locations,
            "follow_up_turn": second_reasoning_locations,
        },
        "mode_respected": mode_respected,
        "effective_models": effective_models,
        "temperature": profile.temperature(thinking_mode),
        "max_tokens": profile.max_tokens,
        "reason": reason,
    }
