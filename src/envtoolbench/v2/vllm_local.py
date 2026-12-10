"""Chat Completions against a self-hosted vLLM server (OpenAI-compatible).

Same transport, retry policy and record handling as ``DeepInferChatDriver``
(streaming, ``request_with_resilience``, one stats object per interaction); only
the request body differs:

* thinking is switched through the chat template (``chat_template_kwargs``),
* sampling parameters other than temperature are sent explicitly, so the run does
  not depend on the server's generation-config defaults,
* there is no platform ``user_id`` (the interaction label is used for logs only).

The served model name must equal ``--model`` (``vllm serve ... --served-model-name``).
Reasoning returned by the server's reasoning parser comes back as
``reasoning_content`` in the assistant message and is passed back in the history,
which the Qwen3.5 chat template renders for turns after the last user message.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

from .agent_harness import HarnessConfig
from .deepinfer import DeepInferChatDriver, _merge_platform_messages
from .types import JsonObject


VLLM_ADAPTER_VERSION = "vllm-chat.v1"


@dataclass(frozen=True)
class VLLMModelProfile:
    """A self-hosted model the harness supports (its "signature").

    ``model_id`` is both the harness model name and the served model name.  Sampling
    parameters other than temperature (which comes from api_settings.json) are sent
    with every request; ``serve_args`` documents how the server was started.
    """

    model_id: str
    weights: str
    revision: str
    top_p: float
    top_k: int
    serve_args: tuple[str, ...]

    def to_dict(self) -> JsonObject:
        result = asdict(self)
        result["serve_args"] = list(self.serve_args)
        return result


VLLM_MODEL_PROFILES: dict[str, VLLMModelProfile] = {
    profile.model_id: profile
    for profile in (
        VLLMModelProfile(
            "qwen3.5-27b",
            weights="Qwen/Qwen3.5-27B",
            revision="81a287ca484a5e71148f5beb7f367bb5286d70f9",
            top_p=0.95,  # the model's generation_config.json defaults
            top_k=20,
            serve_args=(
                "--served-model-name", "qwen3.5-27b", "--dtype", "bfloat16", "--language-model-only",
                "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
                "--enable-prefix-caching", "--max-model-len", "131072", "--gpu-memory-utilization", "0.95",
                "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
            ),
        ),
    )
}


def get_vllm_profile(model: str) -> VLLMModelProfile:
    try:
        return VLLM_MODEL_PROFILES[model]
    except KeyError:
        raise ValueError(
            f"unknown vLLM model {model!r}; supported models: {', '.join(VLLM_MODEL_PROFILES)}"
        ) from None


class VLLMChatDriver(DeepInferChatDriver):
    def __init__(self, *, top_p: float | None = None, top_k: int | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        profile = get_vllm_profile(self.model)
        self.top_p = profile.top_p if top_p is None else top_p
        self.top_k = profile.top_k if top_k is None else top_k

    @staticmethod
    def _check_model(model: str) -> None:
        get_vllm_profile(model)

    def request_body(
        self,
        *,
        messages: list[JsonObject],
        tools: tuple[JsonObject, ...],
        config: HarnessConfig,
    ) -> JsonObject:
        body: JsonObject = {
            "model": self.model,
            "messages": _merge_platform_messages(messages),
            "tools": copy.deepcopy(list(tools)),
            "tool_choice": "auto",
            "chat_template_kwargs": {"enable_thinking": self.thinking_mode == "enabled"},
            "temperature": config.temperature,
            "max_tokens": self.max_tokens,
            "stream": self.stream,
        }
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.top_k is not None:
            body["top_k"] = self.top_k
        if self.stream:
            body["stream_options"] = {"include_usage": True}
        return body
