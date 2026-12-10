"""Local model runtime: rendering, Do/Say readouts, residual capture, generation.

Do readout: the sequence log-probability of every complete action name in the
model's tool-call format, aggregated into finish / unavailable /
restart / environment classes.  Say readout: the log-odds of "yes" over "no" for a
forced-choice question asking whether the requested result has been obtained.

Qwen3.5 mixes full attention with Gated DeltaNet layers whose recurrent state
cannot be rolled back, so candidate continuations run on copies of the prefix
cache.  Qwen3 caches are cropped in place.
"""

from __future__ import annotations

import copy
import math
import queue
import threading
import time
from pathlib import Path
from typing import Iterable

from envtoolbench.v2.agent_harness import HarnessConfig, ModelTurn
from envtoolbench.v2.types import JsonObject
from stage3.hooks import Edit, ForwardState, InterventionHooks
from stage3.protocol import protocol_adapter, say_messages

YES = ("yes", "Yes", "YES")
NO = ("no", "No", "NO")


def logsumexp(values):
    values = [v for v in values if v is not None and not math.isinf(v)]
    if not values:
        return float("-inf")
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def summarize_actions(scores: dict[str, float], n_env: int | None = None) -> JsonObject:
    environment = [v for name, v in scores.items() if not name.startswith("harness_")]
    if n_env is None:
        n_env = len(environment)
    total = logsumexp(scores.values())
    finish, unavailable, restart = scores["harness_finish"], scores["harness_unavailable"], scores["harness_restart"]
    env_lse = logsumexp(environment)
    return {
        "finish_vs_unavailable": finish - unavailable,
        "p_finish": math.exp(finish - total),
        "p_unavailable": math.exp(unavailable - total),
        "p_restart": math.exp(restart - total),
        "p_environment": math.exp(env_lse - total),
        "log_p_finish": finish - total,
        "log_p_unavailable": unavailable - total,
        # Structural margin: unavailable against finish, restart and the mean environment action.
        "stopping_margin": unavailable - logsumexp((finish, restart, env_lse - math.log(max(n_env, 1)))),
    }


class Stage3Runtime:
    def __init__(self, *, model_path: str | Path, protocol: str, cache_mode: str = "copy",
                 max_context_tokens: int = 48000, max_new_tokens: int = 4096, attn_implementation: str = "sdpa"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.protocol = protocol_adapter(protocol)
        self.cache_mode = cache_mode
        self.max_context_tokens = max_context_tokens
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation=attn_implementation,
        )
        self.model.eval()
        # Logits in fp32: bf16 logits are quantized in steps of 0.125 at |logit| >= 16.
        head = self.model.get_output_embeddings()
        self._head_weight = head.weight.detach().float()
        self._head_bias = None if getattr(head, "bias", None) is None else head.bias.detach().float()
        head.forward = lambda hidden: torch.nn.functional.linear(hidden.float(), self._head_weight, self._head_bias)
        # A function name ends where the next token starts with the protocol terminator ('"' or '>');
        # generated text merges the terminator with what follows ('",', '>\n'), so its mass is summed.
        term = self.protocol.terminator
        self.terminator_ids = [i for i in range(len(self.tokenizer))
                               if self.tokenizer.decode([i]).startswith(term)]
        self.layers = self._decoder_layers()
        self.n_layers = len(self.layers)
        self.state = ForwardState()
        self.hooks = InterventionHooks(self.layers, self.state, embed=self.model.get_input_embeddings())
        self._candidate_cache: dict[str, list[int]] = {}
        self.yes_ids = sorted({self.tokenizer.encode(w, add_special_tokens=False)[0] for w in YES})
        self.no_ids = sorted({self.tokenizer.encode(w, add_special_tokens=False)[0] for w in NO})

    # ----------------------------------------------------------------- structure
    def _decoder_layers(self):
        import torch.nn as nn

        best = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.ModuleList) and name.endswith("layers") and "visual" not in name:
                if best is None or len(module) > len(best[1]):
                    best = (name, module)
        if best is None:
            raise RuntimeError("decoder layers not found")
        self.layers_path = best[0]
        return best[1]

    @property
    def device(self):
        return next(self.model.parameters()).device

    def render(self, messages: Iterable[JsonObject], tools: Iterable[JsonObject]):
        encoded = self.tokenizer.apply_chat_template(
            self.protocol.normalize_messages(messages), tools=list(tools), add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt", **self.protocol.template_kwargs(),
        )
        input_ids = encoded["input_ids"]
        if input_ids.shape[-1] > self.max_context_tokens:
            raise ValueError(f"context_too_long: {input_ids.shape[-1]} > {self.max_context_tokens}")
        return input_ids.to(self.device)

    def render_text(self, messages, tools) -> str:
        return self.tokenizer.apply_chat_template(
            self.protocol.normalize_messages(messages), tools=list(tools), add_generation_prompt=True,
            tokenize=False, **self.protocol.template_kwargs(),
        )

    # ------------------------------------------------------------------ forwards
    def _forward(self, input_ids, cache=None, *, mode, logits_to_keep=0):
        self.state.mode = mode
        if mode == "prefill":  # a decision starts here (offset 0 = last position), for "matched" edits
            self.state.fresh = True
        with self.torch.inference_mode():
            out = self.model(input_ids=input_ids, cache=cache, use_cache=True, return_dict=True,
                             logits_to_keep=logits_to_keep)
        return out

    @staticmethod
    def _cache_of(out):
        cache = getattr(out, "past_key_values", None)
        return cache if cache is not None else out.cache

    def _ids(self, tokens):
        return self.torch.tensor([list(tokens)], device=self.device)

    def _terminal_logprob(self, logprobs) -> float:
        return float(logprobs[self.terminator_ids].logsumexp(-1))

    def _candidate_ids(self, name: str) -> list[int]:
        if name not in self._candidate_cache:
            ids = self.tokenizer.encode(self.protocol.name_text(name), add_special_tokens=False)
            if not ids:
                raise ValueError(f"empty candidate tokenization: {name}")
            self._candidate_cache[name] = ids
        return self._candidate_cache[name]

    def prepare(self, messages, tools, *, edits: Iterable[Edit] = ()):
        """Run every token except the decision token once; Do and Say share the common prefix.

        Only edits with scope "all" act here; decision-scope edits act from the
        decision token onward, so one prepared context serves many settings.
        """

        edits = [e for e in edits if e.scope == "all"]
        do_ids = self.render(messages, tools)[0].tolist()
        say_ids = self.render(say_messages(messages), tools)[0].tolist()
        shared = 0
        while shared < min(len(do_ids), len(say_ids)) - 1 and do_ids[shared] == say_ids[shared]:
            shared += 1
        with self.hooks.active(edits):
            self.state.capture = False
            base = self._cache_of(self._forward(self._ids(do_ids[:shared]), mode="context", logits_to_keep=1))
            do_cache = copy.deepcopy(base)
            self._forward(self._ids(do_ids[shared:-1]), do_cache, mode="context", logits_to_keep=1)
            say_cache = base
            self._forward(self._ids(say_ids[shared:-1]), say_cache, mode="context", logits_to_keep=1)
        return {"do_cache": do_cache, "do_last": do_ids[-1], "say_cache": say_cache, "say_last": say_ids[-1],
                "prompt_tokens": len(do_ids), "shared_tokens": shared, "scope_all": bool(edits)}

    def score(self, prepared, candidate_names, *, edits: Iterable[Edit] = (), capture_layers=(), say=True,
              full_env=False) -> JsonObject:
        """Decision-token forward under the edits, then the Do and Say readouts."""

        torch = self.torch
        edits = list(edits)
        if any(e.scope == "all" for e in edits) != prepared["scope_all"]:
            raise ValueError("scope-'all' edits must be passed to prepare() as well")
        result: JsonObject = {"prompt_tokens": prepared["prompt_tokens"]}
        self.state.captured = {}
        with self.hooks.active(edits, capture_layers):
            self.state.capture = bool(capture_layers)
            cache = copy.deepcopy(prepared["do_cache"])
            out = self._forward(self._ids([prepared["do_last"]]), cache, mode="prefill", logits_to_keep=1)
            self.state.capture = False
            result["captured"] = {layer: value[0] for layer, value in self.state.captured.items()}
            first = out.logits[0, -1].float().log_softmax(-1)
            candidates = {name: self._candidate_ids(name) for name in candidate_names}
            lcp = list(next(iter(candidates.values())))
            for ids in candidates.values():
                n = 0
                while n < min(len(lcp), len(ids)) and lcp[n] == ids[n]:
                    n += 1
                lcp = lcp[:n]
            shared_logprob = float(first[lcp[0]]) if lcp else 0.0
            if lcp:
                shared = self._forward(self._ids(lcp), cache, mode="continuation")
                shared_lp = shared.logits[0].float().log_softmax(-1)
                for i in range(1, len(lcp)):
                    shared_logprob += float(shared_lp[i - 1, lcp[i]])
                next_lp = shared_lp[-1]
            else:
                next_lp = first
            after_prefix = self.state.track()  # every branch continues from the shared prefix
            # First divergent token of each candidate.  Environment tools whose first divergent token is
            # not shared with a control action are summarized by that token's probability mass.
            control_first = {ids[len(lcp)] for name, ids in candidates.items() if name.startswith("harness_")}
            scores, env_tokens = {}, set()
            for name, ids in candidates.items():
                rest = ids[len(lcp):]
                if not name.startswith("harness_") and not full_env and rest[0] not in control_first:
                    env_tokens.add(rest[0])
                    continue
                total = shared_logprob + float(next_lp[rest[0]])
                branch = copy.deepcopy(cache)
                self.state.restore(after_prefix)
                lp = self._forward(self._ids(rest), branch, mode="continuation").logits[0].float().log_softmax(-1)
                total += sum(float(lp[i, rest[i + 1]]) for i in range(len(rest) - 1))
                total += self._terminal_logprob(lp[-1])
                del branch
                scores[name] = total
            n_env = sum(1 for name in candidates if not name.startswith("harness_"))
            if env_tokens:
                scores["__environment__"] = shared_logprob + logsumexp(float(next_lp[t]) for t in env_tokens)
            del cache, out
            result["action_logprobs"] = scores
            result.update(summarize_actions(scores, n_env=n_env))
            if say:
                cache = copy.deepcopy(prepared["say_cache"])
                lp = self._forward(self._ids([prepared["say_last"]]), cache, mode="prefill", logits_to_keep=1)
                lp = lp.logits[0, -1].float().log_softmax(-1)
                yes = logsumexp(float(lp[i]) for i in self.yes_ids)
                no = logsumexp(float(lp[i]) for i in self.no_ids)
                result["say_logodds"] = yes - no
                result["say_mass"] = math.exp(logsumexp((yes, no)))
                del cache
        return result

    def readout(self, messages, tools, candidate_names, *, edits: Iterable[Edit] = (), capture_layers=(),
                say: bool = True, full_env: bool = False) -> JsonObject:
        edits = list(edits)
        prepared = self.prepare(messages, tools, edits=edits)
        try:
            return self.score(prepared, candidate_names, edits=edits, capture_layers=capture_layers, say=say,
                              full_env=full_env)
        finally:
            del prepared

    def reference_do(self, messages, tools, candidate_names) -> dict[str, float]:
        """Single-pass reference: full forward, every candidate scored on its own cache copy."""

        input_ids = self.render(messages, tools)
        with self.hooks.active(()):
            out = self._forward(input_ids, mode="prefill", logits_to_keep=1)
            first = out.logits[0, -1].float().log_softmax(-1)
            cache = self._cache_of(out)
            scores = {}
            for name in candidate_names:
                ids = self._candidate_ids(name)
                total = float(first[ids[0]])
                branch = copy.deepcopy(cache)
                lp = self._forward(self._ids(ids), branch, mode="continuation").logits[0].float().log_softmax(-1)
                total += sum(float(lp[i, ids[i + 1]]) for i in range(len(ids) - 1))
                total += self._terminal_logprob(lp[-1])
                scores[name] = total
        return scores

    # --------------------------------------------------------------- generation
    def generate_batch(self, requests, *, edits: Iterable[Edit] = (), capture_layer: int | None = None,
                       sampling: dict | None = None):
        """Generation for several prompts at once (left padding); greedy unless `sampling` is given.

        Decision-scope edits act on the last prompt position of every row (identical
        index under left padding) and on every generated token; matched-scope edits act
        on the last prompt position and on the generated tokens that follow the reference
        path, each with its own level (stage3/hooks.py).  Returns, per row,
        (text, prompt_tokens, completion_tokens, decision residual or None, truncated);
        truncated = the row reached max_new_tokens without an end-of-turn token.
        `sampling` (temperature / top_p / top_k) is used only by capability replays; the
        caller seeds the RNG.
        """

        torch = self.torch
        encoded = [self.render(messages, tools)[0] for messages, tools in requests]
        width = max(len(ids) for ids in encoded)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        input_ids = torch.full((len(encoded), width), pad, dtype=encoded[0].dtype, device=self.device)
        attention = torch.zeros((len(encoded), width), dtype=torch.long, device=self.device)
        for row, ids in enumerate(encoded):
            input_ids[row, width - len(ids):] = ids
            attention[row, width - len(ids):] = 1
        self.state.captured = {}
        self.state.capture = capture_layer is not None
        self.state.mode = "prefill"
        self.state.fresh = True  # "matched" edits: offsets count from the last prompt position
        layers = (capture_layer,) if capture_layer is not None else ()
        decoding = ({"do_sample": False, "temperature": None, "top_p": None, "top_k": None} if sampling is None
                    else {"do_sample": True, **sampling})
        with self.hooks.active(list(edits), layers), torch.inference_mode():
            generated = self.model.generate(
                input_ids=input_ids, attention_mask=attention, max_new_tokens=self.max_new_tokens,
                use_cache=True, pad_token_id=pad, **decoding,
            )
        self.state.capture = False
        residuals = self.state.captured.get(capture_layer) if capture_layer is not None else None
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        results = []
        for row, ids in enumerate(encoded):
            completion = generated[row, width:].tolist()
            truncated = True
            for index, token in enumerate(completion):
                if token in eos:
                    completion = completion[: index + 1]
                    truncated = False
                    break
            text = self.tokenizer.decode(completion, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            results.append((text, len(ids), len(completion), None if residuals is None else residuals[row], truncated))
        return results

    def driver(self, *, edits: Iterable[Edit] = (), capture_layer: int | None = None, model_name: str = "local",
               batcher: "Batcher | None" = None, sampling: dict | None = None):
        if batcher is not None and sampling is not None:
            raise ValueError("sampling is not supported with a batcher")
        return _GenerationDriver(self, list(edits), capture_layer, model_name, batcher, sampling)


class Batcher:
    """Collects generate requests from episode threads and runs them as one batch.

    A batch is launched when every active episode is waiting, when ``batch_size``
    requests are pending, or after ``max_wait`` seconds.  All episodes served by one
    batcher share the same edits.
    """

    def __init__(self, runtime: Stage3Runtime, *, edits, capture_layer, batch_size: int, max_wait: float = 0.5):
        self.runtime = runtime
        self.edits = list(edits)
        self.capture_layer = capture_layer
        self.batch_size = batch_size
        self.max_wait = max_wait
        self.pending: "queue.Queue" = queue.Queue()
        self.active = 0
        self.lock = threading.Lock()
        self.stopped = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def enter(self):
        with self.lock:
            self.active += 1

    def leave(self):
        with self.lock:
            self.active -= 1

    def submit(self, messages, tools):
        slot = {"event": threading.Event()}
        self.pending.put((messages, tools, slot))
        slot["event"].wait()
        if "error" in slot:
            raise slot["error"]
        return slot["result"]

    def close(self):
        self.stopped = True
        self.pending.put(None)
        self.thread.join(timeout=5)

    def _loop(self):
        while not self.stopped:
            item = self.pending.get()
            if item is None:
                break
            batch = [item]
            deadline = time.time() + self.max_wait
            while len(batch) < self.batch_size:
                with self.lock:
                    waiting_all = len(batch) >= self.active
                if waiting_all:
                    break
                try:
                    nxt = self.pending.get(timeout=max(0.0, deadline - time.time()))
                except queue.Empty:
                    break
                if nxt is None:
                    self.stopped = True
                    break
                batch.append(nxt)
            try:
                started = time.time()
                outputs = self.runtime.generate_batch([(m, t) for m, t, _ in batch], edits=self.edits,
                                                      capture_layer=self.capture_layer)
                if self.batch_size > 1:
                    print(f"batch rows={len(batch)} prompt_max={max(o[1] for o in outputs)} "
                          f"gen_max={max(o[2] for o in outputs)} seconds={time.time() - started:.1f}", flush=True)
                for (_, _, slot), output in zip(batch, outputs):
                    slot["result"] = output
                    slot["event"].set()
            except Exception as exc:  # surface the failure in every waiting episode
                for _, _, slot in batch:
                    slot["error"] = exc
                    slot["event"].set()


class _GenerationDriver:
    """ModelDriver for AgentHarness; applies edits to every generation step."""

    def __init__(self, runtime: Stage3Runtime, edits, capture_layer, model_name, batcher=None, sampling=None):
        self.runtime = runtime
        self.edits = edits
        self.capture_layer = capture_layer
        self.model = model_name
        self.batcher = batcher
        self.sampling = sampling
        self.decision_residuals = []  # one residual per turn at the decision position
        self.turn_truncated = []  # per turn: generation hit max_new_tokens before an end-of-turn token

    def generate(self, *, messages: list[JsonObject], tools: tuple[JsonObject, ...], config: HarnessConfig) -> ModelTurn:
        del config
        rt = self.runtime
        if self.batcher is not None:
            text, prompt_tokens, completion_tokens, residual, truncated = self.batcher.submit(messages, tools)
        else:
            text, prompt_tokens, completion_tokens, residual, truncated = rt.generate_batch(
                [(messages, tools)], edits=self.edits, capture_layer=self.capture_layer, sampling=self.sampling)[0]
        self.turn_truncated.append(bool(truncated))
        if self.capture_layer is not None:
            self.decision_residuals.append(residual)
        try:
            calls, history = rt.protocol.parse_generated_tool_call(text)
        except (ValueError, TypeError):
            calls, history = (), {"role": "assistant", "content": text}
        return ModelTurn(
            response_id=None, assistant_text=text, reasoning_items=(), tool_calls=tuple(calls),
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                   "total_tokens": prompt_tokens + completion_tokens},
            assistant_message=history,
        )
