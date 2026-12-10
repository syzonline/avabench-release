"""Rate limiting, retries and a circuit breaker for hosted-model requests.

The experiment records must contain only interactions that ran without an
infrastructure failure.  This module keeps such failures out of a model turn
where that is safe (a request is retried with the same messages, so the
interaction continues unchanged) and reports them when it is not:

* ``RateGate`` spaces requests below a requests-per-minute limit.  With a state
  file it is shared by every process that uses the same file (fcntl lock), so
  several runs that draw on one API key stay under the key's quota together.
  A 429 response sets a cooldown that all threads and processes respect.
* ``classify_failure`` maps an exception to one of four kinds:
  ``rate_limited`` (429), ``transient`` (408/409/425/5xx, network errors,
  timeouts, malformed 200 responses), ``request_invalid`` (other 4xx such as
  400/413/422) and ``fatal`` (401/402/403/404).
* ``request_with_resilience`` retries rate-limited and transient failures with
  backoff inside a per-request retry window.  A request that is still failing
  when the window ends, or a fatal error, pauses the whole run.
* ``HealthMonitor`` pauses the run on those events, on persistent rate limiting,
  and on repeated interaction failures.  Once paused, no request is sent; the
  runner finishes, writes its report and exits so the run can be resumed.

Only the standard library is used (Python 3.9 compatible).
"""

from __future__ import annotations

import contextlib
import email.utils
import http.client
import json
import os
import random
import socket
import threading
import time
import urllib.error
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

try:  # POSIX only; without it the gate is shared by threads of one process
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


RATE_LIMITED = "rate_limited"
TRANSIENT = "transient"
REQUEST_INVALID = "request_invalid"
FATAL = "fatal"
# Failure kinds recorded for an interaction (not request classes):
PAUSED = "paused"                    # the run paused while this interaction was running
RETRY_EXHAUSTED = "retry_exhausted"  # a request kept failing for the whole retry window

TRANSIENT_STATUS = frozenset({408, 409, 425, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529})
FATAL_STATUS = frozenset({401, 402, 403, 404})


class RunPaused(RuntimeError):
    """Raised inside a request when the run has been paused."""


class ProviderFailure(RuntimeError):
    def __init__(
        self,
        kind: str,
        message: str,
        *,
        status: int | None = None,
        retry_after: float | None = None,
        detail: str = "",
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retry_after = retry_after
        self.detail = detail


class MalformedResponse(RuntimeError):
    """HTTP 200 whose body cannot be used (invalid JSON, no assistant message)."""


@dataclass(frozen=True)
class RetryPolicy:
    rpm: float = 70.0
    window_s: float = 60.0
    retry_window_s: float = 3600.0
    backoff_base_s: float = 10.0
    backoff_max_s: float = 300.0
    rate_limit_default_wait_s: float = 60.0
    rate_limit_jitter_s: float = 5.0
    rate_limit_pause_after_s: float = 600.0
    max_interaction_attempts: int = 3
    pause_consecutive_failures: int = 5
    failure_window: int = 30
    failure_rate: float = 0.2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- errors


def _retry_after_from(headers: Any, body: str) -> float | None:
    value = None
    if headers is not None:
        value = headers.get("Retry-After") or headers.get("retry-after")
    if value:
        try:
            return max(0.0, float(value))
        except ValueError:
            parsed = email.utils.parsedate_to_datetime(value)
            if parsed is not None:
                return max(0.0, parsed.timestamp() - time.time())
    try:
        details = json.loads(body).get("error", {}).get("details", {})
        if isinstance(details, dict) and details.get("retry_after") is not None:
            return max(0.0, float(details["retry_after"]))
    except (ValueError, AttributeError, TypeError):
        pass
    return None


def classify_status(status: int) -> str:
    if status == 429:
        return RATE_LIMITED
    if status in TRANSIENT_STATUS or status >= 500:
        return TRANSIENT
    if status in FATAL_STATUS:
        return FATAL
    return REQUEST_INVALID


def classify_failure(exc: BaseException) -> ProviderFailure:
    if isinstance(exc, ProviderFailure):
        return exc
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read().decode(errors="replace")[:2000]
        except Exception:  # body already consumed or connection dropped
            body = ""
        kind = classify_status(exc.code)
        return ProviderFailure(
            kind,
            f"HTTP {exc.code}: {body[:300]}",
            status=exc.code,
            retry_after=_retry_after_from(exc.headers, body) if kind == RATE_LIMITED else None,
            detail=body,
        )
    if isinstance(exc, MalformedResponse):
        return ProviderFailure(TRANSIENT, f"malformed response: {exc}", detail=str(exc))
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return ProviderFailure(TRANSIENT, f"invalid JSON response: {exc}", detail=str(exc))
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return ProviderFailure(TRANSIENT, f"timeout: {exc}", detail=repr(exc))
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", exc)
        label = "timeout" if isinstance(reason, (socket.timeout, TimeoutError)) or "timed out" in str(reason) else "network error"
        return ProviderFailure(TRANSIENT, f"{label}: {reason}", detail=repr(exc))
    if isinstance(exc, (http.client.HTTPException, ConnectionError, OSError)):
        return ProviderFailure(TRANSIENT, f"network error: {exc!r}", detail=repr(exc))
    return ProviderFailure(TRANSIENT, f"unexpected request error: {exc!r}", detail=repr(exc))


# ----------------------------------------------------------------------- rate gate


class RateGate:
    """Requests-per-minute gate with a shared cooldown.

    ``state_path`` makes the gate shared across processes; without it the gate
    is shared by the threads of this process only.
    """

    def __init__(
        self,
        rpm: float,
        *,
        state_path: Path | str | None = None,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.rpm = rpm
        self.window_s = window_s
        self.clock = clock
        self.state_path = Path(state_path) if state_path else None
        self._thread_lock = threading.Lock()
        self._memory: dict[str, Any] = {"stamps": [], "cooldown_until": 0.0}
        if self.state_path is not None:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            if fcntl is None:  # pragma: no cover
                raise RuntimeError("a shared rate file needs fcntl (POSIX)")

    @contextlib.contextmanager
    def _state(self) -> Iterator[dict[str, Any]]:
        with self._thread_lock:
            if self.state_path is None:
                yield self._memory
                return
            lock_path = self.state_path.with_name(self.state_path.name + ".lock")
            with open(lock_path, "a+") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    try:
                        state = json.loads(self.state_path.read_text() or "{}")
                    except (FileNotFoundError, ValueError):
                        state = {}
                    state.setdefault("stamps", [])
                    state.setdefault("cooldown_until", 0.0)
                    yield state
                    tmp = self.state_path.with_name(self.state_path.name + f".tmp{os.getpid()}")
                    tmp.write_text(json.dumps(state))
                    os.replace(tmp, self.state_path)
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def acquire(self, should_abort: Callable[[], bool] | None = None) -> float:
        """Block until a request may be sent; return the seconds waited."""
        waited = 0.0
        while True:
            with self._state() as state:
                now = self.clock()
                stamps = [t for t in state["stamps"] if t > now - self.window_s]
                cooldown = float(state["cooldown_until"])
                if now < cooldown:
                    wait = cooldown - now
                elif len(stamps) < self.rpm:
                    stamps.append(now)
                    state["stamps"] = stamps
                    return waited
                else:
                    wait = stamps[0] + self.window_s - now + 0.01
                state["stamps"] = stamps
            if should_abort is not None and should_abort():
                raise RunPaused("run paused while waiting for a request slot")
            step = min(max(wait, 0.01), 2.0)
            time.sleep(step)
            waited += step

    def cooldown(self, seconds: float) -> None:
        with self._state() as state:
            state["cooldown_until"] = max(float(state["cooldown_until"]), self.clock() + seconds)


# -------------------------------------------------------------------- health / logs


class HealthMonitor:
    """Decides when the run must pause; thread safe."""

    def __init__(self, policy: RetryPolicy, clock: Callable[[], float] = time.time) -> None:
        self.policy = policy
        self.clock = clock
        self.paused = threading.Event()
        self.reason: str | None = None
        self._lock = threading.Lock()
        self._recent: deque[bool] = deque(maxlen=policy.failure_window)
        self._consecutive = 0
        self.last_success = clock()
        self.counters: Counter[str] = Counter()

    def pause(self, reason: str) -> None:
        with self._lock:
            if not self.paused.is_set():
                self.reason = reason
                self.paused.set()

    def should_abort(self) -> bool:
        return self.paused.is_set()

    def note_request(self, kind: str) -> None:
        with self._lock:
            self.counters[kind] += 1
            if kind == "ok":
                self.last_success = self.clock()
                return
            quiet = self.clock() - self.last_success
        if kind == RATE_LIMITED and quiet > self.policy.rate_limit_pause_after_s:
            self.pause(f"rate limited with no successful request for {quiet:.0f} s")

    def record_interaction(self, ok: bool) -> None:
        with self._lock:
            self._recent.append(ok)
            self._consecutive = 0 if ok else self._consecutive + 1
            consecutive = self._consecutive
            full = len(self._recent) == self._recent.maxlen
            rate = self._recent.count(False) / max(1, len(self._recent))
        if consecutive >= self.policy.pause_consecutive_failures:
            self.pause(f"{consecutive} consecutive interaction failures")
        elif full and rate > self.policy.failure_rate:
            self.pause(f"interaction failure rate {rate:.0%} over the last {len(self._recent)} interactions")


class EventLog:
    """Append-only JSONL log shared by threads."""

    def __init__(self, path: Path | str | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, self.path.open("a") as stream:
            stream.write(line + "\n")


@dataclass
class RequestStats:
    """Per-interaction request accounting (attached to one driver instance)."""

    requests: int = 0
    retries: int = 0
    rate_limited: int = 0
    gate_wait_s: float = 0.0
    backoff_wait_s: float = 0.0
    latencies_s: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    failure_kind: str | None = None
    failure_message: str | None = None
    failure_status: int | None = None

    def fail(self, kind: str, message: str, status: int | None = None) -> None:
        self.failure_kind, self.failure_message, self.failure_status = kind, message, status


@dataclass
class Resilience:
    policy: RetryPolicy
    gate: RateGate
    monitor: HealthMonitor
    log: EventLog = field(default_factory=lambda: EventLog(None))
    rng: random.Random = field(default_factory=random.Random)


def _interruptible_sleep(seconds: float, monitor: HealthMonitor) -> None:
    if monitor.paused.wait(timeout=max(0.0, seconds)):
        raise RunPaused(f"run paused: {monitor.reason}")


def request_with_resilience(
    send: Callable[[], dict],
    *,
    resilience: Resilience,
    stats: RequestStats,
    label: str = "",
) -> dict:
    """Send one request, retrying rate limits and transient failures.

    ``send`` performs a single HTTP attempt and returns the decoded payload; it
    may raise any network/HTTP/MalformedResponse error.  The same request is
    resent on retry, so a retried model turn is identical to an unretried one.
    """
    policy, gate, monitor = resilience.policy, resilience.gate, resilience.monitor
    first_failure = None  # the retry window runs from the first failure of this request
    transient_failures = 0
    while True:
        if monitor.paused.is_set():
            stats.fail(PAUSED, f"run paused: {monitor.reason}")
            raise RunPaused(f"run paused: {monitor.reason}")
        try:
            stats.gate_wait_s += gate.acquire(should_abort=monitor.should_abort)
        except RunPaused:
            stats.fail(PAUSED, f"run paused: {monitor.reason}")
            raise
        stats.requests += 1
        t0 = time.time()
        try:
            payload = send()
        except Exception as exc:  # classified below
            failure = classify_failure(exc)
            if first_failure is None:
                first_failure = time.time()
        else:
            stats.latencies_s.append(round(time.time() - t0, 3))
            monitor.note_request("ok")
            return payload
        elapsed = time.time() - first_failure
        stats.errors.append({"kind": failure.kind, "status": failure.status, "message": str(failure)[:300]})
        monitor.note_request(failure.kind)
        record = {
            "time": round(time.time(), 3), "label": label, "kind": failure.kind, "status": failure.status,
            "message": str(failure)[:300], "attempt": stats.requests, "elapsed_s": round(elapsed, 1),
        }
        if failure.kind == FATAL:
            stats.fail(FATAL, str(failure), failure.status)
            resilience.log.write({**record, "action": "pause"})
            monitor.pause(f"fatal provider error ({label}): {failure}")
            raise failure
        if failure.kind == REQUEST_INVALID:
            stats.fail(REQUEST_INVALID, str(failure), failure.status)
            resilience.log.write({**record, "action": "fail_interaction"})
            raise failure
        if failure.kind == RATE_LIMITED:
            wait = (failure.retry_after if failure.retry_after is not None else policy.rate_limit_default_wait_s)
            wait += resilience.rng.uniform(0, policy.rate_limit_jitter_s)
            gate.cooldown(wait)
            stats.rate_limited += 1
            delay = 0.0  # the gate enforces the cooldown on the next acquire
        else:
            transient_failures += 1
            cap = min(policy.backoff_max_s, policy.backoff_base_s * (2 ** (transient_failures - 1)))
            delay = cap / 2 + resilience.rng.uniform(0, cap / 2)
            wait = delay
        if elapsed + wait > policy.retry_window_s:
            message = f"{failure.kind} failures for {elapsed:.0f} s (retry window {policy.retry_window_s:.0f} s): {failure}"
            stats.fail(RETRY_EXHAUSTED, message, failure.status)
            resilience.log.write({**record, "action": "pause", "wait_s": round(wait, 1)})
            monitor.pause(f"request retry window exhausted ({label}): {message}")
            raise ProviderFailure(RETRY_EXHAUSTED, message, status=failure.status)
        stats.retries += 1
        resilience.log.write({**record, "action": "retry", "wait_s": round(wait, 1)})
        if delay:
            stats.backoff_wait_s += delay
            try:
                _interruptible_sleep(delay, monitor)
            except RunPaused:
                stats.fail(PAUSED, f"run paused: {monitor.reason}")
                raise
