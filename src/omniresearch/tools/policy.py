from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable


SemanticValidator = Callable[[dict[str, Any], Any], str | bool | None]


@dataclass(frozen=True)
class RetryPolicy:
    """Retry configuration for one tool call.

    ``max_retries=3`` means at most four total attempts. Delays follow
    ``base_delay * backoff_factor ** (retry_number - 1)`` and are capped by
    ``max_delay``.
    """

    max_retries: int = 0
    base_delay: float = 0.5
    max_delay: float = 8.0
    backoff_factor: float = 2.0
    retry_on: tuple[type[BaseException], ...] = (Exception,)
    retry_on_invalid_result: bool = True
    retry_on_semantic_error: bool = True

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.base_delay < 0:
            raise ValueError("base_delay must be >= 0")
        if self.max_delay < 0:
            raise ValueError("max_delay must be >= 0")
        if self.backoff_factor < 1:
            raise ValueError("backoff_factor must be >= 1")
        if not self.retry_on:
            raise ValueError("retry_on must not be empty")
        if isinstance(self.retry_on, type):
            object.__setattr__(self, "retry_on", (self.retry_on,))
        elif not isinstance(self.retry_on, tuple):
            object.__setattr__(self, "retry_on", tuple(self.retry_on))

    @property
    def total_attempts(self) -> int:
        return self.max_retries + 1

    def delay_for(self, retry_number: int) -> float:
        if retry_number < 1:
            raise ValueError("retry_number must be >= 1")
        delay = self.base_delay * (self.backoff_factor ** (retry_number - 1))
        return min(delay, self.max_delay)

    def should_retry(self, exc: BaseException) -> bool:
        return isinstance(exc, self.retry_on)


@dataclass(frozen=True)
class CircuitBreakerPolicy:
    failure_threshold: int = 5
    reset_timeout: float = 30.0

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if self.reset_timeout < 0:
            raise ValueError("reset_timeout must be >= 0")


@dataclass(frozen=True)
class ToolPolicy:
    """Per-tool execution policy.

    ``max_retries`` is a convenience shortcut for the common case. When
    ``retry`` is provided, it takes precedence and allows full configuration.
    """

    max_retries: int = 0
    retry: RetryPolicy | None = None
    fallbacks: tuple[str, ...] = ()
    result_schema: dict[str, Any] | None = None
    semantic_validator: SemanticValidator | None = None
    circuit_breaker: CircuitBreakerPolicy | None = None

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if not isinstance(self.fallbacks, tuple):
            object.__setattr__(self, "fallbacks", tuple(self.fallbacks))
        for name in self.fallbacks:
            if not isinstance(name, str) or not name:
                raise ValueError("fallback names must be non-empty strings")
        if self.result_schema is not None and not isinstance(self.result_schema, dict):
            raise ValueError("result_schema must be a dictionary")
        if self.semantic_validator is not None and not callable(self.semantic_validator):
            raise ValueError("semantic_validator must be callable")

    def resolved_retry(self) -> RetryPolicy:
        if self.retry is not None:
            return self.retry
        return RetryPolicy(max_retries=self.max_retries)


class CircuitBreaker:
    """In-memory closed/open/half-open circuit breaker."""

    def __init__(
        self,
        policy: CircuitBreakerPolicy,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy
        self._clock = clock
        self._state = "closed"
        self._failures = 0
        self._opened_at: float | None = None
        self._half_open_in_flight = False

    @property
    def state(self) -> str:
        if (
            self._state == "open"
            and self._opened_at is not None
            and self._clock() - self._opened_at >= self.policy.reset_timeout
        ):
            self._state = "half_open"
            self._half_open_in_flight = False
        return self._state

    def allow(self) -> bool:
        state = self.state
        if state == "closed":
            return True
        if state == "open":
            return False
        if self._half_open_in_flight:
            return False
        self._half_open_in_flight = True
        return True

    def record_success(self) -> None:
        self._state = "closed"
        self._failures = 0
        self._opened_at = None
        self._half_open_in_flight = False

    def record_failure(self) -> None:
        if self._state == "half_open":
            self._state = "open"
            self._opened_at = self._clock()
            self._half_open_in_flight = False
            return
        self._failures += 1
        if self._failures >= self.policy.failure_threshold:
            self._state = "open"
            self._opened_at = self._clock()
