from __future__ import annotations

import json
import time
from typing import Any, Callable, Iterable

from ..models.base import Tool, ToolSpec
from .policy import CircuitBreaker, ToolPolicy
from .result import ToolResult
from .validation import ValidationError, validate_arguments, validate_value


_MAX_FALLBACK_DEPTH = 8


class ToolRegistryError(ValueError):
    pass


class ToolRegistry:
    """Holds tools and is the only place where tool calls are executed.

    Execution is governed per tool by ``ToolPolicy``: bounded retries with
    exponential backoff, result validation, fallback chains and an optional
    circuit breaker.
    """

    def __init__(
        self,
        tools: Iterable[Tool] = (),
        policies: dict[str, ToolPolicy] | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self._policies: dict[str, ToolPolicy] = {}
        self._breakers: dict[str, CircuitBreaker] = {}
        self._clock = clock
        self._sleep = sleep if sleep is not None else time.sleep
        for tool in tools:
            self.register(tool)
        for name, policy in (policies or {}).items():
            self.set_policy(name, policy)

    def register(self, tool: Tool, policy: ToolPolicy | None = None) -> None:
        name = tool.spec.name
        if not isinstance(name, str) or not name:
            raise ToolRegistryError("tool name must be a non-empty string")
        if name in self._tools:
            raise ToolRegistryError(f"duplicate tool name: {name}")
        if policy is not None and not isinstance(policy, ToolPolicy):
            raise ToolRegistryError("policy must be a ToolPolicy instance")
        self._tools[name] = tool
        if policy is not None:
            self._policies[name] = policy

    def set_policy(self, name: str, policy: ToolPolicy) -> None:
        if name not in self._tools:
            raise ToolRegistryError(f"cannot set policy for unknown tool: {name}")
        if not isinstance(policy, ToolPolicy):
            raise ToolRegistryError("policy must be a ToolPolicy instance")
        self._policies[name] = policy
        self._breakers.pop(name, None)

    def policy_for(self, name: str) -> ToolPolicy | None:
        return self._policies.get(name)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def breaker_state(self, name: str) -> str | None:
        breaker = self._breakers.get(name)
        return breaker.state if breaker is not None else None

    def execute(self, name: str, arguments: Any) -> dict[str, Any]:
        """Backward-compatible dict view of :meth:`execute_result`."""
        return self.execute_result(name, arguments).to_model_content()

    def execute_result(
        self,
        name: str,
        arguments: Any,
        *,
        tool_call_id: str | None = None,
    ) -> ToolResult:
        available = tuple(sorted(self._tools))
        if name not in self._tools:
            return ToolResult.failure(
                tool=name,
                error=f"unknown tool: {name}",
                tool_call_id=tool_call_id,
                stage="lookup",
                available_tools=available,
            )

        trail: list[dict[str, Any]] = []
        try:
            outcome = self._try_chain(
                name,
                arguments,
                visited=set(),
                depth=0,
                trail=trail,
            )
        except Exception as exc:
            return ToolResult.failure(
                tool=name,
                error=f"tool execution failed: {type(exc).__name__}: {exc}",
                tool_call_id=tool_call_id,
                stage="execute",
                errors=tuple(trail),
                available_tools=available,
            )

        errors = tuple(trail)
        if outcome.ok:
            executed = outcome.executed_tool or outcome.tool
            return ToolResult.success(
                tool=name,
                tool_call_id=tool_call_id,
                executed_tool=executed,
                result=outcome.result,
                attempts=outcome.attempts,
                fallback_from=name if executed != name else None,
                errors=errors,
            )

        return ToolResult.failure(
            tool=name,
            error=outcome.error or f"tool execution failed: {name}",
            tool_call_id=tool_call_id,
            stage=outcome.error_stage or "execute",
            retryable=outcome.retryable,
            attempts=outcome.attempts,
            executed_tool=outcome.executed_tool,
            errors=errors,
            available_tools=available,
        )

    def execute_raw(self, name: str, raw_arguments: str) -> dict[str, Any]:
        try:
            arguments = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError) as exc:
            return ToolResult.failure(
                tool=name,
                error=f"invalid tool arguments: {exc}",
                stage="arguments",
            ).to_model_content()
        return self.execute(name, arguments)

    def _try_chain(
        self,
        name: str,
        arguments: Any,
        *,
        visited: set[str],
        depth: int,
        trail: list[dict[str, Any]],
    ) -> ToolResult:
        if depth > _MAX_FALLBACK_DEPTH:
            error = "fallback depth limit exceeded"
            trail.append({"tool": name, "error": error, "stage": "fallback"})
            return ToolResult.failure(tool=name, error=error, stage="fallback")
        if name in visited:
            error = "fallback cycle detected"
            trail.append({"tool": name, "error": error, "stage": "fallback"})
            return ToolResult.failure(tool=name, error=error, stage="fallback")
        visited.add(name)

        tool = self._tools.get(name)
        if tool is None:
            error = f"unknown fallback tool: {name}"
            trail.append({"tool": name, "error": error, "stage": "lookup"})
            return ToolResult.failure(tool=name, error=error, stage="lookup")

        policy = self._policies.get(name, ToolPolicy())

        try:
            validated = validate_arguments(tool.spec.parameters, arguments)
        except ValidationError as exc:
            error = f"invalid tool arguments: {exc}"
            trail.append({"tool": name, "error": error, "stage": "arguments"})
            return ToolResult.failure(tool=name, error=error, stage="arguments")

        outcome = self._run_with_retries(name, tool, policy, validated, trail)
        if outcome.ok:
            return outcome

        last_failure = outcome
        for fallback in policy.fallbacks:
            fallback_result = self._try_chain(
                fallback,
                arguments,
                visited=visited,
                depth=depth + 1,
                trail=trail,
            )
            if fallback_result.ok:
                return fallback_result
            last_failure = fallback_result
        return last_failure

    def _run_with_retries(
        self,
        name: str,
        tool: Tool,
        policy: ToolPolicy,
        validated: dict[str, Any],
        trail: list[dict[str, Any]],
    ) -> ToolResult:
        retry = policy.resolved_retry()
        breaker = self._breaker_for(name, policy)
        if breaker is not None and not breaker.allow():
            error = f"circuit breaker open for tool: {name}"
            trail.append({"tool": name, "error": error, "stage": "circuit_breaker"})
            return ToolResult.failure(tool=name, error=error, stage="circuit_breaker")

        last_error = f"tool execution failed: {name}"
        last_stage = "execute"
        last_retryable = False
        attempts_made = 0

        for attempt in range(1, retry.total_attempts + 1):
            attempts_made = attempt
            try:
                value = tool.execute(validated)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                last_stage = "execute"
                last_retryable = retry.should_retry(exc)
                trail.append(
                    {
                        "tool": name,
                        "attempt": attempt,
                        "error": last_error,
                        "stage": last_stage,
                    }
                )
                if attempt < retry.total_attempts and last_retryable:
                    self._sleep(retry.delay_for(attempt))
                    continue
                break

            problem = self._validate_result(policy, validated, value)
            if problem is None:
                if breaker is not None:
                    breaker.record_success()
                return ToolResult.success(tool=name, result=value, attempts=attempt)

            stage, last_error = problem
            last_stage = stage
            last_retryable = (
                retry.retry_on_invalid_result
                if stage == "format"
                else retry.retry_on_semantic_error
            )
            trail.append(
                {
                    "tool": name,
                    "attempt": attempt,
                    "error": last_error,
                    "stage": last_stage,
                }
            )
            if attempt < retry.total_attempts and last_retryable:
                self._sleep(retry.delay_for(attempt))
                continue
            break

        if breaker is not None:
            breaker.record_failure()
        return ToolResult.failure(
            tool=name,
            error=last_error,
            stage=last_stage,
            retryable=last_retryable,
            attempts=attempts_made,
        )

    @staticmethod
    def _validate_result(
        policy: ToolPolicy,
        validated: dict[str, Any],
        value: Any,
    ) -> tuple[str, str] | None:
        if policy.result_schema is not None:
            try:
                validate_value(policy.result_schema, value)
            except ValidationError as exc:
                return "format", f"invalid tool result: {exc}"

        if policy.semantic_validator is not None:
            try:
                outcome = policy.semantic_validator(validated, value)
            except Exception as exc:
                return "semantic", (
                    f"semantic validator raised {type(exc).__name__}: {exc}"
                )
            if outcome is True or outcome is None:
                return None
            if outcome is False:
                return "semantic", "semantic validation failed"
            return "semantic", f"semantic validation failed: {outcome}"
        return None

    def _breaker_for(self, name: str, policy: ToolPolicy) -> CircuitBreaker | None:
        if policy.circuit_breaker is None:
            return None
        breaker = self._breakers.get(name)
        if breaker is None:
            breaker = CircuitBreaker(policy.circuit_breaker, clock=self._clock)
            self._breakers[name] = breaker
        return breaker
