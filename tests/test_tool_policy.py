import json
from typing import Any, Callable, Sequence

import pytest

from omniresearch.agent.loop import ToolCallingAgent
from omniresearch.models.base import AssistantTurn, ToolCall, ToolSpec
from omniresearch.tools.policy import (
    CircuitBreakerPolicy,
    RetryPolicy,
    ToolPolicy,
)
from omniresearch.tools.registry import ToolRegistry, ToolRegistryError


def make_spec(
    name: str,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"scripted tool {name}",
        parameters={
            "type": "object",
            "properties": properties or {},
            "required": required or [],
            "additionalProperties": False,
        },
    )


class ScriptedTool:
    """Raises or returns each outcome in order, repeating the last outcome."""

    def __init__(self, name: str, outcomes: Sequence[Any]) -> None:
        self.spec = make_spec(name)
        self._outcomes = list(outcomes)
        self.calls = 0

    def execute(self, arguments: dict[str, Any]) -> Any:
        self.calls += 1
        outcome = (
            self._outcomes.pop(0)
            if len(self._outcomes) > 1
            else self._outcomes[0]
        )
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_retries_then_succeeds_with_exponential_backoff() -> None:
    tool = ScriptedTool(
        "flaky",
        [RuntimeError("boom"), RuntimeError("boom"), {"value": 42}],
    )
    delays: list[float] = []
    registry = ToolRegistry([tool], sleep=delays.append)
    registry.set_policy(
        "flaky",
        ToolPolicy(
            retry=RetryPolicy(
                max_retries=3,
                base_delay=0.5,
                backoff_factor=2.0,
                max_delay=8.0,
            )
        ),
    )

    result = registry.execute("flaky", {})

    assert result["ok"] is True
    assert result["tool"] == "flaky"
    assert result["result"] == {"value": 42}
    assert result["attempts"] == 3
    assert tool.calls == 3
    assert delays == [0.5, 1.0]


def test_retries_exhausted_reports_structured_attempts() -> None:
    tool = ScriptedTool("down", [RuntimeError("boom")])
    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy("down", ToolPolicy(max_retries=2))

    result = registry.execute("down", {})

    assert result["ok"] is False
    assert result["error"] == "RuntimeError: boom"
    assert [entry["attempt"] for entry in result["errors"]] == [1, 2, 3]
    assert all(entry["stage"] == "execute" for entry in result["errors"])


def test_non_retryable_exception_is_not_retried() -> None:
    tool = ScriptedTool("typed", [RuntimeError("boom")])
    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy(
        "typed",
        ToolPolicy(retry=RetryPolicy(max_retries=3, retry_on=(ValueError,))),
    )

    result = registry.execute("typed", {})

    assert result["ok"] is False
    assert tool.calls == 1


def test_backoff_is_capped_by_max_delay() -> None:
    retry = RetryPolicy(
        max_retries=3,
        base_delay=1.0,
        backoff_factor=2.0,
        max_delay=2.5,
    )

    assert [retry.delay_for(number) for number in (1, 2, 3)] == [1.0, 2.0, 2.5]


def test_result_format_validation_retries_then_fails() -> None:
    tool = ScriptedTool("bad_result", [{"value": "not-a-number"}])
    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy(
        "bad_result",
        ToolPolicy(
            max_retries=1,
            result_schema={
                "type": "object",
                "properties": {"value": {"type": "number"}},
                "required": ["value"],
            },
        ),
    )

    result = registry.execute("bad_result", {})

    assert result["ok"] is False
    assert "invalid tool result" in result["error"]
    assert [entry["stage"] for entry in result["errors"]] == ["format", "format"]
    assert tool.calls == 2


def test_result_format_validation_can_recover() -> None:
    tool = ScriptedTool("bad_then_good", [{"value": "bad"}, {"value": 42}])
    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy(
        "bad_then_good",
        ToolPolicy(
            max_retries=1,
            result_schema={
                "type": "object",
                "properties": {"value": {"type": "number"}},
                "required": ["value"],
            },
        ),
    )

    result = registry.execute("bad_then_good", {})

    assert result["ok"] is True
    assert result["attempts"] == 2
    assert result["result"] == {"value": 42}


def test_semantic_validator_rejects_bad_result() -> None:
    tool = ScriptedTool("semantic", [{"value": -1}])

    def positive(arguments: dict[str, Any], value: Any) -> str | bool:
        return True if value["value"] > 0 else "value must be positive"

    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy(
        "semantic",
        ToolPolicy(max_retries=0, semantic_validator=positive),
    )

    result = registry.execute("semantic", {})

    assert result["ok"] is False
    assert "value must be positive" in result["error"]
    assert result["errors"][-1]["stage"] == "semantic"


def test_semantic_validator_exception_is_reported() -> None:
    tool = ScriptedTool("semantic_error", [{"value": 1}])

    def broken(arguments: dict[str, Any], value: Any) -> str | bool:
        raise LookupError("cannot verify")

    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy(
        "semantic_error",
        ToolPolicy(max_retries=0, semantic_validator=broken),
    )

    result = registry.execute("semantic_error", {})

    assert result["ok"] is False
    assert "semantic validator raised LookupError" in result["error"]


def test_fallback_used_when_primary_fails() -> None:
    primary = ScriptedTool("primary", [RuntimeError("primary down")])
    secondary = ScriptedTool("secondary", [{"value": 7}])
    registry = ToolRegistry([primary, secondary], sleep=lambda _: None)
    registry.set_policy("primary", ToolPolicy(fallbacks=("secondary",)))

    result = registry.execute("primary", {})

    assert result["ok"] is True
    assert result["tool"] == "secondary"
    assert result["fallback_from"] == "primary"
    assert result["result"] == {"value": 7}
    assert [entry["tool"] for entry in result["chain_errors"]] == ["primary"]


def test_multi_level_fallback_chain() -> None:
    first = ScriptedTool("first", [RuntimeError("first down")])
    second = ScriptedTool("second", [RuntimeError("second down")])
    third = ScriptedTool("third", [{"value": 9}])
    registry = ToolRegistry([first, second, third], sleep=lambda _: None)
    registry.set_policy("first", ToolPolicy(fallbacks=("second",)))
    registry.set_policy("second", ToolPolicy(fallbacks=("third",)))

    result = registry.execute("first", {})

    assert result["ok"] is True
    assert result["tool"] == "third"
    assert result["fallback_from"] == "first"
    assert [entry["tool"] for entry in result["chain_errors"]] == ["first", "second"]


def test_fallback_cycle_is_detected() -> None:
    first = ScriptedTool("first", [RuntimeError("first down")])
    second = ScriptedTool("second", [RuntimeError("second down")])
    registry = ToolRegistry([first, second], sleep=lambda _: None)
    registry.set_policy("first", ToolPolicy(fallbacks=("second",)))
    registry.set_policy("second", ToolPolicy(fallbacks=("first",)))

    result = registry.execute("first", {})

    assert result["ok"] is False
    assert any(
        "fallback cycle detected" in entry["error"] for entry in result["errors"]
    )


def test_fallback_must_accept_same_arguments() -> None:
    primary = ScriptedTool("primary", [RuntimeError("primary down")])
    secondary = ScriptedTool("secondary", [{"value": 1}])
    secondary.spec = make_spec(
        "secondary",
        properties={"query": {"type": "string"}},
        required=["query"],
    )
    registry = ToolRegistry([primary, secondary], sleep=lambda _: None)
    registry.set_policy("primary", ToolPolicy(fallbacks=("secondary",)))

    result = registry.execute("primary", {})

    assert result["ok"] is False
    assert "$.query: is required" in result["error"]


def test_circuit_breaker_opens_blocks_and_recovers() -> None:
    now = [0.0]
    tool = ScriptedTool("down", [RuntimeError("boom")])
    registry = ToolRegistry([tool], clock=lambda: now[0], sleep=lambda _: None)
    registry.set_policy(
        "down",
        ToolPolicy(
            circuit_breaker=CircuitBreakerPolicy(
                failure_threshold=2,
                reset_timeout=10.0,
            )
        ),
    )

    first = registry.execute("down", {})
    second = registry.execute("down", {})

    assert first["ok"] is False and second["ok"] is False
    assert tool.calls == 2
    assert registry.breaker_state("down") == "open"

    blocked = registry.execute("down", {})

    assert blocked["ok"] is False
    assert "circuit breaker open" in blocked["error"]
    assert tool.calls == 2

    now[0] = 10.0
    tool._outcomes = [{"value": 5}]
    assert registry.breaker_state("down") == "half_open"

    recovered = registry.execute("down", {})

    assert recovered["ok"] is True
    assert registry.breaker_state("down") == "closed"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RetryPolicy(max_retries=-1),
        lambda: RetryPolicy(base_delay=-0.1),
        lambda: RetryPolicy(backoff_factor=0.5),
        lambda: RetryPolicy(retry_on=()),
        lambda: CircuitBreakerPolicy(failure_threshold=0),
        lambda: CircuitBreakerPolicy(reset_timeout=-1.0),
        lambda: ToolPolicy(max_retries=-1),
        lambda: ToolPolicy(fallbacks=("",)),
        lambda: ToolPolicy(result_schema=[]),
        lambda: ToolPolicy(semantic_validator=123),
    ],
)
def test_policy_validation_rejects_invalid_values(
    factory: Callable[[], object],
) -> None:
    with pytest.raises(ValueError):
        factory()


def test_registry_accepts_policies_and_rejects_unknown_names() -> None:
    tool = ScriptedTool("retry_me", [RuntimeError("boom"), {"value": 1}])
    registry = ToolRegistry(
        [tool],
        policies={"retry_me": ToolPolicy(max_retries=1)},
        sleep=lambda _: None,
    )

    assert registry.policy_for("retry_me") is not None
    assert registry.execute("retry_me", {})["ok"] is True

    with pytest.raises(ToolRegistryError, match="unknown tool"):
        ToolRegistry([], policies={"missing": ToolPolicy()})


class ScriptedModel:
    def __init__(self, turns: list[AssistantTurn]) -> None:
        self.turns = list(turns)
        self.calls: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        self.calls.append(list(messages))
        return self.turns.pop(0)


def test_agent_sees_retry_metadata_in_tool_message() -> None:
    tool = ScriptedTool("flaky", [RuntimeError("transient"), {"value": 42}])
    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy("flaky", ToolPolicy(max_retries=1))
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_1",
                        name="flaky",
                        arguments={},
                        raw_arguments="{}",
                    ),
                ),
            ),
            AssistantTurn(content="工具最终成功"),
        ]
    )
    agent = ToolCallingAgent(model, registry)

    result = agent.run("请调用 flaky")

    payload = json.loads(model.calls[1][-1]["content"])
    assert result.answer == "工具最终成功"
    assert payload["ok"] is True
    assert payload["attempts"] == 2

