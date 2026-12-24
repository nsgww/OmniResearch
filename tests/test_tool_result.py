import json
from typing import Any, Sequence

from omniresearch.agent.loop import ToolCallingAgent
from omniresearch.models.base import AssistantTurn, ToolCall, ToolSpec
from omniresearch.tools.policy import RetryPolicy, ToolPolicy
from omniresearch.tools.registry import ToolRegistry
from omniresearch.tools.result import ToolResult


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


def test_success_answers_which_call_and_what_happened() -> None:
    registry = ToolRegistry([ScriptedTool("echo", [{"value": 1}])])

    result = registry.execute_result(
        "echo",
        {},
        tool_call_id="call_42",
    )

    assert isinstance(result, ToolResult)
    assert result.tool == "echo"
    assert result.effective_tool == "echo"
    assert result.tool_call_id == "call_42"
    assert result.ok is True
    assert result.error is None
    assert result.error_stage is None
    assert result.retryable is False
    assert result.used_fallback is False
    assert result.attempts == 1
    assert result.result == {"value": 1}


def test_failure_reports_reason_stage_and_available_tools() -> None:
    registry = ToolRegistry([ScriptedTool("echo", [{}])])

    result = registry.execute_result("missing", {}, tool_call_id="call_x")

    assert result.ok is False
    assert result.tool_call_id == "call_x"
    assert result.error == "unknown tool: missing"
    assert result.error_stage == "lookup"
    assert result.retryable is False
    assert result.available_tools == ("echo",)


def test_argument_failure_is_not_retryable_by_default() -> None:
    tool = ScriptedTool("strict", [{}])
    tool.spec = make_spec(
        "strict",
        properties={"query": {"type": "string"}},
        required=["query"],
    )
    registry = ToolRegistry([tool])

    result = registry.execute_result("strict", {})

    assert result.ok is False
    assert result.error_stage == "arguments"
    assert result.retryable is False
    assert "query: is required" in result.error
    assert tool.calls == 0


def test_retry_exhausted_marks_retryable_and_counts_attempts() -> None:
    tool = ScriptedTool("flaky", [RuntimeError("transient")])
    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy("flaky", ToolPolicy(max_retries=1))

    result = registry.execute_result("flaky", {}, tool_call_id="call_r")

    assert result.ok is False
    assert result.error == "RuntimeError: transient"
    assert result.error_stage == "execute"
    assert result.retryable is True
    assert result.attempts == 2
    assert len(result.errors) == 2
    assert [entry["attempt"] for entry in result.errors] == [1, 2]


def test_non_retryable_exception_is_flagged_not_retryable() -> None:
    tool = ScriptedTool("typed", [RuntimeError("fatal")])
    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy(
        "typed",
        ToolPolicy(retry=RetryPolicy(max_retries=2, retry_on=(ValueError,))),
    )

    result = registry.execute_result("typed", {})

    assert result.ok is False
    assert result.retryable is False
    assert result.attempts == 1
    assert tool.calls == 1


def test_fallback_answer_when_primary_fails() -> None:
    primary = ScriptedTool("primary", [RuntimeError("down")])
    secondary = ScriptedTool("secondary", [{"value": 7}])
    registry = ToolRegistry([primary, secondary], sleep=lambda _: None)
    registry.set_policy("primary", ToolPolicy(fallbacks=("secondary",)))

    result = registry.execute_result("primary", {}, tool_call_id="call_f")

    assert result.ok is True
    assert result.tool == "primary"
    assert result.effective_tool == "secondary"
    assert result.tool_call_id == "call_f"
    assert result.used_fallback is True
    assert result.fallback_from == "primary"
    assert result.result == {"value": 7}
    assert len(result.errors) >= 1


def test_result_schema_failure_uses_format_stage() -> None:
    tool = ScriptedTool("bad_shape", [{"value": "text"}])
    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy(
        "bad_shape",
        ToolPolicy(
            max_retries=0,
            result_schema={
                "type": "object",
                "properties": {"value": {"type": "number"}},
                "required": ["value"],
            },
        ),
    )

    result = registry.execute_result("bad_shape", {})

    assert result.ok is False
    assert result.error_stage == "format"
    assert "invalid tool result" in result.error


def test_semantic_failure_uses_semantic_stage() -> None:
    tool = ScriptedTool("negative", [{"value": -1}])

    def positive(arguments: dict[str, Any], value: Any) -> str:
        return True if value["value"] > 0 else "value must be positive"

    registry = ToolRegistry([tool], sleep=lambda _: None)
    registry.set_policy(
        "negative",
        ToolPolicy(max_retries=0, semantic_validator=positive),
    )

    result = registry.execute_result("negative", {})

    assert result.ok is False
    assert result.error_stage == "semantic"
    assert "value must be positive" in result.error


def test_model_content_minimal_success_and_rich_failure() -> None:
    success = ToolResult.success(tool="calc", result={"value": 4736})
    assert success.to_model_content() == {
        "ok": True,
        "tool": "calc",
        "result": {"value": 4736},
    }

    failure = ToolResult.failure(
        tool="calc",
        error="CalculatorError: division by zero",
        stage="execute",
        retryable=True,
        attempts=2,
        errors=(
            {"tool": "calc", "attempt": 1, "error": "boom", "stage": "execute"},
        ),
    )
    payload = failure.to_model_content()
    assert payload["ok"] is False
    assert payload["error"] == "CalculatorError: division by zero"
    assert payload["error_stage"] == "execute"
    assert payload["retryable"] is True
    assert payload["attempts"] == 2
    assert payload["errors"][0]["stage"] == "execute"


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


def test_agent_threads_tool_result_into_message_and_event() -> None:
    primary = ScriptedTool("primary", [RuntimeError("down")])
    secondary = ScriptedTool("secondary", [{"value": 4736}])
    registry = ToolRegistry([primary, secondary], sleep=lambda _: None)
    registry.set_policy("primary", ToolPolicy(fallbacks=("secondary",)))
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_1",
                        name="primary",
                        arguments={},
                        raw_arguments="{}",
                    ),
                ),
            ),
            AssistantTurn(content="备用工具已完成"),
        ]
    )

    result = ToolCallingAgent(model, registry).run("请调用 primary")

    tool_message = model.calls[1][-1]
    payload = json.loads(tool_message["content"])
    assert tool_message["tool_call_id"] == "call_1"
    assert payload["ok"] is True
    assert payload["tool"] == "secondary"
    assert payload["fallback_from"] == "primary"
    assert payload["result"] == {"value": 4736}
    assert "chain_errors" in payload

    event = next(event for event in result.events if event.kind == "tool_result")
    assert event.data["id"] == "call_1"
    assert event.data["ok"] is True
    assert event.data["used_fallback"] is True
    assert event.data["tool"] == "secondary"
    assert event.data["result"]["fallback_from"] == "primary"

