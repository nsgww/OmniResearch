import json
from typing import Any, Sequence

import pytest

from omniresearch.agent.loop import AgentError, ToolCallingAgent
from omniresearch.models.base import AssistantTurn, ToolCall, ToolSpec
from omniresearch.tools.calculator import CalculatorTool
from omniresearch.tools.registry import ToolRegistryError


class ScriptedModel:
    def __init__(self, turns: list[AssistantTurn]) -> None:
        self.turns = turns
        self.calls: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        self.calls.append([dict(message) for message in messages])
        return self.turns.pop(0)


def test_agent_calls_tool_reads_result_and_answers() -> None:
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_1",
                        name="calculator",
                        arguments={"expression": "128 * 37"},
                        raw_arguments='{"expression": "128 * 37"}',
                    ),
                ),
            ),
            AssistantTurn(content="128 * 37 = 4736"),
        ]
    )
    agent = ToolCallingAgent(model, [CalculatorTool()])

    result = agent.run("帮我计算 128 * 37")

    assert result.answer == "128 * 37 = 4736"
    assert result.steps == 2
    assert len(model.calls) == 2
    assert model.calls[1][-1]["role"] == "tool"
    tool_payload = json.loads(model.calls[1][-1]["content"])
    assert tool_payload["ok"] is True
    assert tool_payload["result"]["value"] == 4736


def test_agent_feeds_tool_errors_back_to_model() -> None:
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_bad",
                        name="missing_tool",
                        arguments={},
                        raw_arguments="{}",
                    ),
                ),
            ),
            AssistantTurn(content="工具不可用。"),
        ]
    )
    agent = ToolCallingAgent(model, [CalculatorTool()])

    result = agent.run("do something")

    assert result.answer == "工具不可用。"
    tool_payload = json.loads(model.calls[1][-1]["content"])
    assert tool_payload["ok"] is False
    assert "unknown tool" in tool_payload["error"]


def test_agent_reports_malformed_arguments_without_crashing() -> None:
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_bad_json",
                        name="calculator",
                        raw_arguments="{not json",
                        arguments_error="Expecting property name enclosed in double quotes",
                    ),
                ),
            ),
            AssistantTurn(content="参数格式错误。"),
        ]
    )
    agent = ToolCallingAgent(model, [CalculatorTool()])

    result = agent.run("calculate")

    assert result.answer == "参数格式错误。"
    tool_payload = json.loads(model.calls[1][-1]["content"])
    assert tool_payload["ok"] is False
    assert "invalid tool arguments" in tool_payload["error"]


def test_agent_stops_at_max_steps() -> None:
    repeated_call = AssistantTurn(
        content=None,
        tool_calls=(
            ToolCall(
                id="call_loop",
                name="calculator",
                arguments={"expression": "1 + 1"},
                raw_arguments='{"expression": "1 + 1"}',
            ),
        ),
    )
    model = ScriptedModel([repeated_call, repeated_call])
    agent = ToolCallingAgent(model, [CalculatorTool()], max_steps=2)

    with pytest.raises(AgentError, match="max_steps=2"):
        agent.run("loop")


def test_agent_supports_consecutive_tool_calls() -> None:
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_1",
                        name="calculator",
                        arguments={"expression": "128 * 37"},
                        raw_arguments='{"expression": "128 * 37"}',
                    ),
                ),
            ),
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_2",
                        name="calculator",
                        arguments={"expression": "4736 + 1"},
                        raw_arguments='{"expression": "4736 + 1"}',
                    ),
                ),
            ),
            AssistantTurn(content="结果是 4737"),
        ]
    )
    agent = ToolCallingAgent(model, [CalculatorTool()])

    result = agent.run("先算 128 * 37，再加 1")

    assert result.answer == "结果是 4737"
    assert result.steps == 3
    assert [event.kind for event in result.events].count("tool_call") == 2
    assert [event.kind for event in result.events].count("tool_result") == 2
    assert len(model.calls) == 3


def test_agent_can_recover_after_tool_failure() -> None:
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_bad",
                        name="calculator",
                        arguments={"expression": "1 / 0"},
                        raw_arguments='{"expression": "1 / 0"}',
                    ),
                ),
            ),
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_retry",
                        name="calculator",
                        arguments={"expression": "1 + 0"},
                        raw_arguments='{"expression": "1 + 0"}',
                    ),
                ),
            ),
            AssistantTurn(content="1 / 0 不能计算，1 + 0 = 1"),
        ]
    )
    agent = ToolCallingAgent(model, [CalculatorTool()])

    result = agent.run("计算 1 / 0，失败就改算 1 + 0")

    assert result.steps == 3
    failed = json.loads(model.calls[1][-1]["content"])
    recovered = json.loads(model.calls[2][-1]["content"])
    assert failed["ok"] is False
    assert "division by zero" in failed["error"]
    assert recovered["ok"] is True
    assert recovered["result"]["value"] == 1


def test_agent_returns_validation_error_to_model() -> None:
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_missing_arg",
                        name="calculator",
                        arguments={},
                        raw_arguments="{}",
                    ),
                ),
            ),
            AssistantTurn(content="缺少 expression 参数。"),
        ]
    )
    agent = ToolCallingAgent(model, [CalculatorTool()])

    result = agent.run("calculate")

    tool_payload = json.loads(model.calls[1][-1]["content"])
    assert result.answer == "缺少 expression 参数。"
    assert tool_payload["ok"] is False
    assert "expression: is required" in tool_payload["error"]


def test_agent_executes_all_calls_from_one_turn() -> None:
    model = ScriptedModel(
        [
            AssistantTurn(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_a",
                        name="calculator",
                        arguments={"expression": "1 + 1"},
                        raw_arguments='{"expression": "1 + 1"}',
                    ),
                    ToolCall(
                        id="call_b",
                        name="calculator",
                        arguments={"expression": "2 + 2"},
                        raw_arguments='{"expression": "2 + 2"}',
                    ),
                ),
            ),
            AssistantTurn(content="两个结果分别是 2 和 4"),
        ]
    )
    agent = ToolCallingAgent(model, [CalculatorTool()])

    result = agent.run("计算 1 + 1 和 2 + 2")

    tool_messages = [
        json.loads(message["content"])
        for message in model.calls[1]
        if message.get("role") == "tool"
    ]
    assert result.answer == "两个结果分别是 2 和 4"
    assert [payload["result"]["value"] for payload in tool_messages] == [2, 4]


def test_agent_does_not_call_tool_when_model_answers_directly() -> None:
    model = ScriptedModel([AssistantTurn(content="你好，有什么可以帮你？")])
    agent = ToolCallingAgent(model, [CalculatorTool()])

    result = agent.run("你好")

    assert result.answer == "你好，有什么可以帮你？"
    assert result.steps == 1
    assert all(event.kind != "tool_call" for event in result.events)


def test_agent_rejects_duplicate_tool_names() -> None:
    with pytest.raises(ToolRegistryError, match="duplicate tool name"):
        ToolCallingAgent(
            ScriptedModel([]),
            [CalculatorTool(), CalculatorTool()],
        )

