import json
from typing import Any, Sequence

import pytest

from tool_agent.agent import AgentError, ToolCallingAgent
from tool_agent.calculator import CalculatorTool
from tool_agent.types import AssistantTurn, ToolCall, ToolSpec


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

