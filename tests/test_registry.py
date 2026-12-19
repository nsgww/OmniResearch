from typing import Any

import pytest

from omniresearch.models.base import ToolSpec
from omniresearch.tools.calculator import CalculatorTool
from omniresearch.tools.registry import ToolRegistry, ToolRegistryError


class EchoTool:
    spec = ToolSpec(
        name="echo",
        description="echo text",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1},
                "times": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    )

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "text": arguments["text"] * arguments.get("times", 1),
        }


def test_registry_registers_and_lists_tools() -> None:
    registry = ToolRegistry([CalculatorTool(), EchoTool()])

    assert registry.names() == ["calculator", "echo"]
    assert [spec.name for spec in registry.specs()] == ["calculator", "echo"]
    assert registry.get("calculator") is not None
    assert registry.get("missing") is None


def test_registry_rejects_duplicate_tool_names() -> None:
    with pytest.raises(ToolRegistryError, match="duplicate tool name"):
        ToolRegistry([CalculatorTool(), CalculatorTool()])


def test_registry_executes_valid_call() -> None:
    registry = ToolRegistry([EchoTool()])

    result = registry.execute("echo", {"text": "ha", "times": 3})

    assert result == {"ok": True, "tool": "echo", "result": {"text": "hahaha"}}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "text: is required"),
        ({"text": 123}, "text: expected string, got integer"),
        ({"text": ""}, "text: length must be >= 1"),
        ({"text": "hi", "times": 0}, "times: must be >= 1"),
        ({"text": "hi", "times": "3"}, "times: expected integer, got string"),
        ({"text": "hi", "extra": True}, "unexpected properties: extra"),
        ("not-an-object", "arguments must be a JSON object"),
    ],
)
def test_registry_validates_arguments(
    arguments: Any,
    message: str,
) -> None:
    registry = ToolRegistry([EchoTool()])

    result = registry.execute("echo", arguments)

    assert result["ok"] is False
    assert message in result["error"]


def test_registry_reports_unknown_tool_and_keeps_calling() -> None:
    registry = ToolRegistry([EchoTool()])

    result = registry.execute("missing", {})

    assert result["ok"] is False
    assert result["available_tools"] == ["echo"]


def test_registry_parses_raw_json_arguments() -> None:
    registry = ToolRegistry([EchoTool()])

    assert registry.execute_raw("echo", '{"text": "ok"}')["ok"] is True
    assert registry.execute_raw("echo", "{broken")["ok"] is False

