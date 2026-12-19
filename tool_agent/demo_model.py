from __future__ import annotations

import json
import re
from typing import Any, Sequence

from .types import AssistantTurn, ToolCall, ToolSpec


_EXPRESSION_CHARS = set("0123456789.+-*/%^()×÷−–— ")
_OPERATORS = set("+-*/%^×÷−")


def extract_expression(task: str) -> str | None:
    candidates = []
    current = []
    for char in task:
        if char in _EXPRESSION_CHARS:
            current.append(char)
        else:
            candidates.append("".join(current).strip())
            current = []
    candidates.append("".join(current).strip())

    valid = [
        candidate
        for candidate in candidates
        if any(char.isdigit() for char in candidate)
        and any(char in _OPERATORS for char in candidate)
    ]
    if not valid:
        return None
    return max(valid, key=len)


class DemoModel:
    """Scripted stand-in used to demonstrate the loop without an API key."""

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        tool_messages = [message for message in messages if message.get("role") == "tool"]
        if tool_messages:
            result = json.loads(tool_messages[-1]["content"])
            if not result.get("ok"):
                return AssistantTurn(f"工具执行失败：{result.get('error', 'unknown error')}")

            value = result["result"]["value"]
            expression = result["result"]["expression"]
            return AssistantTurn(f"{expression} = {value}")

        task = next(
            (
                message.get("content", "")
                for message in reversed(messages)
                if message.get("role") == "user"
            ),
            "",
        )
        expression = extract_expression(task)
        if expression is None:
            return AssistantTurn(
                "演示模式只支持算术表达式，例如：帮我计算 128 * 37。"
            )

        return AssistantTurn(
            content=None,
            tool_calls=(
                ToolCall(
                    id="demo_call_1",
                    name="calculator",
                    arguments={"expression": expression},
                    raw_arguments=json.dumps(
                        {"expression": expression}, ensure_ascii=False
                    ),
                ),
            ),
        )

