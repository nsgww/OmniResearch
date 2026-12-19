from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .types import AssistantTurn, Model, Tool, ToolCall, ToolSpec


class AgentError(RuntimeError):
    pass


@dataclass(frozen=True)
class AgentEvent:
    kind: str
    step: int
    data: dict[str, Any]


@dataclass(frozen=True)
class AgentResult:
    answer: str
    messages: tuple[dict[str, Any], ...]
    events: tuple[AgentEvent, ...]
    steps: int


SYSTEM_PROMPT = """你是一个最小可用的 Tool Calling Agent。

你的工作方式：
1. 理解用户任务。
2. 如果任务需要精确计算、外部数据或执行动作，选择最合适的工具。
3. 读取工具返回结果。
4. 根据结果决定继续调用工具，还是给出最终答案。

规则：
- 不要凭空猜测工具才能提供的结果。
- 只能调用已提供的工具，不要编造工具名称。
- 工具参数必须是符合 schema 的 JSON 对象。
- 工具失败时阅读错误信息，必要时调整参数或换一种方式。
- 信息足够时停止调用工具，用简洁清晰的中文回答用户。
"""


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


class ToolCallingAgent:
    def __init__(
        self,
        model: Model,
        tools: Sequence[Tool],
        max_steps: int = 8,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self.model = model
        self.tools = {tool.spec.name: tool for tool in tools}
        if len(self.tools) != len(tools):
            raise ValueError("tool names must be unique")
        self.max_steps = max_steps
        self.on_event = on_event

    def run(self, task: str) -> AgentResult:
        if not isinstance(task, str) or not task.strip():
            raise AgentError("task must be a non-empty string")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task.strip()},
        ]
        events: list[AgentEvent] = []
        specs = [tool.spec for tool in self.tools.values()]

        for step in range(1, self.max_steps + 1):
            turn = self.model.complete(messages, specs)
            assistant_message = self._assistant_message(turn)
            messages.append(assistant_message)
            self._emit(
                events,
                AgentEvent(
                    kind="model",
                    step=step,
                    data={
                        "content": turn.content,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "name": call.name,
                                "arguments": call.arguments,
                            }
                            for call in turn.tool_calls
                        ],
                    },
                ),
            )

            if not turn.tool_calls:
                answer = (turn.content or "").strip()
                if not answer:
                    raise AgentError("model returned neither a final answer nor a tool call")
                return AgentResult(
                    answer=answer,
                    messages=tuple(messages),
                    events=tuple(events),
                    steps=step,
                )

            for call in turn.tool_calls:
                self._emit(
                    events,
                    AgentEvent(
                        kind="tool_call",
                        step=step,
                        data={
                            "id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                            "arguments_error": call.arguments_error,
                        },
                    ),
                )
                result = self._execute_tool(call)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": _json_dumps(result),
                    }
                )
                self._emit(
                    events,
                    AgentEvent(
                        kind="tool_result",
                        step=step,
                        data={"id": call.id, "name": call.name, "result": result},
                    ),
                )

        raise AgentError(
            f"agent exceeded max_steps={self.max_steps} without producing a final answer"
        )

    def _assistant_message(self, turn: AssistantTurn) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": turn.content}
        if turn.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.raw_arguments,
                    },
                }
                for call in turn.tool_calls
            ]
        return message

    def _execute_tool(self, call: ToolCall) -> dict[str, Any]:
        if call.arguments_error:
            return {
                "ok": False,
                "tool": call.name,
                "error": f"invalid tool arguments: {call.arguments_error}",
            }

        tool = self.tools.get(call.name)
        if tool is None:
            return {
                "ok": False,
                "tool": call.name,
                "error": f"unknown tool: {call.name}",
                "available_tools": sorted(self.tools),
            }

        if not isinstance(call.arguments, dict):
            return {
                "ok": False,
                "tool": call.name,
                "error": "tool arguments must be a JSON object",
            }

        try:
            value = tool.execute(call.arguments)
        except Exception as exc:
            return {
                "ok": False,
                "tool": call.name,
                "error": f"{type(exc).__name__}: {exc}",
            }

        return {"ok": True, "tool": call.name, "result": value}

    def _emit(self, events: list[AgentEvent], event: AgentEvent) -> None:
        events.append(event)
        if self.on_event is not None:
            self.on_event(event)

