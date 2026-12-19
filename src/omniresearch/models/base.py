from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_ollama_tool(self) -> dict[str, Any]:
        return self.to_openai_tool()


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = "{}"
    arguments_error: str | None = None


@dataclass(frozen=True)
class AssistantTurn:
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    raw: dict[str, Any] | None = None


class BaseModel(Protocol):
    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        ...


Model = BaseModel


class Tool(Protocol):
    spec: ToolSpec

    def execute(self, arguments: dict[str, Any]) -> Any:
        ...

