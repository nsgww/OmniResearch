from __future__ import annotations

import json
from typing import Any, Iterable

from ..models.base import Tool, ToolSpec
from .validation import ValidationError, validate_arguments


class ToolRegistryError(ValueError):
    pass


class ToolRegistry:
    """Holds tools and is the only place where tool calls are executed."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        name = tool.spec.name
        if not isinstance(name, str) or not name:
            raise ToolRegistryError("tool name must be a non-empty string")
        if name in self._tools:
            raise ToolRegistryError(f"duplicate tool name: {name}")
        self._tools[name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def execute(self, name: str, arguments: Any) -> dict[str, Any]:
        tool = self.get(name)
        if tool is None:
            return {
                "ok": False,
                "tool": name,
                "error": f"unknown tool: {name}",
                "available_tools": sorted(self._tools),
            }

        try:
            validated = validate_arguments(tool.spec.parameters, arguments)
        except ValidationError as exc:
            return {
                "ok": False,
                "tool": name,
                "error": f"invalid tool arguments: {exc}",
            }

        try:
            value = tool.execute(validated)
        except Exception as exc:
            return {
                "ok": False,
                "tool": name,
                "error": f"{type(exc).__name__}: {exc}",
            }
        return {"ok": True, "tool": name, "result": value}

    def execute_raw(self, name: str, raw_arguments: str) -> dict[str, Any]:
        try:
            arguments = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError) as exc:
            return {
                "ok": False,
                "tool": name,
                "error": f"invalid tool arguments: {exc}",
            }
        return self.execute(name, arguments)

