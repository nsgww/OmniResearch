from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolResult:
    """Outcome of one governed tool call.

    This object is the single source of truth for six questions:
    which call ran, whether it succeeded, why it failed, whether another
    attempt could help, whether a fallback was used, and what the model sees.
    """

    tool: str
    ok: bool
    tool_call_id: str | None = None
    result: Any = None
    error: str | None = None
    error_stage: str | None = None
    retryable: bool = False
    attempts: int = 0
    executed_tool: str | None = None
    fallback_from: str | None = None
    errors: tuple[dict[str, Any], ...] = ()
    available_tools: tuple[str, ...] = ()

    @property
    def effective_tool(self) -> str:
        return self.executed_tool or self.tool

    @property
    def used_fallback(self) -> bool:
        return self.fallback_from is not None

    def to_model_content(self) -> dict[str, Any]:
        """Build the JSON-ready payload for a ``role=tool`` message."""
        if self.ok:
            payload: dict[str, Any] = {
                "ok": True,
                "tool": self.effective_tool,
                "result": self.result,
            }
            if self.attempts > 1:
                payload["attempts"] = self.attempts
            if self.used_fallback:
                payload["fallback_from"] = self.fallback_from
            if self.errors:
                payload["chain_errors"] = [dict(entry) for entry in self.errors]
            return payload

        payload = {
            "ok": False,
            "tool": self.tool,
            "error": self.error or "tool execution failed",
            "error_stage": self.error_stage or "execute",
            "retryable": self.retryable,
        }
        if self.attempts:
            payload["attempts"] = self.attempts
        if self.available_tools:
            payload["available_tools"] = list(self.available_tools)
        if self.errors:
            payload["errors"] = [dict(entry) for entry in self.errors]
        return payload

    def to_dict(self) -> dict[str, Any]:
        """Backward-compatible alias for the JSON-ready payload."""
        return self.to_model_content()

    @classmethod
    def success(
        cls,
        *,
        tool: str,
        result: Any,
        tool_call_id: str | None = None,
        executed_tool: str | None = None,
        attempts: int = 1,
        fallback_from: str | None = None,
        errors: tuple[dict[str, Any], ...] = (),
    ) -> "ToolResult":
        return cls(
            tool=tool,
            ok=True,
            tool_call_id=tool_call_id,
            result=result,
            attempts=attempts,
            executed_tool=executed_tool or tool,
            fallback_from=fallback_from,
            errors=tuple(errors),
        )

    @classmethod
    def failure(
        cls,
        *,
        tool: str,
        error: str,
        tool_call_id: str | None = None,
        stage: str = "execute",
        retryable: bool = False,
        attempts: int = 0,
        executed_tool: str | None = None,
        errors: tuple[dict[str, Any], ...] = (),
        available_tools: tuple[str, ...] = (),
    ) -> "ToolResult":
        return cls(
            tool=tool,
            ok=False,
            tool_call_id=tool_call_id,
            error=error,
            error_stage=stage,
            retryable=retryable,
            attempts=attempts,
            executed_tool=executed_tool,
            errors=tuple(errors),
            available_tools=tuple(available_tools),
        )
