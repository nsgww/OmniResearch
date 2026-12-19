from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Sequence

from .types import AssistantTurn, ModelError, ToolCall, ToolSpec


class OllamaModel:
    """Ollama native /api/chat adapter with tool-calling support."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        self.model = model
        self.base_url = self._normalize_base_url(base_url)
        self.timeout = timeout

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        payload = {
            "model": self.model,
            "messages": self._to_ollama_messages(messages),
            "tools": [tool.to_ollama_tool() for tool in tools],
            "stream": False,
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "minimal-tool-agent/0.1",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            raise ModelError(
                f"Ollama request failed with HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ModelError(
                f"Ollama request failed: {exc.reason}. "
                "Is `ollama serve` running and is the model installed?"
            ) from exc

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelError("Ollama returned invalid JSON") from exc

        if data.get("error"):
            raise ModelError(f"Ollama error: {data['error']}")

        message = data.get("message")
        if not isinstance(message, dict):
            raise ModelError("Ollama response contains no assistant message")

        return AssistantTurn(
            content=self._content_to_text(message.get("content")),
            tool_calls=tuple(self._parse_tool_calls(message.get("tool_calls"))),
            raw=message,
        )

    @staticmethod
    def _normalize_base_url(base_url: str) -> str:
        value = (base_url or "").strip().rstrip("/")
        if not value:
            value = "http://127.0.0.1:11434"
        if "://" not in value:
            value = f"http://{value}"
        return value

    @classmethod
    def _to_ollama_messages(
        cls,
        messages: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")

            if role == "tool":
                converted.append(
                    {
                        "role": "tool",
                        "tool_name": message.get("name", ""),
                        "content": content if isinstance(content, str) else "",
                    }
                )
                continue

            item: dict[str, Any] = {
                "role": role,
                "content": content if isinstance(content, str) else "",
            }
            if role == "assistant" and message.get("tool_calls"):
                item["tool_calls"] = cls._to_ollama_tool_calls(message["tool_calls"])
            converted.append(item)
        return converted

    @staticmethod
    def _to_ollama_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
        if not isinstance(raw_calls, list):
            return []

        converted = []
        for raw in raw_calls:
            if not isinstance(raw, dict):
                continue
            function = raw.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            converted.append(
                {"function": {"name": name, "arguments": arguments}}
            )
        return converted

    @staticmethod
    def _content_to_text(content: Any) -> str | None:
        if content is None:
            return None
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts) or None
        return str(content)

    @staticmethod
    def _parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
        if raw_calls is None:
            return []
        if not isinstance(raw_calls, list):
            raise ModelError("Ollama tool_calls must be a list")

        calls = []
        for index, raw in enumerate(raw_calls, start=1):
            if not isinstance(raw, dict):
                raise ModelError("Ollama tool call must be an object")
            function = raw.get("function")
            if not isinstance(function, dict):
                raise ModelError("Ollama tool call has no function object")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise ModelError("Ollama tool call has no function name")

            arguments: dict[str, Any] = {}
            arguments_error = None
            raw_arguments = function.get("arguments", {})
            if isinstance(raw_arguments, str):
                try:
                    parsed = json.loads(raw_arguments)
                    if not isinstance(parsed, dict):
                        raise ValueError("arguments must decode to a JSON object")
                    arguments = parsed
                except (json.JSONDecodeError, ValueError) as exc:
                    arguments_error = str(exc)
            elif isinstance(raw_arguments, dict):
                arguments = raw_arguments
            else:
                arguments_error = "arguments must be a JSON object"

            calls.append(
                ToolCall(
                    id=str(raw.get("id") or f"ollama_call_{index}"),
                    name=name,
                    arguments=arguments,
                    raw_arguments=(
                        raw_arguments
                        if isinstance(raw_arguments, str)
                        else json.dumps(raw_arguments, ensure_ascii=False)
                    ),
                    arguments_error=arguments_error,
                )
            )
        return calls

