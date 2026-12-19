from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Sequence

from .types import AssistantTurn, ToolCall, ToolSpec


class ModelError(RuntimeError):
    pass


class OpenAICompatibleModel:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")
        if not model:
            raise ValueError("model is required")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn:
        payload = {
            "model": self.model,
            "messages": list(messages),
            "tools": [tool.to_openai_tool() for tool in tools],
            "tool_choice": "auto",
        }
        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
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
            raise ModelError(f"model request failed with HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ModelError(f"model request failed: {exc.reason}") from exc

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelError("model returned invalid JSON") from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ModelError("model response contains no choices")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ModelError("model response contains no assistant message")

        return AssistantTurn(
            content=self._content_to_text(message.get("content")),
            tool_calls=tuple(self._parse_tool_calls(message.get("tool_calls"))),
            raw=message,
        )

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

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
            raise ModelError("assistant tool_calls must be a list")

        calls = []
        for index, raw in enumerate(raw_calls, start=1):
            if not isinstance(raw, dict):
                raise ModelError("assistant tool call must be an object")
            function = raw.get("function")
            if not isinstance(function, dict):
                raise ModelError("assistant tool call has no function object")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise ModelError("assistant tool call has no function name")
            raw_arguments = function.get("arguments", "{}")
            if not isinstance(raw_arguments, str):
                raw_arguments = json.dumps(raw_arguments, ensure_ascii=False)

            arguments: dict[str, Any] = {}
            arguments_error = None
            try:
                parsed = json.loads(raw_arguments)
                if not isinstance(parsed, dict):
                    raise ValueError("arguments must decode to a JSON object")
                arguments = parsed
            except (json.JSONDecodeError, ValueError) as exc:
                arguments_error = str(exc)

            calls.append(
                ToolCall(
                    id=str(raw.get("id") or f"call_{index}"),
                    name=name,
                    arguments=arguments,
                    raw_arguments=raw_arguments,
                    arguments_error=arguments_error,
                )
            )
        return calls

