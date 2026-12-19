import io
import json
from typing import Any

import pytest

from omniresearch.models.base import ModelError, ToolSpec
from omniresearch.models.ollama import OllamaModel


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def test_ollama_request_and_tool_call_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse(
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "calculator",
                                "arguments": {"expression": "128 * 37"},
                            }
                        }
                    ],
                },
                "done": True,
            }
        )

    monkeypatch.setattr(
        "omniresearch.models.ollama.urllib.request.urlopen",
        fake_urlopen,
    )
    model = OllamaModel("qwen3", base_url="127.0.0.1:11434")
    tools = [
        ToolSpec(
            name="calculator",
            description="calculate",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        )
    ]

    turn = model.complete(
        [
            {"role": "user", "content": "calculate"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "internal-id",
                        "type": "function",
                        "function": {
                            "name": "calculator",
                            "arguments": '{"expression": "1 + 1"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "internal-id",
                "name": "calculator",
                "content": '{"ok": true}',
            },
        ],
        tools,
    )

    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["payload"]["model"] == "qwen3"
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["tools"][0]["function"]["name"] == "calculator"
    assert captured["payload"]["messages"][1]["tool_calls"] == [
        {"function": {"name": "calculator", "arguments": {"expression": "1 + 1"}}}
    ]
    assert captured["payload"]["messages"][2] == {
        "role": "tool",
        "tool_name": "calculator",
        "content": '{"ok": true}',
    }
    assert turn.tool_calls[0].name == "calculator"
    assert turn.tool_calls[0].arguments == {"expression": "128 * 37"}
    assert turn.tool_calls[0].arguments_error is None


def test_ollama_accepts_string_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse(
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression": "2 + 2"}',
                            }
                        }
                    ],
                }
            }
        )

    monkeypatch.setattr(
        "omniresearch.models.ollama.urllib.request.urlopen",
        fake_urlopen,
    )
    turn = OllamaModel("qwen3").complete(
        [{"role": "user", "content": "calculate"}],
        [],
    )

    assert turn.tool_calls[0].arguments == {"expression": "2 + 2"}


def test_ollama_reports_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse({"error": "model not found"})

    monkeypatch.setattr(
        "omniresearch.models.ollama.urllib.request.urlopen",
        fake_urlopen,
    )

    with pytest.raises(ModelError, match="model not found"):
        OllamaModel("missing").complete(
            [{"role": "user", "content": "hello"}],
            [],
        )


def test_ollama_accepts_plain_text_response(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: Any, timeout: float) -> FakeResponse:
        return FakeResponse(
            {"message": {"role": "assistant", "content": "你好"}}
        )

    monkeypatch.setattr(
        "omniresearch.models.ollama.urllib.request.urlopen",
        fake_urlopen,
    )
    turn = OllamaModel("qwen3").complete(
        [{"role": "user", "content": "你好"}],
        [],
    )

    assert turn.content == "你好"
    assert turn.tool_calls == ()
