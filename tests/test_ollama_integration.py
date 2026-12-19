import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from omniresearch.agent.loop import ToolCallingAgent
from omniresearch.models.ollama import OllamaModel
from omniresearch.tools.calculator import CalculatorTool


class OllamaHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.requests.append(payload)

        if len(self.__class__.requests) == 1:
            message = {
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
            }
        else:
            message = {
                "role": "assistant",
                "content": "128 * 37 = 4736",
            }

        body = json.dumps({"message": message, "done": True}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        return None


def test_agent_uses_ollama_tool_loop_end_to_end() -> None:
    OllamaHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        port = server.server_address[1]
        model = OllamaModel("qwen3", base_url=f"http://127.0.0.1:{port}")
        agent = ToolCallingAgent(model, [CalculatorTool()])
        result = agent.run("帮我计算 128 * 37")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.answer == "128 * 37 = 4736"
    assert result.steps == 2
    assert len(OllamaHandler.requests) == 2

    second_messages = OllamaHandler.requests[1]["messages"]
    assert second_messages[2]["role"] == "assistant"
    assert second_messages[2]["tool_calls"][0]["function"]["name"] == "calculator"
    assert second_messages[3]["role"] == "tool"
    assert second_messages[3]["tool_name"] == "calculator"
    tool_payload = json.loads(second_messages[3]["content"])
    assert tool_payload["result"]["value"] == 4736

