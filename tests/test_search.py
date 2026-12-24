import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from omniresearch.tools.registry import ToolRegistry
from omniresearch.tools.search import SearchError, SearchTool


class SearchHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []

    def do_GET(self) -> None:
        try:
            auth = self.headers["Authorization"]
        except KeyError:
            auth = ""
        self.__class__.requests.append(
            {"path": self.path, "authorization": auth}
        )
        body = json.dumps(
            {
                "results": [
                    {
                        "title": "OmniResearch",
                        "url": "https://example.com/omniresearch",
                        "snippet": "A minimal agent example.",
                    },
                    {
                        "title": "Ignored",
                        "url": "https://example.com/ignored",
                        "snippet": "Outside the requested limit.",
                    },
                ]
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        return None


def test_search_tool_calls_json_endpoint_and_normalizes_results() -> None:
    SearchHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), SearchHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        endpoint = f"http://127.0.0.1:{server.server_address[1]}/search"
        tool = SearchTool(endpoint, api_key="secret")
        result = tool.execute({"query": "tool calling agent", "limit": 1})
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result["query"] == "tool calling agent"
    assert result["results"] == [
        {
            "title": "OmniResearch",
            "url": "https://example.com/omniresearch",
            "snippet": "A minimal agent example.",
        }
    ]
    assert "q=tool+calling+agent" in SearchHandler.requests[0]["path"]
    assert "limit=1" in SearchHandler.requests[0]["path"]
    assert SearchHandler.requests[0]["authorization"] == "Bearer secret"


def test_search_tool_is_validated_by_registry() -> None:
    registry = ToolRegistry([SearchTool("https://example.com/search")])

    missing = registry.execute("search", {})
    empty = registry.execute("search", {"query": ""})
    too_many = registry.execute("search", {"query": "x", "limit": 11})

    assert "query: is required" in missing["error"]
    assert "length must be >= 1" in empty["error"]
    assert "must be <= 10" in too_many["error"]


def test_search_tool_reports_invalid_endpoint_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return b"not json"

    monkeypatch.setattr(
        "omniresearch.tools.search.urllib.request.urlopen",
        lambda request, timeout: FakeResponse(),
    )

    with pytest.raises(SearchError, match="invalid JSON"):
        SearchTool("https://example.com/search").execute({"query": "x"})
