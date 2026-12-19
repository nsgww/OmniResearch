from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from ..models.base import ToolSpec


class SearchError(RuntimeError):
    pass


class SearchTool:
    """Small web-search tool backed by a configurable JSON search endpoint."""

    spec = ToolSpec(
        name="search",
        description=(
            "Search the web for up-to-date information. Returns a list of "
            "title, url and snippet records."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 300,
                    "description": "The search query.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "default": 5,
                    "description": "Maximum number of results.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )

    def __init__(
        self,
        endpoint: str,
        api_key: str | None = None,
        timeout: float = 20.0,
    ) -> None:
        if not endpoint:
            raise ValueError("search endpoint is required")
        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout = timeout

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = arguments["query"]
        limit = arguments.get("limit", 5)
        params = urllib.parse.urlencode({"q": query, "limit": limit})
        separator = "&" if "?" in self.endpoint else "?"
        request = urllib.request.Request(
            f"{self.endpoint}{separator}{params}",
            headers={
                "Accept": "application/json",
                "User-Agent": "omniresearch/0.1",
                **(
                    {"Authorization": f"Bearer {self.api_key}"}
                    if self.api_key
                    else {}
                ),
            },
            method="GET",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise SearchError(f"search failed with HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise SearchError(f"search failed: {exc.reason}") from exc

        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise SearchError("search endpoint returned invalid JSON") from exc

        results = data.get("results", data) if isinstance(data, dict) else data
        if not isinstance(results, list):
            raise SearchError("search endpoint must return a list of results")

        normalized = []
        for item in results[:limit]:
            if not isinstance(item, dict):
                continue
            normalized.append(
                {
                    "title": str(item.get("title", "")),
                    "url": str(item.get("url", "")),
                    "snippet": str(item.get("snippet", item.get("content", ""))),
                }
            )
        return {"query": query, "results": normalized}

