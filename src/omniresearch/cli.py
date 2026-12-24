from __future__ import annotations

import argparse
import os
import sys

from .agent.loop import AgentError, AgentEvent, ToolCallingAgent
from .models.base import ModelError
from .models.demo import DemoModel
from .models.ollama import OllamaModel
from .models.openai import OpenAICompatibleModel
from .tools.calculator import CalculatorTool
from .tools.policy import RetryPolicy, ToolPolicy
from .tools.registry import ToolRegistry
from .tools.search import SearchTool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omniresearch",
        description="Run a minimal tool-calling agent.",
    )
    parser.add_argument("task", nargs="+", help="task for the agent")
    parser.add_argument(
        "--provider",
        choices=("auto", "ollama", "openai", "demo"),
        default="auto",
        help=(
            "model provider; auto uses OpenAI when OPENAI_API_KEY is set, "
            "Ollama when OLLAMA_MODEL/OLLAMA_BASE_URL/OLLAMA_HOST is set"
        ),
    )
    parser.add_argument("--model", help="model name (for Ollama or OpenAI-compatible API)")
    parser.add_argument("--base-url", help="Ollama or OpenAI-compatible API base URL")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument(
        "--tool-retries",
        type=int,
        default=0,
        help="retry budget per tool for transient failures (default: 0)",
    )
    parser.add_argument(
        "--search-url",
        default=os.getenv("SEARCH_URL"),
        help="optional JSON search endpoint; enables the search tool",
    )
    return parser


def _event_printer(event: AgentEvent) -> None:
    if event.kind == "tool_call":
        print(
            f"[{event.step}] 调用工具 {event.data['name']} "
            f"{event.data['arguments']}"
        )
    elif event.kind == "tool_result":
        print(f"[{event.step}] 工具结果 {event.data['result']}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    args = build_parser().parse_args(argv)
    task = " ".join(args.task)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    ollama_model_name = args.model or os.getenv("OLLAMA_MODEL", "").strip()
    ollama_configured = bool(
        ollama_model_name
        or os.getenv("OLLAMA_BASE_URL")
        or os.getenv("OLLAMA_HOST")
    )

    provider = args.provider
    if provider == "auto":
        if api_key:
            provider = "openai"
        elif ollama_configured:
            provider = "ollama"
        else:
            provider = "demo"

    if provider == "ollama":
        if not ollama_model_name:
            print(
                "错误: 使用 Ollama 模式需要 --model 或 OLLAMA_MODEL。",
                file=sys.stderr,
            )
            return 2
        base_url = (
            args.base_url
            or os.getenv("OLLAMA_BASE_URL")
            or os.getenv("OLLAMA_HOST")
            or "http://127.0.0.1:11434"
        )
        model = OllamaModel(model=ollama_model_name, base_url=base_url)
        print(f"使用 Ollama: {ollama_model_name} @ {base_url}", flush=True)
    elif provider == "openai":
        if not api_key:
            print(
                "错误: 使用 OpenAI-compatible 模式需要设置 OPENAI_API_KEY。",
                file=sys.stderr,
            )
            return 2
        model = OpenAICompatibleModel(
            api_key=api_key,
            model=args.model or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=args.base_url
            or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    else:
        print("提示: 未使用真实 LLM，当前为离线演示模型。", flush=True)
        model = DemoModel()

    tools = [CalculatorTool()]
    if args.search_url:
        tools.append(
            SearchTool(
                endpoint=args.search_url,
                api_key=os.getenv("SEARCH_API_KEY"),
            )
        )

    if args.tool_retries < 0:
        print("错误: --tool-retries 不能为负数。", file=sys.stderr)
        return 2

    registry = ToolRegistry(tools)
    if args.tool_retries:
        policy = ToolPolicy(retry=RetryPolicy(max_retries=args.tool_retries))
        for name in registry.names():
            registry.set_policy(name, policy)

    agent = ToolCallingAgent(
        model=model,
        tools=registry,
        max_steps=args.max_steps,
        on_event=_event_printer,
    )

    try:
        result = agent.run(task)
    except (AgentError, ModelError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1

    print(f"\n最终回答:\n{result.answer}")
    return 0

