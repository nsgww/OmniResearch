from __future__ import annotations

import argparse
import os
import sys

from .agent import AgentError, AgentEvent, ToolCallingAgent
from .calculator import CalculatorTool
from .demo_model import DemoModel
from .openai_model import ModelError, OpenAICompatibleModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tool-agent",
        description="Run a minimal tool-calling agent.",
    )
    parser.add_argument("task", nargs="+", help="task for the agent")
    parser.add_argument(
        "--provider",
        choices=("auto", "openai", "demo"),
        default="auto",
        help="model provider; auto uses OpenAI when OPENAI_API_KEY is set",
    )
    parser.add_argument("--model", help="OpenAI-compatible model name")
    parser.add_argument("--base-url", help="OpenAI-compatible API base URL")
    parser.add_argument("--max-steps", type=int, default=8)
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

    provider = args.provider
    if provider == "auto":
        provider = "openai" if api_key else "demo"

    if provider == "openai":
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
        print("提示: 未使用真实 LLM，当前为离线演示模型。")
        model = DemoModel()

    agent = ToolCallingAgent(
        model=model,
        tools=[CalculatorTool()],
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

