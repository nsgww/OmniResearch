from __future__ import annotations

import ast
import math
from typing import Any

from ..models.base import ToolSpec


class CalculatorError(ValueError):
    pass


_MAX_EXPRESSION_LENGTH = 500
_MAX_AST_NODES = 200
_MAX_EXPONENT = 1000
_MAX_INTEGER_BITS = 8192


def _normalize_expression(expression: str) -> str:
    if not isinstance(expression, str):
        raise CalculatorError("expression must be a string")

    normalized = expression.strip()
    if not normalized:
        raise CalculatorError("expression is empty")
    if len(normalized) > _MAX_EXPRESSION_LENGTH:
        raise CalculatorError("expression is too long")

    translation = str.maketrans(
        {
            "×": "*",
            "✕": "*",
            "÷": "/",
            "−": "-",
            "–": "-",
            "—": "-",
            "（": "(",
            "）": ")",
            "^": "**",
        }
    )
    return normalized.translate(translation)


def _validate_result(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculatorError("expression did not produce a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise CalculatorError("result is not finite")
    if isinstance(value, int) and value.bit_length() > _MAX_INTEGER_BITS:
        raise CalculatorError("result is too large")
    return value


def _evaluate_node(node: ast.AST, depth: int = 0) -> int | float:
    if depth > 100:
        raise CalculatorError("expression is nested too deeply")

    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body, depth + 1)

    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise CalculatorError("only numeric constants are allowed")
        return _validate_result(node.value)

    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_node(node.operand, depth + 1)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return _validate_result(-operand)
        raise CalculatorError("unsupported unary operator")

    if isinstance(node, ast.BinOp):
        left = _evaluate_node(node.left, depth + 1)
        right = _evaluate_node(node.right, depth + 1)

        if isinstance(node.op, ast.Add):
            return _validate_result(left + right)
        if isinstance(node.op, ast.Sub):
            return _validate_result(left - right)
        if isinstance(node.op, ast.Mult):
            return _validate_result(left * right)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise CalculatorError("division by zero")
            return _validate_result(left / right)
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise CalculatorError("division by zero")
            return _validate_result(left // right)
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise CalculatorError("division by zero")
            return _validate_result(left % right)
        if isinstance(node.op, ast.Pow):
            if not isinstance(right, int):
                raise CalculatorError("exponent must be an integer")
            if abs(right) > _MAX_EXPONENT:
                raise CalculatorError("exponent is too large")
            return _validate_result(left**right)

        raise CalculatorError("unsupported binary operator")

    raise CalculatorError(f"unsupported expression element: {type(node).__name__}")


def evaluate_expression(expression: str) -> int | float:
    normalized = _normalize_expression(expression)
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"invalid expression: {exc.msg}") from exc

    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise CalculatorError("expression is too complex")
    return _evaluate_node(tree)


class CalculatorTool:
    spec = ToolSpec(
        name="calculator",
        description=(
            "Evaluate a numeric arithmetic expression. Supports +, -, *, /, //, %, "
            "**, parentheses, and unary signs. Use this instead of calculating mentally."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression to evaluate, for example '128 * 37'.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    )

    def execute(self, arguments: dict[str, Any]) -> dict[str, Any]:
        expression = arguments.get("expression")
        if not isinstance(expression, str):
            raise CalculatorError("missing required string argument: expression")
        normalized = _normalize_expression(expression)
        value = evaluate_expression(expression)
        return {
            "expression": expression,
            "normalized_expression": normalized,
            "value": value,
        }

