import pytest

from omniresearch.tools.calculator import (
    CalculatorError,
    CalculatorTool,
    evaluate_expression,
)


def test_multiplies_requested_values() -> None:
    assert evaluate_expression("128 * 37") == 4736


def test_supports_parentheses_and_normalized_symbols() -> None:
    assert evaluate_expression("(2 + 3) * 4") == 20
    assert evaluate_expression("2 ^ 10") == 1024
    assert evaluate_expression("12 ÷ 3") == 4


def test_tool_returns_structured_result() -> None:
    result = CalculatorTool().execute({"expression": "128 * 37"})
    assert result["value"] == 4736
    assert result["expression"] == "128 * 37"


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo unsafe')",
        "x + 1",
        "[1, 2, 3]",
        "1 if True else 2",
        "abs(-1)",
    ],
)
def test_rejects_non_arithmetic_expressions(expression: str) -> None:
    with pytest.raises(CalculatorError):
        evaluate_expression(expression)


def test_rejects_division_by_zero() -> None:
    with pytest.raises(CalculatorError, match="division by zero"):
        evaluate_expression("1 / 0")


def test_rejects_huge_exponent() -> None:
    with pytest.raises(CalculatorError, match="exponent is too large"):
        evaluate_expression("2 ** 10000")

