from omniresearch.models.demo import extract_expression


def test_extracts_expression_from_chinese_task() -> None:
    assert extract_expression("帮我计算 128 * 37") == "128 * 37"


def test_returns_none_without_arithmetic_expression() -> None:
    assert extract_expression("你好，介绍一下你自己") is None

