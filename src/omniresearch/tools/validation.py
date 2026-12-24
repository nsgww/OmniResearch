from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ValidationError(ValueError):
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


_JSON_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def validate_arguments(
    schema: dict[str, Any],
    arguments: Any,
) -> dict[str, Any]:
    """Validate a JSON Schema subset used by tool definitions.

    Supported keywords: type, properties, required, additionalProperties,
    items, enum, minimum, maximum, minLength and maxLength.
    """
    if not isinstance(schema, dict):
        raise ValidationError("$", "schema must be an object")
    if schema.get("type", "object") != "object":
        raise ValidationError("$", "tool arguments schema must have type 'object'")
    if not isinstance(arguments, dict):
        raise ValidationError("$", "arguments must be a JSON object")

    _validate_object(schema, arguments, "$")
    return arguments


def validate_value(
    schema: dict[str, Any],
    value: Any,
    path: str = "$",
) -> Any:
    """Validate any value against the same JSON Schema subset.

    This is used for tool results, where the root value does not have to be an
    object. ``validate_arguments`` remains the stricter object-only entry point.
    """
    if not isinstance(schema, dict):
        raise ValidationError(path, "schema must be an object")
    _validate_value(schema, value, path)
    return value


def _validate_object(schema: dict[str, Any], value: dict[str, Any], path: str) -> None:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ValidationError(path, "schema properties must be an object")

    required = schema.get("required", [])
    if not isinstance(required, list) or not all(
        isinstance(item, str) for item in required
    ):
        raise ValidationError(path, "schema required must be an array of strings")

    for name in required:
        if name not in value:
            raise ValidationError(f"{path}.{name}", "is required")

    additional = schema.get("additionalProperties", True)
    if additional is False:
        extras = sorted(set(value) - set(properties))
        if extras:
            raise ValidationError(
                path,
                f"unexpected properties: {', '.join(extras)}",
            )
    elif isinstance(additional, dict):
        for name in set(value) - set(properties):
            _validate_value(additional, value[name], f"{path}.{name}")

    for name, subschema in properties.items():
        if name in value:
            _validate_value(subschema, value[name], f"{path}.{name}")


def _validate_value(schema: Any, value: Any, path: str) -> None:
    if not isinstance(schema, dict):
        raise ValidationError(path, "property schema must be an object")

    expected = schema.get("type")
    if expected is not None and not _matches_type(expected, value):
        raise ValidationError(
            path,
            f"expected {expected}, got {_type_name(value)}",
        )

    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        raise ValidationError(path, f"must be one of {enum!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if isinstance(minimum, (int, float)) and value < minimum:
            raise ValidationError(path, f"must be >= {minimum}")
        if isinstance(maximum, (int, float)) and value > maximum:
            raise ValidationError(path, f"must be <= {maximum}")

    if isinstance(value, str):
        min_length = schema.get("minLength")
        max_length = schema.get("maxLength")
        if isinstance(min_length, int) and len(value) < min_length:
            raise ValidationError(path, f"length must be >= {min_length}")
        if isinstance(max_length, int) and len(value) > max_length:
            raise ValidationError(path, f"length must be <= {max_length}")

    if isinstance(value, dict) and _type_includes(schema.get("type"), "object"):
        _validate_object(schema, value, path)

    if (
        isinstance(value, list)
        and _type_includes(schema.get("type"), "array")
        and isinstance(schema.get("items"), dict)
    ):
        for index, item in enumerate(value):
            _validate_value(schema["items"], item, f"{path}[{index}]")


def _matches_type(expected: str | list[str], value: Any) -> bool:
    if isinstance(expected, list):
        return any(_matches_type(item, value) for item in expected)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    python_type = _JSON_TYPES.get(expected)
    if python_type is None:
        raise ValidationError("$", f"unsupported schema type: {expected}")
    return isinstance(value, python_type)


def _type_includes(expected: str | list[str] | None, type_name: str) -> bool:
    if expected is None:
        return True
    if isinstance(expected, list):
        return type_name in expected
    return expected == type_name


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__

