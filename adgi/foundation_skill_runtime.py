"""Fail-closed interpreter for declarative FoundationSkill operator contracts.

Only registered, side-effect-free validators are executed. This module never
executes code, opens files, performs network access, or invokes model providers.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

from .foundation_skill_ledger import SkillLedgerError, load_active_skill, validate_skill


class SkillExecutionError(ValueError):
    """Raised when a skill contract cannot be safely interpreted."""


def _get_path(value: Any, path: str) -> tuple[bool, Any]:
    current = value
    for part in path.split("."):
        if not part or not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _type_matches(value: Any, expected: str) -> bool:
    checks = {
        "object": lambda x: isinstance(x, Mapping),
        "array": lambda x: isinstance(x, list),
        "string": lambda x: isinstance(x, str),
        "boolean": lambda x: isinstance(x, bool),
        "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
        "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(float(x)),
        "null": lambda x: x is None,
    }
    if expected not in checks:
        raise SkillExecutionError(f"unsupported JSON type: {expected}")
    return checks[expected](value)


def _schema_errors(value: Any, schema: dict[str, Any], prefix: str = "$") -> list[str]:
    allowed = {"type", "required", "properties", "additionalProperties",
               "enum", "minimum", "maximum"}
    unknown = set(schema) - allowed
    if unknown:
        return [f"{prefix}: unsupported schema keywords: {sorted(unknown)}"]
    errors = []
    expected = schema.get("type")
    if expected and not _type_matches(value, expected):
        return [f"{prefix}: expected {expected}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{prefix}: value is not in enum")
    if isinstance(value, Mapping):
        required = schema.get("required", [])
        properties = schema.get("properties", {})
        if not isinstance(required, list) or any(not isinstance(x, str) for x in required):
            return [f"{prefix}: required must be a string array"]
        if not isinstance(properties, dict):
            return [f"{prefix}: properties must be an object"]
        for key in required:
            if key not in value:
                errors.append(f"{prefix}.{key}: required field missing")
        for key, child in properties.items():
            if key in value:
                if not isinstance(child, dict):
                    errors.append(f"{prefix}.{key}: property schema must be an object")
                else:
                    errors.extend(_schema_errors(value[key], child, f"{prefix}.{key}"))
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{prefix}.{key}: unknown field")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            errors.append(f"{prefix}: non-finite number")
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{prefix}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{prefix}: above maximum")
    return errors


def _run_operator(payload: Mapping[str, Any], operator: dict[str, Any]) -> list[str]:
    name = operator["name"]
    config = operator.get("config", {})
    errors: list[str] = []
    if name == "identity":
        return errors
    if name == "require_fields":
        fields = config.get("fields")
        if not isinstance(fields, list) or not fields or any(not isinstance(x, str) or not x for x in fields):
            raise SkillExecutionError("require_fields.config.fields must be a non-empty string array")
        errors.extend(f"$.{field}: required field missing" for field in fields if field not in payload)
    elif name == "enum_check":
        field, values = config.get("field"), config.get("values")
        if not isinstance(field, str) or not isinstance(values, list) or not values:
            raise SkillExecutionError("enum_check requires field and non-empty values")
        found, value = _get_path(payload, field)
        if found and value not in values:
            errors.append(f"$.{field}: value is not in enum")
    elif name == "range_check":
        field = config.get("field")
        if not isinstance(field, str):
            raise SkillExecutionError("range_check requires a field")
        found, value = _get_path(payload, field)
        if found:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                errors.append(f"$.{field}: expected finite number")
            else:
                if "minimum" in config and value < config["minimum"]:
                    errors.append(f"$.{field}: below minimum")
                if "maximum" in config and value > config["maximum"]:
                    errors.append(f"$.{field}: above maximum")
    elif name == "json_type_check":
        field, expected = config.get("field"), config.get("type")
        if not isinstance(field, str) or not isinstance(expected, str):
            raise SkillExecutionError("json_type_check requires field and type")
        found, value = _get_path(payload, field)
        if found and not _type_matches(value, expected):
            errors.append(f"$.{field}: expected {expected}")
    elif name == "reject_unknown_fields":
        allowed = config.get("allowed_fields")
        if not isinstance(allowed, list) or any(not isinstance(x, str) for x in allowed):
            raise SkillExecutionError("reject_unknown_fields requires allowed_fields")
        errors.extend(f"$.{key}: unknown field" for key in payload if key not in allowed)
    else:
        raise SkillExecutionError(f"unregistered operator: {name}")
    return errors


def execute_skill(skill: dict[str, Any], payload: Any) -> dict[str, Any]:
    """Run a bounded skill and return a deterministic validation result."""
    validate_skill(skill)
    if not isinstance(payload, Mapping):
        return {"status": "rejected", "skill_id": skill["skill_id"],
                "errors": ["$: input must be a JSON object"]}
    errors = _schema_errors(payload, skill["input_schema"])
    for operator in skill["operators"]:
        errors.extend(_run_operator(payload, operator))
    errors = list(dict.fromkeys(errors))
    return {"status": "rejected" if errors else "succeeded",
            "skill_id": skill["skill_id"], "task_family": skill["task_family"],
            "errors": errors, "output": {"valid": not errors}}


def execute_active_skill(ledger: dict[str, Any], skill_id: str, payload: Any) -> dict[str, Any]:
    active = load_active_skill(ledger, skill_id)
    result = execute_skill(active["skill"], payload)
    result.update({"skill_version": active["version"],
                   "artifact_sha256": active["artifact_sha256"]})
    return result


def payload_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
