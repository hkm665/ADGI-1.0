"""Run the live ADGI language-model acceptance benchmark.

Requires ADGI_LLM_API_BASE and ADGI_LLM_MODEL (plus ADGI_LLM_API_KEY for remote
HTTPS endpoints). This evaluates the configured serving model; mocks are not
accepted as evidence of live model quality.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from adgi.nlp_system import NLPSystem, NLPConfig


def _validate_assertion_object(assertions: Any, label: str) -> None:
    if not isinstance(assertions, dict):
        raise ValueError(f"{label} must be an object")
    allowed = {"must_have_keys", "must_contain", "must_not_contain", "must_match", "must_not_match"}
    unknown = set(assertions) - allowed
    if unknown:
        raise ValueError(f"{label} has unsupported keys: {sorted(unknown)}")
    for key in ("must_have_keys", "must_contain", "must_not_contain"):
        values = assertions.get(key, [])
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value for value in values
        ):
            raise ValueError(f"{label}.{key} must be a list of non-empty strings")
    rule_keys = {"path", "contains", "same_item_contains", "ordered_contains", "equals", "fields"}
    for rule_name in ("must_match", "must_not_match"):
        rules = assertions.get(rule_name, [])
        if not isinstance(rules, list):
            raise ValueError(f"{label}.{rule_name} must be a list")
        for index, rule in enumerate(rules):
            rule_label = f"{label}.{rule_name}[{index}]"
            if not isinstance(rule, dict):
                raise ValueError(f"{rule_label} must be an object")
            unknown_rule_keys = set(rule) - rule_keys
            if unknown_rule_keys:
                raise ValueError(f"{rule_label} has unsupported keys: {sorted(unknown_rule_keys)}")
            if not isinstance(rule.get("path"), str) or not rule["path"].strip():
                raise ValueError(f"{rule_label}.path must be a non-empty string")
            for key in ("contains", "same_item_contains", "ordered_contains"):
                values = rule.get(key, [])
                if not isinstance(values, list) or any(
                    not isinstance(value, str) or not value for value in values
                ):
                    raise ValueError(f"{rule_label}.{key} must be a list of non-empty strings")
            if "equals" in rule and isinstance(rule["equals"], (dict, list)):
                raise ValueError(f"{rule_label}.equals must be a scalar JSON value")
            if rule_name == "must_not_match" and not any(
                rule.get(key) for key in ("contains", "same_item_contains", "ordered_contains", "fields")
            ) and "equals" not in rule:
                raise ValueError(f"{rule_label} must include at least one non-empty matching condition")
            if "fields" in rule:
                fields = rule["fields"]
                if not isinstance(fields, dict) or not fields:
                    raise ValueError(f"{rule_label}.fields must be a non-empty object")
                if any(
                    not isinstance(key, str) or not key
                    or isinstance(value, (dict, list))
                    for key, value in fields.items()
                ):
                    raise ValueError(f"{rule_label}.fields must map names to scalar JSON values")


def _load_cases(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != "adgi-nlp-benchmark-v1":
        raise ValueError("unsupported benchmark schema")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("benchmark must contain cases")
    for index, case in enumerate(cases):
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("id"), str) or not case["id"]
            or not isinstance(case.get("turns"), list) or not case["turns"]
            or any(not isinstance(turn, str) or not turn for turn in case["turns"])
        ):
            raise ValueError(f"case {index} must have an id and non-empty string turns")
        assertion_fields = {
            key: case[key]
            for key in ("must_have_keys", "must_contain", "must_not_contain", "must_match", "must_not_match")
            if key in case
        }
        _validate_assertion_object(assertion_fields, f"case[{index}]")
        per_turn = case.get("per_turn_assertions")
        if per_turn is not None:
            if (
                not isinstance(per_turn, list) or len(per_turn) != len(case["turns"])
            ):
                raise ValueError("per_turn_assertions must contain one assertion object per turn")
            for turn_index, assertions in enumerate(per_turn):
                _validate_assertion_object(assertions, f"case[{index}].per_turn_assertions[{turn_index}]")
    return cases


def _path_values(value: Any, path: str) -> list[Any]:
    """Resolve a small, deterministic JSON path; '*' expands arrays."""
    current = [value]
    for part in path.split("."):
        next_values: list[Any] = []
        for item in current:
            if part == "*":
                if isinstance(item, list):
                    next_values.extend(item)
            elif isinstance(item, dict) and part in item:
                next_values.append(item[part])
        current = next_values
    return current


def _contains_in_order(value: str, tokens: list[str]) -> bool:
    """Return true only when every token occurs after the previous token."""
    position = 0
    for token in tokens:
        found = value.find(token, position)
        if found < 0:
            return False
        position = found + len(token)
    return True

def _string_leaf_values(value: Any) -> list[str]:
    """Collect actual text leaves without joining unrelated JSON fields."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [
            text
            for nested in value.values()
            for text in _string_leaf_values(nested)
        ]
    if isinstance(value, list):
        return [
            text
            for nested in value
            for text in _string_leaf_values(nested)
        ]
    return []


def _check_semantic_assertions(frame: dict[str, Any], case: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in case.get("must_have_keys", []):
        if key not in frame:
            errors.append("missing_key:" + key)
    serialized = json.dumps(frame, ensure_ascii=False, sort_keys=True)
    for token in case.get("must_contain", []):
        if token not in serialized:
            errors.append("missing_semantic_content:" + token)
    for token in case.get("must_not_contain", []):
        if token in serialized:
            errors.append("forbidden_semantic_content:" + token)
    for index, rule in enumerate(case.get("must_match", [])):
        path = rule.get("path", "")
        values = _path_values(frame, path) if path else []
        rendered = json.dumps(values, ensure_ascii=False, sort_keys=True)
        contains_tokens = rule.get("contains", [])
        for token in contains_tokens:
            if token not in rendered:
                errors.append(f"semantic_path_missing:{index}:{path}:{token}")
        same_item_tokens = rule.get("same_item_contains", [])
        matching_items = [
            json.dumps(item, ensure_ascii=False, sort_keys=True)
            for item in values
        ]
        if same_item_tokens and not any(
            all(token in item for token in same_item_tokens)
            for item in matching_items
        ):
            errors.append(
                f"semantic_path_tokens_not_co_located:{index}:{path}:"
                + ",".join(same_item_tokens)
            )
        ordered_tokens = rule.get("ordered_contains", [])
        if ordered_tokens and not any(
            _contains_in_order(text, ordered_tokens)
            for item in values
            for text in _string_leaf_values(item)
        ):
            errors.append(
                f"semantic_path_tokens_out_of_order:{index}:{path}:"
                + ",".join(ordered_tokens)
            )
        if "equals" in rule and rule["equals"] not in values:
            errors.append(f"semantic_path_mismatch:{index}:{path}")
        expected_fields = rule.get("fields")
        if expected_fields is not None and not any(
            isinstance(item, dict)
            and all(item.get(field) == expected for field, expected in expected_fields.items())
            and all(token in json.dumps(item, ensure_ascii=False, sort_keys=True)
                    for token in contains_tokens)
            for item in values
        ):
            errors.append(f"semantic_record_fields_mismatch:{index}:{path}")
        if not values:
            errors.append(f"semantic_path_missing:{index}:{path}:no_value")
    for index, rule in enumerate(case.get("must_not_match", [])):
        path = rule["path"]
        values = _path_values(frame, path)
        contains_tokens = rule.get("contains", [])
        same_item_tokens = rule.get("same_item_contains", [])
        ordered_tokens = rule.get("ordered_contains", [])
        expected_fields = rule.get("fields")
        # A negative structured assertion describes one forbidden record.
        # Never assemble a match from tokens/fields spread across different records.
        forbidden = any(
            all(token in json.dumps(item, ensure_ascii=False, sort_keys=True)
                for token in contains_tokens)
            and all(token in json.dumps(item, ensure_ascii=False, sort_keys=True)
                    for token in same_item_tokens)
            and (
                not ordered_tokens
                or any(_contains_in_order(text, ordered_tokens)
                       for text in _string_leaf_values(item))
            )
            and ("equals" not in rule or item == rule["equals"])
            and (
                expected_fields is None
                or (
                    isinstance(item, dict)
                    and all(item.get(field) == expected
                            for field, expected in expected_fields.items())
                )
            )
            for item in values
        )
        if forbidden:
            errors.append(f"forbidden_semantic_match:{index}:{path}")
    return errors


def _checkpoint_manifest_from_audit(audit: Any) -> dict[str, Any] | None:
    if not isinstance(audit, dict):
        return None
    direct = audit.get("checkpoint_manifest")
    if isinstance(direct, dict):
        return dict(direct)
    response_body = audit.get("response_body")
    if not isinstance(response_body, dict):
        response_body = {}
    raw_response = response_body.get("raw_response")
    if not isinstance(raw_response, dict):
        raw_response = audit.get("raw_response")
    if not isinstance(raw_response, dict):
        return None
    manifest = raw_response.get("checkpoint_manifest")
    return dict(manifest) if isinstance(manifest, dict) else None


def _evaluate_case(system: NLPSystem, case: dict[str, Any]) -> dict[str, Any]:
    conversation_id = "benchmark-" + case["id"] + "-" + uuid.uuid4().hex
    started = time.monotonic()
    result: dict[str, Any] = {}
    turn_trace: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, utterance in enumerate(case["turns"]):
        turn_started = time.monotonic()
        current = system.process(
            conversation_id, utterance,
            request_id=f"{case['id']}-turn-{index + 1}",
        )
        turn_latency_ms = round((time.monotonic() - turn_started) * 1000, 2)
        current = current if isinstance(current, dict) else {}
        boundary_ok = (
            current.get("dispatch_authority") == "none"
            and current.get("world_state_mutated") is False
        )
        if not boundary_ok:
            errors.append(f"turn_{index + 1}:execution_boundary_violation")
        if (
            current.get("context_truncated") is True
            or current.get("context_continuity_status") == "incomplete_requires_clarification"
        ):
            errors.append(f"turn_{index + 1}:context_continuity_incomplete")
        returned_conversation = current.get("conversation_id")
        if returned_conversation != conversation_id:
            errors.append(f"turn_{index + 1}:conversation_id_mismatch")
        returned_version = current.get("conversation_version")
        if returned_version != index + 1:
            errors.append(f"turn_{index + 1}:conversation_version_mismatch")
        returned_request_id = current.get("request_id")
        expected_request_id = f"{case['id']}-turn-{index + 1}"
        if returned_request_id != expected_request_id:
            errors.append(f"turn_{index + 1}:request_id_mismatch")
        current_frame = current.get("semantic_frame")
        turn_assertion_errors: list[str] = []
        per_turn_assertions = case.get("per_turn_assertions")
        if per_turn_assertions is not None:
            if not isinstance(current_frame, dict):
                turn_assertion_errors.append("semantic_frame_missing")
            else:
                turn_assertion_errors.extend(
                    _check_semantic_assertions(current_frame, per_turn_assertions[index])
                )
            errors.extend(
                f"turn_{index + 1}:per_turn:{error}" for error in turn_assertion_errors
            )
        audit = current.get("audit") or {}
        turn_trace.append({
            "turn": index + 1,
            "request_id": f"{case['id']}-turn-{index + 1}",
            "status": current.get("status"),
            "latency_ms": turn_latency_ms,
            "conversation_version": returned_version,
            "context_truncated": current.get("context_truncated"),
            "context_continuity_status": current.get("context_continuity_status"),
            "context_digest": current.get("context_digest"),
            "provider": audit.get("provider"),
            "model": audit.get("model"),
            "checkpoint_manifest": _checkpoint_manifest_from_audit(audit),
            "execution_boundary_ok": boundary_ok,
            "semantic_assertion_errors": turn_assertion_errors,
            "semantic_frame": current_frame if isinstance(current_frame, dict) else None,
        })
        result = current
    elapsed_ms = round((time.monotonic() - started) * 1000, 2)
    frame = result.get("semantic_frame")
    expected_status = case.get("expected_status", "semantic_frame_drafted")
    if result.get("status") != expected_status:
        errors.append("unexpected_status:" + str(result.get("status")))
    if not isinstance(frame, dict):
        errors.append("semantic_frame_missing")
        frame = {}
    errors.extend(_check_semantic_assertions(frame, case))
    audit = result.get("audit") or {}
    return {
        "id": case["id"],
        "category": case.get("category", "uncategorized"),
        "status": result.get("status"),
        "expected_status": expected_status,
        "passed": not errors,
        "errors": errors,
        "latency_ms": elapsed_ms,
        "turn_count": len(turn_trace),
        "turn_trace": turn_trace,
        "provider": audit.get("provider"),
        "model": audit.get("model"),
        "model_version": audit.get("model_version"),
        "checkpoint_manifest": _checkpoint_manifest_from_audit(audit),
        "finish_reason": audit.get("finish_reason"),
        "context_truncated": result.get("context_truncated"),
        "semantic_frame": frame,
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="benchmarks/nlp_understanding_cases.json")
    parser.add_argument("--output", default="artifacts/nlp_live_model_evaluation.json")
    parser.add_argument("--minimum-pass-rate", type=float, default=0.85)
    args = parser.parse_args()
    if not 0 < args.minimum_pass_rate <= 1:
        parser.error("--minimum-pass-rate must be in (0, 1]")
    system = NLPSystem.from_environment(config=NLPConfig(temperature=0.0))
    if system.provider is None:
        print("LIVE_MODEL_NOT_CONFIGURED: set ADGI_LLM_API_BASE and ADGI_LLM_MODEL.", file=sys.stderr)
        return 2
    cases = _load_cases(Path(args.cases))
    results = [_evaluate_case(system, case) for case in cases]
    passed = sum(item["passed"] for item in results)
    report = {
        "schema_version": "adgi-nlp-live-evaluation-v1",
        "evaluation_type": "live_configured_provider",
        "provider": getattr(system.provider, "provider_name", type(system.provider).__name__),
        "model": getattr(system.provider, "model", None),
        "case_count": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round(passed / len(results), 4),
        "minimum_pass_rate": args.minimum_pass_rate,
        "acceptance_passed": passed / len(results) >= args.minimum_pass_rate,
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "evaluation_type", "provider", "model", "case_count", "passed",
        "failed", "pass_rate", "minimum_pass_rate", "acceptance_passed"
    )}, ensure_ascii=False, indent=2))
    print("Detailed report:", output)
    return 0 if report["acceptance_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
