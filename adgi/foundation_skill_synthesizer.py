"""Bounded induction of declarative validation skills from SYNTHESIS_INPUT examples only.

This is a deliberately narrow first synthesizer: it induces JSON payload constraints
from labelled examples. It does not read VALIDATION or SEALED_TEST during induction,
does not execute generated code, and never promotes a candidate.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from .foundation_skill_ledger import add_candidate
from .foundation_skill_runtime import execute_skill


class FoundationSynthesisError(ValueError):
    """Raised when source-example data violates the synthesizer's closed input contract."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def source_example_digest(record: dict[str, Any]) -> str:
    payload = {key: value for key, value in record.items() if key != "record_sha256"}
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _kind(value: Any) -> str:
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
    raise FoundationSynthesisError(f"unsupported JSON value type: {type(value).__name__}")


def _same_type(values: list[Any]) -> str | None:
    kinds = {_kind(value) for value in values}
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds <= {"integer", "number"}:
        return "number"
    return None


def synthesize_rule_skill(source_examples: list[dict[str, Any]], *,
                            skill_id: str, task_family: str, description: str,
                            dataset_id: str, dataset_version: str,
                            code_version: str, dependency_version: str,
                            validator_version: str, generator_id: str,
                            min_positive: int = 3, min_negative: int = 2) -> dict[str, Any]:
    """Infer a schema candidate from labelled SYNTHESIS_INPUT examples; no other split is accepted."""
    for name, value in (("skill_id", skill_id), ("task_family", task_family),
                        ("description", description), ("dataset_id", dataset_id),
                        ("dataset_version", dataset_version), ("code_version", code_version),
                        ("dependency_version", dependency_version),
                        ("validator_version", validator_version), ("generator_id", generator_id)):
        if not isinstance(value, str) or not value.strip():
            raise FoundationSynthesisError(f"{name} must be a non-empty string")
    if not isinstance(source_examples, list) or not source_examples:
        raise FoundationSynthesisError("source_examples must be a non-empty list")
    ids: set[str] = set()
    hashes: set[str] = set()
    split_families: set[str] = set()
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    for index, row in enumerate(source_examples):
        if not isinstance(row, dict):
            raise FoundationSynthesisError(f"source_examples[{index}] must be an object")
        if row.get("partition") != "synthesis_input":
            raise FoundationSynthesisError("induction accepts SYNTHESIS_INPUT examples only; validation/sealed rows are forbidden")
        if row.get("task_family") != task_family:
            raise FoundationSynthesisError("mixed task_family values are not allowed in one induction run")
        record_id = row.get("id")
        if not isinstance(record_id, str) or not record_id.strip() or record_id in ids:
            raise FoundationSynthesisError("record IDs must be non-empty and unique")
        ids.add(record_id)
        split_family = row.get("split_family")
        if not isinstance(split_family, str) or not split_family.strip():
            raise FoundationSynthesisError(f"{record_id}: split_family must be a non-empty string")
        split_families.add(split_family)
        digest = row.get("record_sha256")
        if not isinstance(digest, str) or digest != source_example_digest(row):
            raise FoundationSynthesisError(f"source-example record hash mismatch: {record_id}")
        if digest in hashes:
            raise FoundationSynthesisError("duplicate source-example record hashes are not allowed")
        hashes.add(digest)
        if not isinstance(row.get("input"), dict) or not isinstance(row.get("expected_valid"), bool):
            raise FoundationSynthesisError(f"{record_id}: input object and expected_valid boolean are required")
        (positives if row["expected_valid"] else negatives).append(row["input"])
    if len(positives) < min_positive or len(negatives) < min_negative:
        return {"status": "underdetermined", "candidate": None,
                "reason": "insufficient_positive_or_negative_examples",
                "counts": {"source_examples": len(source_examples), "positive": len(positives),
                           "negative": len(negatives)}}

    positive_keys = set.intersection(*(set(row) for row in positives))
    known_keys = set.union(*(set(row) for row in positives))
    positive_values = {key: [row[key] for row in positives if key in row] for key in known_keys}

    def other_fields_are_observed(row: dict[str, Any], target: str) -> bool:
        return (set(row) == positive_keys and all(
            key in row and row[key] in positive_values[key]
            for key in positive_keys if key != target))

    properties: dict[str, Any] = {}
    inferred: dict[str, Any] = {"types": {}, "enums": {}, "ranges": {},
                                "required": [], "reject_unknown_fields": False}
    for key in sorted(known_keys):
        values = [row[key] for row in positives if key in row]
        expected_type = _same_type(values)
        if expected_type is None:
            continue
        prop: dict[str, Any] = {}
        wrong_type = any(key in row and other_fields_are_observed(row, key)
                         and _kind(row[key]) != expected_type for row in negatives)
        if wrong_type:
            prop["type"] = expected_type
            inferred["types"][key] = expected_type
        if expected_type == "string":
            enum_values = sorted(set(values))
            if 1 < len(enum_values) <= 16 and any(
                key in row and row[key] not in enum_values and other_fields_are_observed(row, key)
                for row in negatives
            ):
                prop["type"] = "string"
                prop["enum"] = enum_values
                inferred["types"][key] = "string"
                inferred["enums"][key] = enum_values
        elif expected_type in {"integer", "number"}:
            numeric = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
            if numeric:
                lower, upper = min(numeric), max(numeric)
                below = any(key in row and isinstance(row[key], (int, float))
                            and not isinstance(row[key], bool) and row[key] < lower
                            and other_fields_are_observed(row, key) for row in negatives)
                above = any(key in row and isinstance(row[key], (int, float))
                            and not isinstance(row[key], bool) and row[key] > upper
                            and other_fields_are_observed(row, key) for row in negatives)
                if below or above:
                    prop["type"] = expected_type
                    inferred["types"][key] = expected_type
                    if below:
                        prop["minimum"] = lower
                    if above:
                        prop["maximum"] = upper
                    inferred["ranges"][key] = {k: prop[k] for k in ("minimum", "maximum") if k in prop}
        if prop:
            properties[key] = prop

    # A required field is inferred only when a negative differs from the positive
    # key set by exactly that one missing key and contains no extra keys.
    required = []
    for key in sorted(positive_keys):
        if any(set(row) == positive_keys - {key} and
               all(row.get(other) in positive_values[other] for other in positive_keys if other != key)
               for row in negatives):
            required.append(key)
    inferred["required"] = required
    inferred["reject_unknown_fields"] = any(
        bool(set(row) - known_keys) and known_keys.issubset(row) and
        all(row[key] in positive_values[key] for key in positive_keys)
        for row in negatives
    )

    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    if inferred["reject_unknown_fields"]:
        schema["additionalProperties"] = False

    operators: list[dict[str, Any]] = []
    if required:
        operators.append({"name": "require_fields", "config": {"fields": required}})
    for key, values in sorted(inferred["enums"].items()):
        operators.append({"name": "enum_check", "config": {"field": key, "values": values}})
    for key, bounds in sorted(inferred["ranges"].items()):
        operators.append({"name": "range_check", "config": {"field": key, **bounds}})
    for key, expected_type in sorted(inferred["types"].items()):
        operators.append({"name": "json_type_check", "config": {"field": key, "type": expected_type}})
    if inferred["reject_unknown_fields"]:
        operators.append({"name": "reject_unknown_fields", "config": {"allowed_fields": sorted(known_keys)}})
    if not operators:
        operators = [{"name": "identity", "config": {}}]

    skill = {
        "skill_id": skill_id, "task_family": task_family, "description": description,
        "input_schema": schema,
        "output_schema": {"type": "object", "required": ["valid"],
                          "properties": {"valid": {"type": "boolean"}},
                          "additionalProperties": False},
        "operators": operators,
        "preconditions": ["Input is a decoded finite JSON object.",
                          "The candidate was induced from labelled SYNTHESIS_INPUT examples only."],
        "failure_boundaries": ["Induced constraints are hypotheses, not expert-approved policy.",
                               "No VALIDATION or SEALED_TEST examples were read during induction.",
                               "This candidate is not eligible or promoted until independent review and oracle evidence."],
        "provenance": {
            "dataset_id": dataset_id, "dataset_version": dataset_version, "source_partition": "synthesis_input",
            "source_example_ids": [row["id"] for row in source_examples],
            "source_example_hashes": [row["record_sha256"] for row in source_examples],
            "source_example_families": sorted(split_families),
            "generator_id": generator_id, "code_version": code_version,
            "dependency_version": dependency_version, "validator_version": validator_version,
        },
    }

    # Measure only source-example fit. It is not a generalization or mastery claim.
    fit = []
    for row in source_examples:
        result = execute_skill(skill, row["input"])
        predicted = result["status"] == "succeeded"
        fit.append({"id": row["id"], "expected_valid": row["expected_valid"],
                    "predicted_valid": predicted, "matched": predicted == row["expected_valid"]})
    if not all(item["matched"] for item in fit):
        return {"status": "underdetermined", "candidate": None,
                "reason": "inferred_rules_do_not_reproduce_source-example_labels",
                "counts": {"source_examples": len(source_examples), "positive": len(positives),
                           "negative": len(negatives)},
                "inference": inferred, "source_example_fit": fit}
    return {"status": "rule_candidate_synthesized", "candidate": skill,
            "counts": {"source_examples": len(source_examples), "positive": len(positives),
                       "negative": len(negatives)},
            "inference": inferred, "source_example_fit": fit,
            "assurance": "Training fit only; validation generalization, expert review, independent oracle and sealed evaluation are not established."}


def synthesize_and_record_candidate(ledger: dict[str, Any],
                                source_examples: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    report = synthesize_rule_skill(source_examples, **kwargs)
    if report["status"] != "rule_candidate_synthesized":
        return report
    artifact = add_candidate(ledger, report["candidate"])
    return {**report, "ledger_candidate": {"skill_id": kwargs["skill_id"],
            "version": artifact["version"], "state": artifact["state"],
            "artifact_sha256": artifact["artifact_sha256"]}}


def screen_rule_candidate_on_validation(skill: dict[str, Any],
                                  validation_records: list[dict[str, Any]], *,
                                  validation_run_id: str) -> dict[str, Any]:
    """Evaluate on VALIDATION only; never accepts SEALED_TEST and never promotes."""
    if not isinstance(validation_run_id, str) or not validation_run_id.strip():
        raise FoundationSynthesisError("validation_run_id must be a non-empty string")
    if not isinstance(validation_records, list) or not validation_records:
        raise FoundationSynthesisError("validation_records must be a non-empty list")
    seen: set[str] = set()
    results = []
    for index, row in enumerate(validation_records):
        if not isinstance(row, dict) or row.get("partition") != "validation":
            raise FoundationSynthesisError("candidate evaluation accepts VALIDATION records only")
        split_family = row.get("split_family")
        if not isinstance(split_family, str) or not split_family.strip():
            raise FoundationSynthesisError("validation split_family must be a non-empty string")
        if split_family in set(skill.get("provenance", {}).get("source_example_families", [])):
            raise FoundationSynthesisError("validation split family overlaps SYNTHESIS_INPUT lineage")
        record_id = row.get("id")
        if not isinstance(record_id, str) or not record_id.strip() or record_id in seen:
            raise FoundationSynthesisError("validation record IDs must be non-empty and unique")
        seen.add(record_id)
        if row.get("record_sha256") != source_example_digest(row):
            raise FoundationSynthesisError(f"validation record hash mismatch: {record_id}")
        if not isinstance(row.get("input"), dict) or not isinstance(row.get("expected_valid"), bool):
            raise FoundationSynthesisError(f"{record_id}: input and expected_valid are required")
        execution = execute_skill(skill, row["input"])
        predicted = execution["status"] == "succeeded"
        results.append({"id": record_id, "expected_valid": row["expected_valid"],
                        "predicted_valid": predicted, "matched": predicted == row["expected_valid"]})
    passed = all(item["matched"] for item in results)
    report = {"status": "passed" if passed else "failed",
              "validation_run_id": validation_run_id,
              "validation_split": "validation",
              "validation_count": len(results),
              "correct_count": sum(item["matched"] for item in results),
              "validation_pass_count": sum(item["matched"] for item in results),
              "accuracy": sum(item["matched"] for item in results) / len(results),
              "results": results, "independent_oracle_required": True,
              "sealed_test_accessed": False, "promotion_performed": False,
              "assurance": "VALIDATION screening only; the same ADGI interpreter is not an independent oracle."}
    report["validation_dataset_sha256"] = hashlib.sha256(
        _canonical([row["record_sha256"] for row in validation_records]).encode("utf-8")).hexdigest()
    report["validation_report_sha256"] = hashlib.sha256(_canonical(report).encode("utf-8")).hexdigest()
    return report
