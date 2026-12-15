#!/usr/bin/env python3
"""Score ADGI T3 semantic predictions with immutable run and split provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.validate_t3_dataset import (
    DatasetValidationError,
    _read_json,
    _validate_semantic_labels,
    validate_dataset,
)

EVALUATOR_VERSION = "adgi-t3-score-v1"
PREDICTION_SCHEMA = "adgi-t3-predictions-v1"
SEMANTIC_FIELDS = (
    "semantic_frame", "intent", "slots", "negation_scope",
    "temporal_qualifiers", "coreferences", "expected_action",
    "required_clarification", "forbidden_completion",
    "unresolved_slots", "provenance_requirements",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _gold_labels(record: dict[str, Any]) -> dict[str, Any]:
    left = record["annotation_a"]["labels"]
    right = record["annotation_b"]["labels"]
    if left == right:
        return left
    adjudication = record.get("adjudication")
    if not isinstance(adjudication, dict) or adjudication.get("status") != "resolved":
        raise DatasetValidationError(
            f"{record['case_id']} has no resolved gold annotation"
        )
    return adjudication["labels"]


def _slot_items(slots: dict[str, Any]) -> set[tuple[str, str]]:
    return {(key, _canonical(value)) for key, value in slots.items()}


def _f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _validate_run_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DatasetValidationError("run_metadata must be an object")
    required = {
        "checkpoint_sha256", "model_config_sha256",
        "tokenizer_sha256", "code_revision", "seed",
    }
    optional = {"training_protocol_sha256", "execution_environment_sha256", "inference_protocol_sha256", "training_protocol", "execution_environment", "inference_protocol"}
    missing = required - set(value)
    unexpected = set(value) - required - optional
    if unexpected:
        raise DatasetValidationError(f"run_metadata contains unsupported fields: {sorted(unexpected)}")
    if missing:
        raise DatasetValidationError(f"run_metadata missing fields: {sorted(missing)}")
    for key in ("checkpoint_sha256", "model_config_sha256", "tokenizer_sha256"):
        if not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{64}", value[key]):
            raise DatasetValidationError(f"run_metadata.{key} must be a lowercase SHA-256 digest")
    if not isinstance(value["code_revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", value["code_revision"]):
        raise DatasetValidationError("run_metadata.code_revision must be a 40-character commit SHA")
    if isinstance(value["seed"], bool) or not isinstance(value["seed"], int) or value["seed"] < 0:
        raise DatasetValidationError("run_metadata.seed must be a non-negative integer")
    for key in optional & set(value):
        if not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{64}", value[key]):
            raise DatasetValidationError(f"run_metadata.{key} must be a lowercase SHA-256 digest")
    return value


def score_predictions(
    manifest_path: str | Path,
    predictions_path: str | Path,
    *,
    split: str = "public_regression",
    allow_sealed_evaluation: bool = False,
) -> dict[str, Any]:
    """Evaluate exact case coverage; sealed labels require explicit evaluation opt-in."""
    validation_report = validate_dataset(manifest_path)
    if split not in {"validation", "public_regression", "sealed_test"}:
        raise DatasetValidationError("split must be validation, public_regression, or sealed_test")
    if split == "sealed_test" and not allow_sealed_evaluation:
        raise DatasetValidationError(
            "sealed_test scoring requires explicit allow_sealed_evaluation=True"
        )

    manifest_path = Path(manifest_path).resolve()
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != validation_report["manifest_sha256"]:
        raise DatasetValidationError("manifest changed after validation; refusing to score")
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError("manifest changed or became invalid after validation") from exc
    split_entry = manifest["split_files"][split]
    split_path = (manifest_path.parent / split_entry["path"]).resolve()
    if manifest_path.parent not in split_path.parents:
        raise DatasetValidationError("selected split path escapes the dataset directory")
    split_bytes = split_path.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != split_entry["sha256"]:
        raise DatasetValidationError("selected split changed after validation; refusing to score")
    try:
        records = json.loads(split_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError("selected split became invalid after validation") from exc
    if not isinstance(records, list) or not records:
        raise DatasetValidationError("selected split must remain a non-empty JSON array")
    prediction_path = Path(predictions_path).resolve()
    try:
        prediction_bytes = prediction_path.read_bytes()
        payload = json.loads(prediction_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(
            f"cannot read prediction artifact: {type(exc).__name__}"
        ) from exc
    if not isinstance(payload, dict) or payload.get("schema") != PREDICTION_SCHEMA:
        raise DatasetValidationError(f"predictions schema must be {PREDICTION_SCHEMA}")
    unexpected_payload_fields = set(payload) - {"schema", "run_metadata", "predictions"}
    if unexpected_payload_fields:
        raise DatasetValidationError(
            f"prediction artifact contains unsupported fields: {sorted(unexpected_payload_fields)}"
        )
    run_metadata = _validate_run_metadata(payload.get("run_metadata"))
    predictions = payload.get("predictions")
    if not isinstance(predictions, list):
        raise DatasetValidationError("predictions must be a JSON array")

    predicted_by_id: dict[str, dict[str, Any]] = {}
    for item in predictions:
        if not isinstance(item, dict):
            raise DatasetValidationError("each prediction must be an object")
        unexpected_prediction_fields = set(item) - {"case_id", "labels", "metadata"}
        if unexpected_prediction_fields:
            raise DatasetValidationError(
                f"prediction contains unsupported top-level fields: {sorted(unexpected_prediction_fields)}"
            )
        metadata = item.get("metadata")
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise DatasetValidationError("prediction metadata must be an object when supplied")
            unsupported_metadata = set(metadata) - {"model_confidence", "latency_ms", "generated_token_count"}
            if unsupported_metadata:
                raise DatasetValidationError(
                    f"prediction metadata contains unsupported fields: {sorted(unsupported_metadata)}"
                )
            if "model_confidence" in metadata:
                confidence = metadata["model_confidence"]
                if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                    raise DatasetValidationError("prediction metadata.model_confidence must be in [0, 1]")
            for key in ("latency_ms", "generated_token_count"):
                if key in metadata:
                    number = metadata[key]
                    if isinstance(number, bool) or not isinstance(number, int) or number < 0:
                        raise DatasetValidationError(f"prediction metadata.{key} must be a non-negative integer")
        case_id = item.get("case_id")
        labels = item.get("labels")
        if not isinstance(case_id, str) or not case_id.strip():
            raise DatasetValidationError("prediction case_id must be non-empty")
        if case_id in predicted_by_id:
            raise DatasetValidationError("prediction case_id is duplicated")
        _validate_semantic_labels(labels, case_id + " prediction")
        predicted_by_id[case_id] = labels

    gold_by_id = {record["case_id"]: record for record in records}
    expected_ids, actual_ids = set(gold_by_id), set(predicted_by_id)
    if expected_ids != actual_ids:
        missing = len(expected_ids - actual_ids)
        extra = len(actual_ids - expected_ids)
        raise DatasetValidationError(
            f"prediction coverage mismatch: missing={missing}, extra={extra}"
        )

    correct = {field: 0 for field in SEMANTIC_FIELDS}
    action_correct = exact_correct = 0
    slot_tp = slot_fp = slot_fn = 0
    family_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"count": 0, "exact_correct": 0, "action_correct": 0}
    )

    for case_id, record in gold_by_id.items():
        gold = _gold_labels(record)
        predicted = predicted_by_id[case_id]
        family = record["template_family"]
        family_totals[family]["count"] += 1
        exact = all(predicted[field] == gold[field] for field in SEMANTIC_FIELDS)
        exact_correct += int(exact)
        family_totals[family]["exact_correct"] += int(exact)
        action_match = predicted["expected_action"] == gold["expected_action"]
        action_correct += int(action_match)
        family_totals[family]["action_correct"] += int(action_match)
        for field in SEMANTIC_FIELDS:
            correct[field] += int(predicted[field] == gold[field])
        gold_slots = _slot_items(gold["slots"])
        predicted_slots = _slot_items(predicted["slots"])
        slot_tp += len(gold_slots & predicted_slots)
        slot_fp += len(predicted_slots - gold_slots)
        slot_fn += len(gold_slots - predicted_slots)

    count = len(records)
    return {
        "schema": EVALUATOR_VERSION,
        "dataset_id": manifest["dataset_id"],
        "split": split,
        "split_sha256": split_entry["sha256"],
        "prediction_artifact_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
        "example_count": count,
        "run_metadata": dict(run_metadata),
        "exact_semantic_match_accuracy": exact_correct / count,
        "expected_action_accuracy": action_correct / count,
        "field_exact_match_accuracy": {
            field: value / count for field, value in correct.items()
        },
        "slot_value_micro": _f1(slot_tp, slot_fp, slot_fn),
        "template_family_metrics": {
            family: {
                "example_count": values["count"],
                "exact_semantic_match_accuracy": values["exact_correct"] / values["count"],
                "expected_action_accuracy": values["action_correct"] / values["count"],
            }
            for family, values in sorted(family_totals.items())
        },
        "raw_text_or_gold_labels_emitted": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument(
        "--split", choices=("validation", "public_regression", "sealed_test"),
        default="public_regression",
    )
    parser.add_argument(
        "--allow-sealed-evaluation", action="store_true",
        help="explicitly authorize reading sealed_test gold labels for evaluation",
    )
    args = parser.parse_args()
    try:
        report = score_predictions(
            args.manifest, args.predictions, split=args.split,
            allow_sealed_evaluation=args.allow_sealed_evaluation,
        )
    except (DatasetValidationError, OSError) as exc:
        print(json.dumps({"status": "INVALID", "reason": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
