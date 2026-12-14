"""Exact semantic-frame evaluation and holdout-leakage checks for native ADGI."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Mapping, Sequence


SEMANTIC_FRAME_FIELDS = (
    "operation_hint",
    "arguments",
    "speech_act",
    "entities",
    "relations",
    "constraints",
    "temporal_context",
    "coreferences",
    "ambiguities",
    "clarification_questions",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def assert_holdout_is_disjoint(
    evaluation_examples: Sequence[Any],
    checkpoint_metadata: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed if evaluation examples/groups overlap recorded SFT partitions."""
    evaluation_ids = {str(item.example_id) for item in evaluation_examples}
    evaluation_groups = {str(item.group_id) for item in evaluation_examples}
    train_ids = set(checkpoint_metadata.get("train_example_ids") or [])
    validation_ids = set(checkpoint_metadata.get("validation_example_ids") or [])
    train_groups = set(checkpoint_metadata.get("train_group_ids") or [])
    validation_groups = set(checkpoint_metadata.get("validation_group_ids") or [])
    if not train_ids or not validation_ids or not train_groups or not validation_groups:
        raise ValueError("checkpoint is missing SFT split provenance; holdout leakage cannot be ruled out")
    if train_groups & validation_groups:
        raise ValueError("checkpoint contains overlapping train/validation scenario groups")
    if evaluation_ids & (train_ids | validation_ids):
        raise ValueError("evaluation example IDs overlap checkpoint SFT partitions")
    if evaluation_groups & (train_groups | validation_groups):
        raise ValueError("evaluation scenario groups overlap checkpoint SFT partitions")
    if manifest is not None:
        separation = manifest.get("benchmark_separation") or {}
        if separation.get("test_holdout_used_for_training_or_tokenizer_fit") is not False:
            raise ValueError("manifest does not certify that holdout was excluded from training/tokenizer fitting")
        declared_groups = set(manifest.get("test_holdout_groups") or [])
        if not declared_groups or not evaluation_groups.issubset(declared_groups):
            raise ValueError("evaluation groups do not match manifest test_holdout_groups")


def score_semantic_frames(
    examples: Sequence[Any],
    predictions: Sequence[Mapping[str, Any] | None],
    errors: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """Compute strict frame exact match, field accuracy, and scenario-family accuracy."""
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal length")
    if errors is None:
        errors = [None] * len(examples)
    if len(errors) != len(examples):
        raise ValueError("errors must have the same length as examples")

    field_total: dict[str, int] = defaultdict(int)
    field_correct: dict[str, int] = defaultdict(int)
    family_total: dict[str, int] = defaultdict(int)
    family_correct: dict[str, int] = defaultdict(int)
    results = []
    exact_count = 0
    error_count = 0

    for example, prediction, error in zip(examples, predictions, errors):
        expected = dict(example.target)
        actual = dict(prediction) if isinstance(prediction, Mapping) else {}
        scored_fields = [field for field in SEMANTIC_FRAME_FIELDS if field in expected]
        field_matches = {}
        for field in scored_fields:
            matched = field in actual and _canonical(actual[field]) == _canonical(expected[field])
            field_total[field] += 1
            field_correct[field] += int(matched)
            field_matches[field] = matched
        unexpected_nonempty_fields = [
            field for field in SEMANTIC_FRAME_FIELDS
            if field not in expected and field in actual
            and actual[field] not in (None, [], {})
        ]
        exact = (
            prediction is not None
            and bool(scored_fields)
            and all(field_matches.values())
            and not unexpected_nonempty_fields
        )
        exact_count += int(exact)
        error_count += int(error is not None)
        family = str(example.group_id)
        family_total[family] += 1
        family_correct[family] += int(exact)
        results.append({
            "id": example.example_id,
            "group_id": family,
            "exact_match": exact,
            "field_matches": field_matches,
            "unexpected_nonempty_fields": unexpected_nonempty_fields,
            "error": error,
        })

    count = len(examples)
    return {
        "example_count": count,
        "exact_frame_matches": exact_count,
        "exact_frame_accuracy": exact_count / count if count else 0.0,
        "generation_or_parse_errors": error_count,
        "field_accuracy": {
            field: {
                "correct": field_correct[field],
                "count": field_total[field],
                "accuracy": field_correct[field] / field_total[field],
            }
            for field in sorted(field_total)
        },
        "scenario_family_accuracy": {
            family: {
                "correct": family_correct[family],
                "count": family_total[family],
                "accuracy": family_correct[family] / family_total[family],
            }
            for family in sorted(family_total)
        },
        "results": results,
    }
