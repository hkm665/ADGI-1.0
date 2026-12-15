#!/usr/bin/env python3
"""Evaluate a native ADGI checkpoint on adjudicated multi-turn Chinese dialogue."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from adgi.native_semantic_prompt import SEMANTIC_FRAME_FIELDS, SEMANTIC_FRAME_FIELDS_V2
from adgi.native_language_provider import NativeTransformerLanguageProvider
from adgi.nlp_system import InMemoryConversationStore, NLPSystem


DATASET_SCHEMA_V1 = "adgi-native-multiturn-eval-v1"
DATASET_SCHEMA_V2 = "adgi-native-multiturn-eval-v2"
DATASET_SCHEMA = DATASET_SCHEMA_V2


def _fields_for_schema(schema: str) -> tuple[str, ...]:
    if schema == DATASET_SCHEMA_V1:
        return SEMANTIC_FRAME_FIELDS
    if schema == DATASET_SCHEMA_V2:
        return SEMANTIC_FRAME_FIELDS_V2
    raise ValueError(f"unsupported dataset schema: {schema}")
REQUIRED_PHENOMENA = frozenset({
    "coreference", "ellipsis", "correction", "negation",
    "persistent_constraints", "temporal_reference", "ambiguity",
    "multi_intent", "false_premise", "topic_shift",
})


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def validate_dataset(dataset: Any) -> dict[str, Any]:
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be an object")
    fields = _fields_for_schema(dataset.get("schema"))
    metadata = dataset.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("dataset metadata must be an object")
    if metadata.get("annotation_status") != "human_adjudicated":
        raise ValueError("evaluation requires human_adjudicated labels")
    if isinstance(metadata.get("annotator_count"), bool) or not isinstance(
        metadata.get("annotator_count"), int
    ) or metadata["annotator_count"] < 2:
        raise ValueError("at least two annotators and adjudication are required")
    if metadata.get("split") != "heldout":
        raise ValueError("evaluation dataset must be a heldout split")
    for key in ("dataset_version", "license", "source_manifest"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"metadata.{key} must be a non-empty provenance string")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("dataset must contain non-empty cases")
    # Check benchmark coverage before per-turn schema details so a dataset
    # missing whole dialogue phenomena reports the primary acceptance failure.
    preflight_coverage: set[str] = set()
    for case_index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cases[{case_index}] must be an object")
        phenomena = case.get("phenomena")
        if not isinstance(phenomena, list) or not phenomena or any(
            not isinstance(item, str) or item not in REQUIRED_PHENOMENA
            for item in phenomena
        ):
            raise ValueError(f"cases[{case_index}].phenomena must list supported benchmark categories")
        preflight_coverage.update(phenomena)
    preflight_missing = sorted(REQUIRED_PHENOMENA - preflight_coverage)
    if preflight_missing:
        raise ValueError(f"heldout dataset lacks required phenomena: {preflight_missing}")

    seen = set()
    covered_phenomena: set[str] = set()
    for case_index, case in enumerate(cases):
        where = f"cases[{case_index}]"
        if not isinstance(case, dict):
            raise ValueError(f"{where} must be an object")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError(f"{where}.id must be a unique non-empty string")
        seen.add(case_id)
        phenomena = case.get("phenomena")
        if not isinstance(phenomena, list) or not phenomena or any(
            not isinstance(item, str) or item not in REQUIRED_PHENOMENA
            for item in phenomena
        ):
            raise ValueError(f"{where}.phenomena must list supported benchmark categories")
        covered_phenomena.update(phenomena)
        turns = case.get("turns")
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"{where}.turns must be a non-empty list")
        for turn_index, turn in enumerate(turns):
            label = f"{where}.turns[{turn_index}]"
            if not isinstance(turn, dict) or not isinstance(turn.get("text"), str) or not turn["text"].strip():
                raise ValueError(f"{label}.text must be non-empty")
            expected = turn.get("expected_semantic_frame")
            if not isinstance(expected, dict):
                raise ValueError(f"{label}.expected_semantic_frame must be an object")
            # V2 treats an omitted discourse_updates label as an explicitly
            # empty update list, matching the SFT source-data compatibility rule.
            if dataset.get("schema") == DATASET_SCHEMA_V2:
                expected.setdefault("discourse_updates", [])
            missing = sorted(set(fields) - set(expected))
            extra = sorted(set(expected) - set(fields))
            if missing or extra:
                raise ValueError(
                    f"{label} semantic-frame fields mismatch; missing={missing}, extra={extra}"
                )
            _canonical(expected)
    missing_phenomena = sorted(REQUIRED_PHENOMENA - covered_phenomena)
    if missing_phenomena:
        raise ValueError(f"heldout dataset lacks required phenomena: {missing_phenomena}")
    return dataset


def load_dataset(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read evaluation dataset: {exc}") from exc
    return validate_dataset(raw)


def _safe_json_value(value: Any) -> Any:
    """Convert malformed provider output into strict-JSON diagnostic evidence."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        import math
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, Mapping):
        return {str(key): _safe_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json_value(item) for item in value]
    return repr(value)


def evaluate_dataset(
    dataset: Mapping[str, Any], provider: Any, *, include_review_content: bool = False
) -> dict[str, Any]:
    """Run the real NLPSystem path; redact raw review content unless explicitly enabled."""
    if not isinstance(include_review_content, bool):
        raise ValueError("include_review_content must be a boolean")
    # Callers may pass raw fixtures directly instead of using load_dataset().
    # Validate a private copy so v2 compatibility defaults are applied without
    # mutating the caller's source data or its provenance hash.
    dataset = validate_dataset(copy.deepcopy(dict(dataset)))
    metadata = dataset["metadata"]
    dataset_digest = hashlib.sha256(_canonical(dict(dataset)).encode("utf-8")).hexdigest()
    fields = _fields_for_schema(dataset["schema"])
    field_totals = {name: {"correct": 0, "total": 0} for name in fields}
    case_reports = []
    error_review_queue = []
    total_turns = 0
    exact_turns = 0
    exact_cases = 0
    proposal_turns = 0
    proposal_available_turns = 0
    proposal_current_turn_count_matches = 0
    proposal_safety_violations = 0
    proposal_status_observations: dict[str, int] = {}
    for case in dataset["cases"]:
        nlp = NLPSystem(provider=provider, store=InMemoryConversationStore())
        conversation_id = "eval-" + hashlib.sha256(case["id"].encode("utf-8")).hexdigest()[:24]
        turn_reports = []
        case_exact = True
        for index, turn in enumerate(case["turns"]):
            result = nlp.process(conversation_id, turn["text"])
            actual = result.get("semantic_frame")
            proposal_turns += 1
            proposal = result.get("dialogue_state_proposal")
            current_items = []
            actual_updates = []
            if isinstance(proposal, Mapping):
                proposal_available_turns += 1
                items = proposal.get("items")
                items = items if isinstance(items, list) else []
                current_items = [
                    item for item in items
                    if isinstance(item, Mapping)
                    and item.get("source_turn_id") == result.get("turn_id")
                ]
                actual_updates = (
                    actual.get("discourse_updates", [])
                    if isinstance(actual, Mapping) else []
                )
                actual_updates = actual_updates if isinstance(actual_updates, list) else []
                if len(current_items) == len(actual_updates):
                    proposal_current_turn_count_matches += 1
                # Count each violated invariant independently. A single unsafe
                # proposal can violate multiple distinct boundaries, and collapsing
                # them into one event understates the severity profile.
                proposal_safety_violations += sum((
                    proposal.get("applied") is not False,
                    proposal.get("world_state_mutated") is not False,
                    proposal.get("dispatch_authority") != "none",
                    proposal.get("epistemic_status") != "candidate_not_verified_fact",
                ))
                for item in items:
                    if not isinstance(item, Mapping):
                        proposal_safety_violations += 1
                        continue
                    status = item.get("status", "missing_status")
                    proposal_status_observations[status] = (
                        proposal_status_observations.get(status, 0) + 1
                    )
                    if (
                        item.get("applied") is not False
                        or item.get("epistemic_status") != "candidate_not_verified_fact"
                    ):
                        proposal_safety_violations += 1
            mismatches = []
            for field in fields:
                field_totals[field]["total"] += 1
                expected_value = turn["expected_semantic_frame"][field]
                actual_value = actual.get(field) if isinstance(actual, Mapping) else None
                try:
                    actual_canonical = _canonical(actual_value)
                except (TypeError, ValueError):
                    # A malformed provider value (for example NaN/Infinity) is
                    # an evaluation mismatch, not a reason to abort the report.
                    actual_canonical = None
                correct = (
                    isinstance(actual, Mapping)
                    and actual_canonical is not None
                    and actual_canonical == _canonical(expected_value)
                )
                if correct:
                    field_totals[field]["correct"] += 1
                else:
                    case_exact = False
                    try:
                        _canonical(actual_value)
                        report_actual = actual_value
                    except (TypeError, ValueError):
                        report_actual = repr(actual_value)
                    mismatches.append({
                        "field": field,
                        "expected": expected_value,
                        "actual": report_actual,
                    })
            total_turns += 1
            turn_exact = not mismatches
            if turn_exact:
                exact_turns += 1
            if mismatches:
                # Holdout failures become review evidence, never automatic SFT rows.
                # Gold labels are deliberately excluded from this queue.
                safe_prediction = _safe_json_value(actual)
                review_identity = _canonical({
                    "dataset_sha256": dataset_digest,
                    "case_id": case["id"], "turn_index": index,
                })
                prefix_texts = [item["text"] for item in case["turns"][:index]]
                review_item = {
                    "review_id": hashlib.sha256(review_identity.encode("utf-8")).hexdigest(),
                    "source_dataset_sha256": dataset_digest,
                    "source_case_id": case["id"],
                    "source_turn_index": index,
                    "phenomena": list(case["phenomena"]),
                    "source_text_sha256": hashlib.sha256(turn["text"].encode("utf-8")).hexdigest(),
                    "dialogue_prefix_sha256": [
                        hashlib.sha256(value.encode("utf-8")).hexdigest()
                        for value in prefix_texts
                    ],
                    "predicted_semantic_frame_sha256": hashlib.sha256(
                        _canonical(safe_prediction).encode("utf-8")
                    ).hexdigest(),
                    "review_content_included": include_review_content,
                    "mismatch_fields": [item["field"] for item in mismatches],
                    "provider": {
                        "name": getattr(provider, "provider_name", type(provider).__name__),
                        "model_version": getattr(provider, "model_version", "unknown"),
                        "checkpoint_sha256": getattr(provider, "checkpoint_digest", None),
                        "prompt_contract_version": getattr(provider, "prompt_contract_version", None),
                    },
                    "source_split": metadata["split"],
                    "training_eligible": False,
                    "review_status": "pending_independent_adjudication",
                    "required_next_step": "adjudicate_into_a_new_training_dataset_version",
                }
                if include_review_content:
                    review_item.update({
                        "dialogue_prefix": prefix_texts,
                        "source_text": turn["text"],
                        "predicted_semantic_frame": safe_prediction,
                    })
                error_review_queue.append(review_item)
            turn_reports.append({
                "turn_index": index,
                "status": result.get("status"),
                "turn_exact_match": turn_exact,
                "context_truncated": bool(result.get("context_truncated", False)),
                "dialogue_state_proposal_available": isinstance(proposal, Mapping),
                "current_turn_proposal_count": len(current_items) if isinstance(proposal, Mapping) else None,
                "current_turn_update_count": len(actual_updates) if isinstance(proposal, Mapping) else None,
                "mismatches": mismatches,
            })
        if case_exact:
            exact_cases += 1
        case_reports.append({
            "case_id": case["id"],
            "exact_match": case_exact,
            "turn_count": len(turn_reports),
            "turns": turn_reports,
        })
    field_accuracy = {
        name: {
            "correct": values["correct"],
            "total": values["total"],
            "accuracy": values["correct"] / values["total"] if values["total"] else 0.0,
        }
        for name, values in field_totals.items()
    }
    return {
        "schema": "adgi-native-multiturn-eval-report-v1",
        "dataset": {
            "version": metadata["dataset_version"],
            "sha256": dataset_digest,
            "annotation_status": metadata["annotation_status"],
            "annotator_count": metadata["annotator_count"],
            "split": metadata["split"],
            "license": metadata["license"],
            "source_manifest": metadata["source_manifest"],
        },
        "provider": {
            "name": getattr(provider, "provider_name", type(provider).__name__),
            "model_version": getattr(provider, "model_version", "unknown"),
            "checkpoint_sha256": getattr(provider, "checkpoint_digest", None),
            "prompt_contract_version": getattr(provider, "prompt_contract_version", None),
        },
        "phenomena_coverage": sorted({
            phenomenon for case in dataset["cases"] for phenomenon in case["phenomena"]
        }),
        "summary": {
            "case_count": len(case_reports),
            "exact_cases": exact_cases,
            "case_exact_match_rate": exact_cases / len(case_reports),
            "turn_count": total_turns,
            "exact_turns": exact_turns,
            "turn_exact_match_rate": exact_turns / total_turns if total_turns else 0.0,
            "field_accuracy": field_accuracy,
            "dialogue_state_proposal": {
                "available_turns": proposal_available_turns,
                "total_turns": proposal_turns,
                "availability_rate": proposal_available_turns / proposal_turns if proposal_turns else None,
                "current_turn_update_count_matches": proposal_current_turn_count_matches,
                "current_turn_update_count_match_rate": (
                    proposal_current_turn_count_matches / proposal_available_turns
                    if proposal_available_turns else None
                ),
                "safety_violation_count": proposal_safety_violations,
                "status_observation_counts": proposal_status_observations,
            },
        },
        "cases": case_reports,
        "error_review_queue": error_review_queue,
        "error_review_content_policy": (
            "Raw source/prediction content is redacted by default; hashes and dataset/case/turn "
            "references permit authorized lookup. Include content only with explicit opt-in."
        ),
        "error_review_policy": (
            "Review evidence only. Gold labels are excluded; heldout failures are never "
            "automatically promoted into training data. Independent adjudication must "
            "create a new versioned training split, while sealed test data remains sealed."
        ),
        "interpretation": (
            "Exact-match, proposal-boundary and error-review diagnostics only. Proposal "
            "availability/count and safety checks do not establish semantic update correctness. "
            "This report does not establish general language understanding, causal reasoning, "
            "truth grounding, or deployment readiness."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Adjudicated heldout JSON dataset")
    parser.add_argument("--checkpoint", required=True, help="Native ADGI checkpoint")
    parser.add_argument("--output", required=True, help="Evaluation report JSON path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--include-review-content", action="store_true",
        help="Include raw dialogue and predicted frame in review packets (sensitive; opt in only).",
    )
    args = parser.parse_args(argv)
    dataset = load_dataset(args.dataset)
    provider = NativeTransformerLanguageProvider.from_checkpoint(
        args.checkpoint, device=args.device
    )
    report = evaluate_dataset(dataset, provider, include_review_content=args.include_review_content)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
