#!/usr/bin/env python3
"""Validate provenance, annotation, split, and leakage gates for an ADGI T3 corpus."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any


class DatasetValidationError(ValueError):
    pass


REQUIRED_SPLITS = {"train", "validation", "public_regression", "sealed_test"}
APPROVED_PERMISSION = {"approved", "public_license"}


def _normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(
            f"cannot read JSON file {path.name}: {type(exc).__name__}"
        ) from exc

def _read_json_bytes(path: Path) -> tuple[bytes, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
        return raw, value
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(
            f"cannot read JSON file {path.name}: {type(exc).__name__}"
        ) from exc


def _validate_semantic_labels(labels: Any, case_id: str) -> None:
    if not isinstance(labels, dict) or not labels:
        raise DatasetValidationError(f"{case_id} annotation labels must be non-empty")
    required = {
        "semantic_frame", "intent", "slots", "negation_scope",
        "temporal_qualifiers", "coreferences", "expected_action",
        "required_clarification", "forbidden_completion",
        "unresolved_slots", "provenance_requirements",
    }
    missing = required - set(labels)
    if missing:
        raise DatasetValidationError(
            f"{case_id} annotation labels missing fields: {sorted(missing)}"
        )
    unexpected = set(labels) - required
    if unexpected:
        raise DatasetValidationError(
            f"{case_id} annotation labels contain non-semantic/unknown fields: {sorted(unexpected)}"
        )
    if not isinstance(labels["semantic_frame"], dict) or not labels["semantic_frame"]:
        raise DatasetValidationError(f"{case_id} semantic_frame must be a non-empty object")
    if not isinstance(labels["intent"], str) or not labels["intent"].strip():
        raise DatasetValidationError(f"{case_id} intent must be non-empty")
    if not isinstance(labels["slots"], dict):
        raise DatasetValidationError(f"{case_id} slots must be an object")
    if any(not isinstance(key, str) or not key.strip() for key in labels["slots"]):
        raise DatasetValidationError(f"{case_id} slot names must be non-empty strings")
    if not isinstance(labels["expected_action"], str) or labels["expected_action"] not in {"answer", "clarify", "abstain"}:
        raise DatasetValidationError(f"{case_id} expected_action is unsupported")
    for key in (
        "negation_scope", "temporal_qualifiers", "coreferences",
        "required_clarification", "forbidden_completion",
        "unresolved_slots", "provenance_requirements",
    ):
        value = labels[key]
        if not isinstance(value, list):
            raise DatasetValidationError(f"{case_id} {key} must be an array")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise DatasetValidationError(f"{case_id} {key} entries must be non-empty strings")


def validate_dataset(manifest_path: str | Path) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    manifest_bytes, manifest = _read_json_bytes(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "adgi-t3-dataset-v1":
        raise DatasetValidationError("unsupported T3 manifest schema")
    if not isinstance(manifest.get("dataset_id"), str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", manifest["dataset_id"]):
        raise DatasetValidationError("dataset_id must be a safe lowercase identifier (1-64 characters)")
    if not isinstance(manifest.get("annotation_guide_version"), str) or not manifest["annotation_guide_version"].strip():
        raise DatasetValidationError("annotation_guide_version must be non-empty")
    if manifest.get("sealed_test_access") != "evaluation_only":
        raise DatasetValidationError("sealed_test_access must be evaluation_only")

    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise DatasetValidationError("sources must be a non-empty list")
    source_ids: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            raise DatasetValidationError("each source must be an object")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip() or source_id in source_ids:
            raise DatasetValidationError("source_id values must be non-empty and unique")
        source_ids.add(source_id)
        if source.get("permission_status") not in APPROVED_PERMISSION:
            raise DatasetValidationError(f"source {source_id} lacks approved permission")
        if source.get("privacy_status") != "reviewed":
            raise DatasetValidationError(f"source {source_id} lacks privacy review")
        if not isinstance(source.get("provenance_note"), str) or not source["provenance_note"].strip():
            raise DatasetValidationError(f"source {source_id} lacks provenance_note")
        for evidence_key in ("permission_evidence_ref", "privacy_review_id", "privacy_reviewer_id", "privacy_reviewed_at"):
            if not isinstance(source.get(evidence_key), str) or not source[evidence_key].strip():
                raise DatasetValidationError(f"source {source_id} lacks {evidence_key}")
        # A timestamp string is not audit evidence unless it is parseable and
        # timezone-aware; naive local times are ambiguous across reviewers.
        try:
            reviewed_at = datetime.fromisoformat(source["privacy_reviewed_at"].replace("Z", "+00:00"))
        except ValueError as exc:
            raise DatasetValidationError(
                f"source {source_id} privacy_reviewed_at must be ISO-8601"
            ) from exc
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise DatasetValidationError(
                f"source {source_id} privacy_reviewed_at must include a timezone"
            )
        if source["permission_status"] == "public_license":
            if not isinstance(source.get("license_id"), str) or not source["license_id"].strip():
                raise DatasetValidationError(f"source {source_id} lacks license_id for public-license permission")
        elif not isinstance(source.get("permission_basis"), str) or not source["permission_basis"].strip():
            raise DatasetValidationError(f"source {source_id} lacks permission_basis")

    split_files = manifest.get("split_files")
    if not isinstance(split_files, dict) or set(split_files) != REQUIRED_SPLITS:
        raise DatasetValidationError(
            "split_files must define exactly train, validation, public_regression, sealed_test"
        )

    seen_case_ids: set[str] = set()
    seen_source_items: set[tuple[str, str]] = set()
    seen_text: dict[str, str] = {}
    family_by_split: dict[str, set[str]] = {split: set() for split in REQUIRED_SPLITS}
    counts: dict[str, int] = {}
    agreement = disagreement = adjudicated = 0
    semantic_fields = (
        "semantic_frame", "intent", "slots", "negation_scope",
        "temporal_qualifiers", "coreferences", "expected_action",
        "required_clarification", "forbidden_completion",
        "unresolved_slots", "provenance_requirements",
    )
    field_stats = {
        field: {"agreement": 0, "total": 0, "left": Counter(), "right": Counter()}
        for field in semantic_fields
    }
    file_hashes: dict[str, str] = {}

    for split in sorted(REQUIRED_SPLITS):
        entry = split_files[split]
        if not isinstance(entry, dict):
            raise DatasetValidationError(f"{split} split entry must be an object")
        relative_path, expected_hash = entry.get("path"), entry.get("sha256")
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise DatasetValidationError(f"{split} path must be non-empty")
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise DatasetValidationError(f"{split} sha256 must be a lowercase 64-character digest")
        split_path = (manifest_path.parent / relative_path).resolve()
        if manifest_path.parent not in split_path.parents:
            raise DatasetValidationError(f"{split} path escapes the dataset directory")
        split_bytes, records = _read_json_bytes(split_path)
        actual_hash = hashlib.sha256(split_bytes).hexdigest()
        if actual_hash != expected_hash:
            raise DatasetValidationError(f"{split} file SHA-256 does not match manifest")
        file_hashes[split] = actual_hash
        if not isinstance(records, list) or not records:
            raise DatasetValidationError(f"{split} must contain a non-empty JSON array")
        counts[split] = len(records)
        for record in records:
            if not isinstance(record, dict):
                raise DatasetValidationError(f"{split} contains a non-object record")
            case_id, text = record.get("case_id"), record.get("text")
            source_id, family = record.get("source_id"), record.get("template_family")
            source_item_id = record.get("source_item_id")
            if not all(isinstance(v, str) and v.strip() for v in
                       (case_id, text, source_id, family, source_item_id)):
                raise DatasetValidationError(f"{split} record lacks required provenance/text fields")
            if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", family):
                raise DatasetValidationError(
                    f"{split} template_family must be a safe lowercase identifier (1-64 characters)"
                )
            if case_id in seen_case_ids:
                raise DatasetValidationError("case_id is duplicated across splits")
            seen_case_ids.add(case_id)
            if source_id not in source_ids:
                raise DatasetValidationError(f"{split} references an unknown source_id")
            source_item_key = (source_id, source_item_id)
            if source_item_key in seen_source_items:
                raise DatasetValidationError("source item is duplicated across splits")
            seen_source_items.add(source_item_key)
            normalized = _normalized_text(text)
            if not normalized:
                raise DatasetValidationError(f"{split} contains empty normalized text")
            if normalized in seen_text:
                raise DatasetValidationError(
                    f"normalized text overlaps {seen_text[normalized]} and {split}"
                )
            seen_text[normalized] = split
            family_by_split[split].add(family)

            a, b = record.get("annotation_a"), record.get("annotation_b")
            for annotation in (a, b):
                if not isinstance(annotation, dict):
                    raise DatasetValidationError(f"{case_id} requires two independent annotations")
                if not isinstance(annotation.get("annotator_id"), str) or not annotation["annotator_id"].strip():
                    raise DatasetValidationError(f"{case_id} annotation has no annotator_id")
                _validate_semantic_labels(annotation.get("labels"), case_id)
            if a["annotator_id"] == b["annotator_id"]:
                raise DatasetValidationError(f"{case_id} annotations must come from distinct annotators")
            for field in semantic_fields:
                left_value = json.dumps(a["labels"][field], ensure_ascii=False, sort_keys=True)
                right_value = json.dumps(b["labels"][field], ensure_ascii=False, sort_keys=True)
                stats = field_stats[field]
                stats["total"] += 1
                stats["left"][left_value] += 1
                stats["right"][right_value] += 1
                if left_value == right_value:
                    stats["agreement"] += 1
            if a["labels"] == b["labels"]:
                agreement += 1
            else:
                disagreement += 1
                adj = record.get("adjudication")
                if not isinstance(adj, dict):
                    raise DatasetValidationError(f"{case_id} disagreement requires adjudication")
                adjudicator = adj.get("adjudicator_id")
                if (
                    not isinstance(adjudicator, str) or not adjudicator.strip()
                    or adjudicator in {a["annotator_id"], b["annotator_id"]}
                    or adj.get("status") != "resolved"
                ):
                    raise DatasetValidationError(
                        f"{case_id} requires a resolved third-party adjudication"
                    )
                _validate_semantic_labels(adj.get("labels"), case_id + " adjudication")
                adjudicated += 1

    if family_by_split["train"] & family_by_split["sealed_test"]:
        raise DatasetValidationError("template-family leakage between train and sealed_test")

    field_agreement = {}
    for field, stats in field_stats.items():
        total = stats["total"]
        observed = stats["agreement"] / total if total else 0.0
        item = {
            "agreement_count": stats["agreement"],
            "total": total,
            "agreement_rate": observed,
        }
        if field in {"intent", "expected_action"} and total:
            expected = sum(
                stats["left"][label] * stats["right"][label]
                for label in set(stats["left"]) | set(stats["right"])
            ) / (total * total)
            item["cohen_kappa"] = (
                (observed - expected) / (1.0 - expected)
                if abs(1.0 - expected) > 1e-12 else None
            )
        field_agreement[field] = item

    return {
        "status": "VALID",
        "dataset_id": manifest["dataset_id"],
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "split_counts": counts,
        "total_examples": sum(counts.values()),
        "annotation_agreement_count": agreement,
        "annotation_disagreement_count": disagreement,
        "adjudicated_disagreement_count": adjudicated,
        "annotation_field_agreement": field_agreement,
        "split_file_sha256": file_hashes,
        "sealed_test_access": "evaluation_only",
        "raw_text_or_labels_emitted": False,
        # These fields validate manifest completeness and syntax only. They do
        # not dereference evidence, authenticate reviewers, or establish scope.
        "permission_evidence_assurance": "metadata_only_self_attestation",
        "permission_authenticity_verified": False,
        "privacy_reviewer_identity_verified": False,
        "limitations": [
            "permission evidence references are not dereferenced or authenticated",
            "permission scope and reviewer authority are not independently verified",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="path to the T3 dataset manifest JSON")
    args = parser.parse_args()
    try:
        report = validate_dataset(args.manifest)
    except DatasetValidationError as exc:
        print(json.dumps({"status": "INVALID", "reason": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
