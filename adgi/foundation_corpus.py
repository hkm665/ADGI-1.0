"""License-aware technical corpus validation and preparation.

This module prepares auditable training candidates. It does NOT train a model,
grant source rights, or establish domain mastery. Records lacking explicit
rights approval, review, verification, or split lineage are quarantined.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "adgi.foundation.record.v1"
REQUIRED = {
    "id", "domain", "topic", "task_type", "difficulty", "scenario", "prompt",
    "reference_answer", "verification", "provenance", "license", "review",
    "split", "split_family",
}
VALID_SPLITS = {"train", "validation", "sealed_test"}
SEALED_CUSTODY_STATES = {"LOCAL_NOT_BLIND", "EXTERNAL_ATTESTATION_PENDING"}
APPROVED_LICENSE_STATUSES = {"approved_reuse"}
VERIFIED_STATES = {"passed"}
REVIEW_STATES = {"approved"}
TEXT_FIELDS = ("scenario", "prompt", "reference_answer")


class CorpusError(ValueError):
    """Raised for invalid corpus input or unsafe preparation requests."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _trigrams(value: str) -> set[str]:
    normalized = " ".join(value.casefold().split())
    if len(normalized) < 3:
        return {normalized} if normalized else set()
    return {normalized[i:i + 3] for i in range(len(normalized) - 2)}


def _similarity(left: str, right: str) -> float:
    a, b = _trigrams(left), _trigrams(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _simhash64(value: str) -> int:
    grams = _trigrams(value)
    if not grams:
        return 0
    weights = [0] * 64
    for gram in grams:
        digest = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if (digest >> bit) & 1 else -1
    return sum(1 << bit for bit, weight in enumerate(weights) if weight >= 0)


def _simhash_bands(signature: int) -> list[tuple[int, int]]:
    return [(band, (signature >> (band * 8)) & 0xFF) for band in range(8)]


def _record_fingerprint(row: dict[str, Any]) -> str:
    return _sha(_canonical({key: row.get(key) for key in TEXT_FIELDS}))


def validate_records(records: Any, *, near_duplicate_threshold: float = 0.92) -> dict[str, Any]:
    """Validate schema, provenance, split-family isolation and deduplication.

    Returns safe-to-train candidates separately from quarantined rows. Near
    duplicate detection is intentionally conservative and auditable, not semantic.
    """
    if not isinstance(records, list):
        raise CorpusError("records must be a JSON array")
    if not 0.5 <= near_duplicate_threshold <= 1.0:
        raise CorpusError("near_duplicate_threshold must be in [0.5, 1.0]")

    errors: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    family_splits: dict[str, str] = {}
    accepted: list[dict[str, Any]] = []  # TRAIN only; never mix evaluation partitions into this list.
    validation_accepted: list[dict[str, Any]] = []
    sealed_test_accepted: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    domain_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    near_buckets: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
    max_near_candidates = 5000

    for index, raw in enumerate(records):
        if not isinstance(raw, dict):
            errors.append({"index": str(index), "reason": "record must be an object"})
            continue
        row = dict(raw)
        rid = row.get("id")
        reasons: list[str] = []
        missing = sorted(REQUIRED - set(row))
        if missing:
            reasons.append("missing_fields:" + ",".join(missing))
        if not _text(rid):
            reasons.append("invalid_id")
        elif rid in seen_ids:
            reasons.append("duplicate_id")
        else:
            seen_ids.add(rid)

        for field in ("domain", "topic", "task_type", "difficulty", "scenario",
                      "prompt", "reference_answer", "split_family"):
            if not _text(row.get(field)):
                reasons.append("invalid_" + field)

        split = row.get("split")
        if split not in VALID_SPLITS:
            reasons.append("invalid_split")
        else:
            split_counts[split] += 1
        custody = row.get("custody")
        if split == "sealed_test":
            if not isinstance(custody, dict):
                reasons.append("missing_sealed_test_custody_metadata")
            elif custody.get("status") not in SEALED_CUSTODY_STATES:
                reasons.append("invalid_sealed_test_custody_status")
            elif custody.get("status") == "EXTERNAL_ATTESTATION_PENDING":
                for field in ("custodian_id", "dataset_sha256", "shard_sha256", "unseal_event_ref"):
                    if not _text(custody.get(field)):
                        reasons.append("missing_external_custody_" + field)
                if type(custody.get("query_budget_per_month")) is not int or custody["query_budget_per_month"] < 1:
                    reasons.append("invalid_external_custody_query_budget")
                if type(custody.get("min_report_k")) is not int or custody["min_report_k"] < 5:
                    reasons.append("external_custody_min_report_k_below_5")

        family = row.get("split_family")
        if _text(family) and split in VALID_SPLITS:
            prior = family_splits.setdefault(family, split)
            if prior != split:
                reasons.append("split_family_leakage")

        provenance = row.get("provenance")
        if not isinstance(provenance, dict):
            reasons.append("invalid_provenance")
        else:
            for field in ("source_id", "source_url", "source_version", "content_hash"):
                if not _text(provenance.get(field)):
                    reasons.append("missing_provenance_" + field)

        license_info = row.get("license")
        if not isinstance(license_info, dict):
            reasons.append("invalid_license")
        else:
            if license_info.get("status") not in APPROVED_LICENSE_STATUSES:
                reasons.append("license_not_approved")
            if license_info.get("reuse_allowed") is not True:
                reasons.append("reuse_not_explicitly_allowed")
            if not _text(license_info.get("spdx")):
                reasons.append("missing_license_spdx")
            evidence_url = license_info.get("evidence_url")
            if not _text(evidence_url):
                reasons.append("missing_license_evidence")
            elif (not evidence_url.startswith("https://")
                  or evidence_url.rstrip("/") == "https://creativecommons.org/publicdomain/zero/1.0"):
                reasons.append("invalid_license_evidence_url")

        review = row.get("review")
        if not isinstance(review, dict) or review.get("status") not in REVIEW_STATES:
            reasons.append("not_expert_reviewed")

        verification = row.get("verification")
        if not isinstance(verification, dict) or verification.get("status") not in VERIFIED_STATES:
            reasons.append("not_independently_verified")
        else:
            negative_case = verification.get("negative_case")
            if not isinstance(negative_case, dict):
                reasons.append("missing_negative_case")
            else:
                if not isinstance(negative_case.get("input"), dict):
                    reasons.append("invalid_negative_case_input")
                if not _text(negative_case.get("expected_failure_kind")):
                    reasons.append("missing_negative_case_expected_failure_kind")
                if negative_case.get("status") != "passed":
                    reasons.append("negative_case_not_passed")
                if not _text(negative_case.get("evidence")):
                    reasons.append("missing_negative_case_evidence")

        if all(_text(row.get(k)) for k in TEXT_FIELDS):
            fingerprint = _record_fingerprint(row)
            if fingerprint in seen_hashes:
                reasons.append("exact_duplicate_of:" + seen_hashes[fingerprint])
            else:
                seen_hashes[fingerprint] = str(rid)
                joined = "\n".join(row[k] for k in TEXT_FIELDS)
                signature = _simhash64(joined)
                candidates: dict[str, str] = {}
                overflow = False
                for bucket_key in _simhash_bands(signature):
                    for previous_id, previous_text in near_buckets.get(bucket_key, []):
                        candidates[previous_id] = previous_text
                        if len(candidates) > max_near_candidates:
                            overflow = True
                            break
                    if overflow:
                        break
                if overflow:
                    reasons.append("near_duplicate_candidate_overflow")
                else:
                    for previous_id, previous_text in candidates.items():
                        if _similarity(joined, previous_text) >= near_duplicate_threshold:
                            reasons.append("near_duplicate_of:" + previous_id)
                            break
                for bucket_key in _simhash_bands(signature):
                    near_buckets[bucket_key].append((str(rid), joined))
        else:
            fingerprint = None

        row["record_schema"] = SCHEMA_VERSION
        row["content_sha256"] = _sha(_canonical(raw))
        row["quarantine_reasons"] = sorted(set(reasons))
        if reasons:
            row["eligibility"] = "quarantined"
            quarantined.append(row)
        elif split == "train":
            row["eligibility"] = "training_eligible"
            accepted.append(row)
            domain_counts[row["domain"]] += 1
            task_counts[row["task_type"]] += 1
        elif split == "validation":
            row["eligibility"] = "evaluation_eligible"
            validation_accepted.append(row)
        else:
            row["eligibility"] = "sealed_evaluation_eligible"
            sealed_test_accepted.append(row)

    return {
        "schema_version": SCHEMA_VERSION,
        "status": ("failed" if errors else
                   "no_eligible_records" if not (accepted or validation_accepted or sealed_test_accepted) else
                   "no_training_records" if not accepted else
                   "passed_with_quarantine" if quarantined else "passed"),
        "input_count": len(records),
        "training_eligible_count": len(accepted),
        "validation_eligible_count": len(validation_accepted),
        "sealed_test_eligible_count": len(sealed_test_accepted),
        "evaluation_eligible_count": len(validation_accepted) + len(sealed_test_accepted),
        "eligible_count_total": len(accepted) + len(validation_accepted) + len(sealed_test_accepted),
        "quarantined_count": len(quarantined),
        "split_counts_input": dict(sorted(split_counts.items())),
        "domain_counts_eligible": dict(sorted(domain_counts.items())),
        "task_counts_eligible": dict(sorted(task_counts.items())),
        "errors": errors,
        "training_eligible": accepted,
        "validation_eligible": validation_accepted,
        "sealed_test_eligible": sealed_test_accepted,
        "quarantined": quarantined,
        "assurance": (
            "Structural/provenance/split/dedup gate only. It does not certify "
            "the truth of answers, grant licenses, train model parameters, or prove mastery."
        ),
    }


def build_manifest(report: dict[str, Any]) -> dict[str, Any]:
    train_rows = report.get("training_eligible", [])
    validation_rows = report.get("validation_eligible", [])
    sealed_rows = report.get("sealed_test_eligible", [])
    eligible = train_rows + validation_rows + sealed_rows
    quarantined = report.get("quarantined", [])
    ids = sorted(row["id"] for row in eligible)
    eligible_split_counts = dict(sorted(Counter(row["split"] for row in eligible).items()))
    required_splits = {"train", "validation", "sealed_test"}
    split_protocol_complete = required_splits.issubset(
        {name for name, count in eligible_split_counts.items() if count > 0}
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": "ADGI-MTC-CANDIDATES",
        "eligible_count": len(eligible),
        "training_eligible_count": len(train_rows),
        "validation_eligible_count": len(validation_rows),
        "sealed_test_eligible_count": len(sealed_rows),
        "sealed_test_custody_status_counts": dict(sorted(Counter(
            row.get("custody", {}).get("status", "MISSING") for row in sealed_rows
        ).items())),
        "sealed_test_blind_ready": False,
        "quarantined_count": len(quarantined),
        "eligible_ids_sha256": _sha("\n".join(ids)),
        "training_ids_sha256": _sha("\n".join(sorted(row["id"] for row in train_rows))),
        "eligible_content_sha256": _sha("\n".join(sorted(row["content_sha256"] for row in eligible))),
        "input_split_counts": dict(sorted(report.get("split_counts_input", {}).items())),
        "eligible_split_counts": eligible_split_counts,
        "split_protocol_status": "complete" if split_protocol_complete else "incomplete",
        "training_eligibility_status": "eligible_records_present" if train_rows else "no_training_records",
        "domain_counts": dict(sorted(Counter(row["domain"] for row in eligible).items())),
        "training_readiness": (
            "ready_for_training_data_review" if train_rows and split_protocol_complete
            else "blocked_no_training_records" if not train_rows
            else "blocked_missing_validation_or_sealed_test"
        ),
        "training_input_scope": "TRAIN partition only; validation and sealed_test are emitted to separate files and must never be passed to a trainer.",
        "sealed_test_custody_status": dict(sorted(Counter(
            row.get("custody", {}).get("status", "MISSING") for row in sealed_rows
        ).items())),
        "sealed_test_blind_ready": False,
        "external_custodian_required_for_blind_claims": True,
        "training_status": "NOT_TRAINED",
        "model_checkpoint": None,
        "claim_scope": "Prepared data manifest only. Repository-held sealed_test rows are LOCAL_NOT_BLIND unless externally attested; this validator cannot verify external custodian signatures. No blind-test claim is permitted here. This is not parameter training or mastery.",
    }

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise CorpusError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(_canonical(row) + "\n" for row in rows)
    path.write_text(payload, encoding="utf-8")


def prepare_file(input_path: Path, output_dir: Path) -> dict[str, Any]:
    records = load_jsonl(input_path)
    report = validate_records(records)
    manifest = build_manifest(report)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "training_eligible.jsonl", report["training_eligible"])
    write_jsonl(output_dir / "validation_eligible.jsonl", report["validation_eligible"])
    write_jsonl(output_dir / "sealed_test_eligible.jsonl", report["sealed_test_eligible"])
    write_jsonl(output_dir / "quarantined.jsonl", report["quarantined"])
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "quality_report.json").write_text(
        json.dumps({k: v for k, v in report.items() if k not in {"training_eligible", "validation_eligible", "sealed_test_eligible", "quarantined"}},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {**manifest, "quality_report": str(output_dir / "quality_report.json"),
            "training_file": str(output_dir / "training_eligible.jsonl"),
            "validation_file": str(output_dir / "validation_eligible.jsonl"),
            "sealed_test_file": str(output_dir / "sealed_test_eligible.jsonl"),
            "quarantine_file": str(output_dir / "quarantined.jsonl")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare auditable ADGI technical corpus candidates")
    parser.add_argument("input", type=Path, help="Input JSONL records")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_file(args.input, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
