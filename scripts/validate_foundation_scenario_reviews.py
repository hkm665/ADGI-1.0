"""Fail-closed validator for human-completed foundation scenario reviews.

This validates review evidence only. It never approves records, executes claims,
or grants training eligibility on behalf of a reviewer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def validate_review_packet(packet: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(packet, dict) or not isinstance(packet.get("records"), list):
        raise ValueError("review packet must contain a records array")
    seen: set[str] = set()
    approved: list[str] = []
    rejected: list[str] = []
    errors: list[dict[str, str]] = []
    for row in packet["records"]:
        if not isinstance(row, dict):
            raise ValueError("every review record must be an object")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            raise ValueError("every review record must have a unique non-empty id")
        seen.add(rid)
        review = row.get("review") if isinstance(row.get("review"), dict) else {}
        verification = row.get("independent_verification") if isinstance(row.get("independent_verification"), dict) else {}
        decision = review.get("decision")
        if decision == "rejected":
            rejected.append(rid)
            continue
        if decision != "approved":
            errors.append({"id": rid, "field": "review.decision", "reason": "must be approved or rejected"})
            continue
        required_review = {
            "reviewer": review.get("reviewer"),
            "reviewed_at": review.get("reviewed_at"),
            "case_specific_acceptance_criteria": review.get("case_specific_acceptance_criteria"),
            "review_reference": review.get("review_reference"),
        }
        for field, value in required_review.items():
            if not value:
                errors.append({"id": rid, "field": "review." + field, "reason": "required for approval"})
        if not isinstance(required_review["case_specific_acceptance_criteria"], list) or not required_review["case_specific_acceptance_criteria"]:
            errors.append({"id": rid, "field": "review.case_specific_acceptance_criteria", "reason": "must be a non-empty list"})
        if verification.get("status") != "passed":
            errors.append({"id": rid, "field": "independent_verification.status", "reason": "must be passed"})
        for field in ("validator", "environment", "input_fixture_ref", "execution_command", "observed_output_ref"):
            if not verification.get(field):
                errors.append({"id": rid, "field": "independent_verification." + field, "reason": "required for a passed verification"})
        if not isinstance(verification.get("tool_versions"), dict) or not verification["tool_versions"]:
            errors.append({"id": rid, "field": "independent_verification.tool_versions", "reason": "must be a non-empty object"})
        digest = verification.get("evidence_sha256")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            errors.append({"id": rid, "field": "independent_verification.evidence_sha256", "reason": "must be a lowercase SHA-256 digest"})
        if not any(error["id"] == rid for error in errors):
            approved.append(rid)
    return {
        "schema_version": "adgi.foundation.review_validation.v1",
        "record_count": len(packet["records"]),
        "unique_id_count": len(seen),
        "review_evidence_valid": not errors,
        "review_approved_ids": approved,
        "review_rejected_ids": rejected,
        "training_eligible_ids": [],
        "training_eligibility": "NOT_GRANTED_BY_REVIEW_VALIDATOR",
        "errors": errors,
        "policy": {
            "human_decisions_required": True,
            "independent_verification_required_for_approval": True,
            "rights_and_license_gate_still_required": True,
            "split_and_leakage_gate_still_required": True,
            "review_validation_is_not_training_approval": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate human-completed ADGI scenario review evidence")
    parser.add_argument("packet", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.packet.read_bytes()
    result = validate_review_packet(json.loads(raw))
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "record_count": result["record_count"],
        "review_evidence_valid": result["review_evidence_valid"],
        "approved_for_review": len(result["review_approved_ids"]),
        "rejected": len(result["review_rejected_ids"]),
        "training_eligible": 0,
        "errors": len(result["errors"]),
    }, ensure_ascii=False))
    if not result["review_evidence_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
