"""Adapter for the original engineering-scenario corpus.

This converts scenario records into the canonical foundation-task contract.
It never upgrades expert review or independent verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


class FoundationScenarioError(ValueError):
    """Raised when a scenario corpus cannot be safely adapted."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _split_family(record: dict[str, Any]) -> str:
    domain = " ".join(str(record.get("domain", "")).casefold().split())
    objective = " ".join(str(record.get("learning_objective") or record.get("scenario") or "").casefold().split())
    return f"scenario-family:{domain}:{objective}"


def _split_for_family(family: str) -> str:
    bucket = int(_sha(family)[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "sealed_test"


def generate_scenario_task_candidates(
    dataset: dict[str, Any],
    *,
    source_url: str,
    source_version: str | None = None,
) -> dict[str, Any]:
    """Adapt authored scenario cases into pending, auditable task candidates."""
    if not isinstance(dataset, dict) or not isinstance(dataset.get("records"), list):
        raise FoundationScenarioError("dataset must contain a records array")
    if not isinstance(source_url, str) or not source_url.startswith("https://"):
        raise FoundationScenarioError("source_url must be an explicit HTTP(S) URL")

    version = source_version or str(dataset.get("version") or dataset.get("schema_version") or "unknown")
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_families: dict[str, str] = {}
    seen_task_hashes: dict[str, str] = {}
    split_counts = {"train": 0, "validation": 0, "sealed_test": 0}

    for index, raw in enumerate(dataset["records"]):
        if not isinstance(raw, dict):
            rejected.append({"index": str(index), "reason": "record_not_object"})
            continue
        required = ("id", "domain", "scenario", "context", "task", "expected_solution",
                    "verification", "provenance", "difficulty")
        missing = [key for key in required if key not in raw]
        task = raw.get("task")
        provenance = raw.get("provenance")
        verification = raw.get("verification")
        if missing or not isinstance(task, dict) or not isinstance(provenance, dict) or not isinstance(verification, dict):
            rejected.append({"index": str(index), "reason": "invalid_record:" + ",".join(missing or ["nested_object"])})
            continue
        rid = raw.get("id")
        if not isinstance(rid, str) or not rid.strip() or rid in seen_ids:
            rejected.append({"index": str(index), "reason": "invalid_or_duplicate_id"})
            continue
        if not all(isinstance(raw.get(key), str) and raw[key].strip()
                   for key in ("domain", "scenario", "context", "expected_solution", "difficulty")):
            rejected.append({"index": str(index), "reason": "empty_required_text"})
            continue
        if not isinstance(task.get("type"), str) or not task["type"].strip() or not isinstance(task.get("prompt"), str) or not task["prompt"].strip():
            rejected.append({"index": str(index), "reason": "invalid_task_contract"})
            continue
        task_constraints = task.get("constraints", {})
        if not isinstance(task_constraints, dict):
            rejected.append({"index": str(index), "reason": "invalid_task_constraints"})
            continue
        if not isinstance(verification.get("method"), str) or not verification["method"].strip():
            rejected.append({"index": str(index), "reason": "missing_verification_method"})
            continue

        seen_ids.add(rid)
        family = _split_family(raw)
        prior = seen_families.setdefault(family, _split_for_family(family))
        split_counts[prior] += 1

        license_id = provenance.get("license") or "NOASSERTION"
        license_evidence_url = provenance.get("license_evidence_url")
        valid_license_evidence = (
            isinstance(license_evidence_url, str)
            and license_evidence_url.startswith("https://")
            and license_evidence_url.rstrip("/") != "https://creativecommons.org/publicdomain/zero/1.0"
        )
        original_cc0 = (
            license_id == "CC0-1.0"
            and provenance.get("authoring") == "ADGI-original-human-authored-scenario"
            and provenance.get("third_party_text") is False
            and provenance.get("reuse_allowed") is True
            and dataset.get("license") == "CC0-1.0"
            and valid_license_evidence
        )
        license_status = "approved_reuse" if original_cc0 else "review_required"
        source_hash = _sha(_canonical(raw))
        task_body = {
            "task_type": task["type"].strip(),
            "prompt": task["prompt"].strip(),
            "reference_answer": raw["expected_solution"].strip(),
            "constraints": {
                "failure_modes": raw.get("failure_modes", []),
                "learning_objective": raw.get("learning_objective"),
                "must_not_assume_unstated_runtime_or_version": True,
                "verification_acceptance": verification.get("acceptance"),
                "task_specific_constraints": task_constraints,
            },
        }
        task_hash = _sha(_canonical(task_body))
        if task_hash in seen_task_hashes:
            rejected.append({"index": str(index), "reason": "duplicate_task_content:" + seen_task_hashes[task_hash]})
            continue
        seen_task_hashes[task_hash] = rid
        negative_case = raw.get("negative_case") or verification.get("negative_case")
        verification_record = {
            "status": "not_run", "method": verification["method"],
            "evidence": None, "acceptance": verification.get("acceptance"),
        }
        if isinstance(negative_case, dict):
            verification_record["negative_case"] = {
                "input": negative_case.get("input"),
                "expected_failure_kind": negative_case.get("expected_failure_kind"),
                "status": "not_run", "evidence": None,
            }
        record = {
            "id": f"{rid}-TASK-01",
            "domain": raw["domain"],
            "topic": str(raw.get("learning_objective") or raw["scenario"]),
            "task_type": task["type"],
            "difficulty": raw["difficulty"],
            "scenario": f"{raw['scenario']}\n背景：{raw['context']}",
            "prompt": task["prompt"],
            "reference_answer": raw["expected_solution"],
            "constraints": {
                "failure_modes": raw.get("failure_modes", []),
                "learning_objective": raw.get("learning_objective"),
                "must_not_assume_unstated_runtime_or_version": True,
                "verification_acceptance": verification.get("acceptance"),
                "task_specific_constraints": task_constraints,
            },
            "verification": verification_record,
            "provenance": {
                "source_id": rid,
                "source_url": source_url,
                "source_version": version,
                "source_record_sha256": source_hash,
                "content_hash": task_hash,
                "transformation": "deterministic_scenario_to_foundation_task_v2",
                "parent_record_id": rid,
            },
            "license": {
                "status": license_status,
                "reuse_allowed": original_cc0,
                "spdx": license_id,
                "evidence_url": license_evidence_url if original_cc0 else None,
            },
            "review": {
                "status": "pending",
                "reviewer_class": None,
                "note": str(provenance.get("review_status") or "expert review required"),
            },
            "split": prior,
            **({"custody": {"status": "LOCAL_NOT_BLIND"}} if prior == "sealed_test" else {}),
            "source_split": raw.get("split"),
            "split_assignment_method": "stable_sha256_concept_family_split_v1",
            "split_family": family,
            "parent_scenario_id": rid,
            "record_origin": "adapted_original_scenario_not_yet_verified",
        }
        candidates.append(record)

    return {
        "status": "generated_candidates" if candidates else "no_candidates",
        "candidate_count": len(candidates),
        "split_counts": split_counts,
        "rejected_count": len(rejected),
        "candidates": candidates,
        "rejected": rejected,
        "assurance": "Schema adaptation and deterministic split only. Review and execution verification remain pending; this is not model training.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapt ADGI engineering scenarios into foundation task candidates")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--source-version")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    result = generate_scenario_task_candidates(dataset, source_url=args.source_url,
                                                source_version=args.source_version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(_canonical(row) + "\n" for row in result["candidates"]), encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in result.items() if key != "candidates"}
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in {"rejected", "assurance"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
