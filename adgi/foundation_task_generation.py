"""Deterministic extraction of authored lesson tasks into auditable candidates."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

class FoundationTaskError(ValueError):
    pass

def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()

def _license_decision(provenance: dict[str, Any]) -> tuple[str, str, bool, str | None]:
    license_id = provenance.get("license")
    explicit = provenance.get("reuse_allowed") is True
    original = provenance.get("kind") in {"ADGI_originally_authored", "originally_authored_curriculum"}
    no_third_party = provenance.get("third_party_text_included") is False
    evidence_url = provenance.get("license_evidence_url")
    valid_evidence = (isinstance(evidence_url, str) and evidence_url.startswith("https://")
                      and evidence_url.rstrip("/") != "https://creativecommons.org/publicdomain/zero/1.0")
    if license_id == "CC0-1.0" and explicit and original and no_third_party and valid_evidence:
        return "approved_reuse", "CC0-1.0", True, evidence_url
    return "review_required", str(license_id or "NOASSERTION"), False, None

def generate_lesson_task_candidates(curriculum: dict[str, Any], *, source_url: str,
                                    source_version: str | None = None) -> dict[str, Any]:
    if not isinstance(curriculum, dict) or not isinstance(curriculum.get("lessons"), list):
        raise FoundationTaskError("curriculum must contain a lessons array")
    if not isinstance(source_url, str) or not source_url.startswith("https://"):
        raise FoundationTaskError("source_url must be an explicit HTTPS URL")
    version = source_version or str(curriculum.get("version") or curriculum.get("schema_version") or "unknown")
    candidates, rejected = [], []
    seen_ids, seen_task_hashes = set(), {}
    source_splits = {row.get("split") for row in curriculum["lessons"] if isinstance(row, dict)}
    assign_by_family_hash = source_splits == {"train"}

    def choose_split(lesson_id: str, source_split: str):
        if assign_by_family_hash:
            bucket = int(hashlib.sha256(lesson_id.encode()).hexdigest()[:8], 16) % 100
            return ("train" if bucket < 70 else "validation" if bucket < 85 else "sealed_test",
                    "stable_sha256_lesson_family_split_v2")
        mapped = {"train": "train", "validation": "validation", "holdout": "sealed_test", "sealed_test": "sealed_test"}
        return mapped.get(source_split), "source_declared_split"

    for index, lesson in enumerate(curriculum["lessons"]):
        if not isinstance(lesson, dict):
            rejected.append({"index": str(index), "reason": "lesson_not_object"})
            continue
        lesson_id = lesson.get("id")
        required = ("domain", "topic", "title", "concept", "practice", "split")
        missing = [key for key in required if key not in lesson]
        provenance = lesson.get("provenance") or lesson.get("source")
        if not isinstance(provenance, dict):
            missing.append("provenance")
        if not isinstance(lesson_id, str) or not lesson_id.strip() or missing:
            rejected.append({"index": str(index), "reason": "invalid_lesson:" + ",".join(missing or ["id"])})
            continue
        split, split_method = choose_split(lesson_id, str(lesson["split"]))
        if split is None:
            rejected.append({"index": str(index), "reason": "unknown_split"})
            continue
        practice = lesson["practice"]
        items = practice if isinstance(practice, list) else [practice] if isinstance(practice, dict) else []
        if not items:
            rejected.append({"index": str(index), "reason": "no_practice_tasks"})
            continue
        lesson_hash = _sha(lesson)
        license_status, spdx, reuse_allowed, license_evidence_url = _license_decision(provenance)
        for task_index, task in enumerate(items):
            if not isinstance(task, dict):
                rejected.append({"index": str(index), "reason": f"invalid_practice_task:{task_index}"})
                continue
            prompt, answer = task.get("question"), task.get("expected_answer")
            task_type = task.get("task_type")
            if not all(isinstance(x, str) and x.strip() for x in (prompt, answer, task_type)):
                rejected.append({"index": str(index), "reason": f"task_missing_prompt_answer_or_type:{task_index}"})
                continue
            constraints = {
                "source_lesson_id": lesson_id,
                "source_concept": lesson["concept"],
                "must_not_assume_unstated_runtime_or_version": True,
                "task_specific_constraints": task.get("constraints", {}),
            }
            # Exclude source identity/context from the task fingerprint so the same
            # task copied into another lesson is still detected as a duplicate.
            task_body = {"task_type": task_type.strip(), "prompt": prompt.strip(),
                         "reference_answer": answer.strip(),
                         "constraints": {"task_specific_constraints": task.get("constraints", {}),
                                         "must_not_assume_unstated_runtime_or_version": True}}
            task_hash = _sha(task_body)
            if task_hash in seen_task_hashes:
                rejected.append({"index": str(index), "reason": f"duplicate_task_content:{seen_task_hashes[task_hash]}"})
                continue
            task_id = f"{lesson_id}-TASK-{task_index + 1:02d}"
            if task_id in seen_ids:
                rejected.append({"index": str(index), "reason": f"duplicate_generated_id:{task_id}"})
                continue
            seen_ids.add(task_id)
            seen_task_hashes[task_hash] = task_id
            verification = lesson.get("verification")
            verification_method = verification.get("method") if isinstance(verification, dict) else None
            negative_case = task.get("negative_case")
            verification_record = {"status": "not_run",
                                   "method": verification_method or "requires_domain_specific_verifier",
                                   "evidence": None}
            if isinstance(negative_case, dict):
                verification_record["negative_case"] = {
                    "input": negative_case.get("input"),
                    "expected_failure_kind": negative_case.get("expected_failure_kind"),
                    "status": "not_run", "evidence": None}
            candidates.append({
                "id": task_id, "domain": str(lesson["domain"]), "topic": str(lesson["topic"]),
                "task_type": task_type.strip(), "difficulty": str(lesson.get("level") or "unspecified"),
                "scenario": f"{lesson['title']}：{lesson['concept']}", "prompt": prompt.strip(),
                "reference_answer": answer.strip(), "constraints": constraints,
                "verification": verification_record,
                "provenance": {"source_id": lesson_id, "source_url": source_url, "source_version": version,
                               "lesson_sha256": lesson_hash, "content_hash": task_hash,
                               "transformation": "deterministic_lesson_practice_extraction_v2"},
                "license": {"status": license_status, "reuse_allowed": reuse_allowed, "spdx": spdx,
                            "evidence_url": license_evidence_url},
                "review": {"status": "pending", "reviewer_class": None,
                           "note": "Generated candidate; expert review required."},
                "split": split,
                **({"custody": {"status": "LOCAL_NOT_BLIND"}} if split == "sealed_test" else {}),
                "source_split": lesson["split"], "split_assignment_method": split_method,
                "split_family": f"lesson-family:{lesson_id}", "parent_lesson_id": lesson_id,
                "record_origin": "generated_candidate_not_yet_verified",
            })
    return {"status": "generated_candidates" if candidates else "no_candidates",
            "candidate_count": len(candidates),
            "split_counts": {name: sum(row["split"] == name for row in candidates)
                             for name in ("train", "validation", "sealed_test")},
            "split_assignment_method": "stable_sha256_lesson_family_split_v2" if assign_by_family_hash else "source_declared_split",
            "rejected_lesson_or_task_count": len(rejected), "candidates": candidates, "rejected": rejected,
            "assurance": "Deterministic extraction only. Candidates remain unreviewed and unverified; this is not model training."}

def main():
    parser = argparse.ArgumentParser(description="Generate auditable task candidates from an ADGI foundation curriculum")
    parser.add_argument("curriculum", type=Path)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--source-version")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = generate_lesson_task_candidates(json.loads(args.curriculum.read_text(encoding="utf-8")),
                                             source_url=args.source_url, source_version=args.source_version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                   for row in result["candidates"]), encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in result.items() if key != "candidates"}
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key not in {"rejected", "assurance"}},
                     ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
