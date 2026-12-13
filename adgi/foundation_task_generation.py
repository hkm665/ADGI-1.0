"""Deterministic task-candidate generation from ADGI foundation lessons.

Generated tasks remain pending review and independent verification. This module
never upgrades review, license, or verification state on its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


class FoundationTaskError(ValueError):
    pass


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def generate_lesson_task_candidates(
    curriculum: dict[str, Any],
    *,
    source_url: str,
    source_version: str | None = None,
) -> dict[str, Any]:
    if not isinstance(curriculum, dict) or not isinstance(curriculum.get("lessons"), list):
        raise FoundationTaskError("curriculum must contain a lessons array")
    if not isinstance(source_url, str) or not source_url.startswith(("https://", "http://")):
        raise FoundationTaskError("source_url must be an explicit HTTP(S) URL")

    version = source_version or str(curriculum.get("version") or curriculum.get("schema_version") or "unknown")
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    source_splits = {row.get("split") for row in curriculum["lessons"] if isinstance(row, dict)}
    assign_by_family_hash = source_splits == {"train"}

    def choose_split(lesson_id: str, source_split: str) -> tuple[str | None, str]:
        if assign_by_family_hash:
            bucket = int(hashlib.sha256(lesson_id.encode("utf-8")).hexdigest()[:8], 16) % 100
            return ("train" if bucket < 70 else "validation" if bucket < 85 else "sealed_test",
                    "stable_sha256_lesson_family_split_v1")
        mapped = {"train": "train", "validation": "validation",
                  "holdout": "sealed_test", "sealed_test": "sealed_test"}
        return mapped.get(source_split), "source_declared_split"

    for index, lesson in enumerate(curriculum["lessons"]):
        if not isinstance(lesson, dict):
            rejected.append({"index": str(index), "reason": "lesson_not_object"})
            continue
        lesson_id = lesson.get("id")
        required = ("domain", "topic", "title", "concept", "practice", "split")
        missing = [key for key in required if key not in lesson]
        if not isinstance(lesson.get("provenance") or lesson.get("source"), dict):
            missing.append("provenance_or_source")
        if not isinstance(lesson_id, str) or not lesson_id.strip() or missing:
            rejected.append({"index": str(index), "reason": "invalid_lesson:" + ",".join(missing or ["id"])})
            continue
        provenance = lesson.get("provenance") or lesson.get("source")
        if not isinstance(provenance, dict):
            rejected.append({"index": str(index), "reason": "invalid_lesson_provenance"})
            continue
        license_id = provenance.get("license")
        if not isinstance(license_id, str) or not license_id.strip():
            license_status, spdx = "review_required", "NOASSERTION"
        elif license_id == "CC0-1.0" and provenance.get("kind") in {"ADGI_originally_authored", "originally_authored_curriculum"} and provenance.get("third_party_text_included") is False:
            license_status, spdx = "approved_reuse", "CC0-1.0"
        else:
            license_status, spdx = "review_required", license_id

        split, split_method = choose_split(lesson_id, str(lesson.get("split")))
        if split is None:
            rejected.append({"index": str(index), "reason": "unknown_split"})
            continue
        practice = lesson.get("practice")
        practice_items = practice if isinstance(practice, list) else [practice] if isinstance(practice, dict) else []
        if not practice_items:
            rejected.append({"index": str(index), "reason": "no_practice_tasks"})
            continue

        lesson_hash = _sha(_canonical(lesson))
        for task_index, task in enumerate(practice_items):
            if not isinstance(task, dict) or not isinstance(task.get("question"), str) or not task["question"].strip() or not isinstance(task.get("expected_answer"), str) or not task["expected_answer"].strip():
                rejected.append({"index": str(index), "reason": f"invalid_practice_task:{task_index}"})
                continue
            task_id = f"{lesson_id}-TASK-{task_index + 1:02d}"
            if task_id in seen_ids:
                rejected.append({"index": str(index), "reason": f"duplicate_generated_id:{task_id}"})
                continue
            seen_ids.add(task_id)
            task_type = str(task.get("task_type") or "concept_explanation")
            record = {
                "id": task_id,
                "domain": str(lesson["domain"]),
                "topic": str(lesson["topic"]),
                "task_type": task_type,
                "difficulty": str(lesson.get("level") or "unspecified"),
                "scenario": f"{lesson['title']}：{lesson['concept']}",
                "prompt": task["question"],
                "reference_answer": task["expected_answer"],
                "constraints": {
                    "source_lesson_id": lesson_id,
                    "source_concept": lesson["concept"],
                    "must_not_assume_unstated_runtime_or_version": True,
                },
                "verification": {
                    "status": "not_run",
                    "method": (lesson.get("verification") or {}).get("method", "requires_domain_specific_verifier"),
                    "evidence": None,
                },
                "provenance": {
                    "source_id": lesson_id,
                    "source_url": source_url,
                    "source_version": version,
                    "content_hash": lesson_hash,
                    "transformation": "deterministic_lesson_practice_extraction",
                },
                "license": {
                    "status": license_status,
                    "reuse_allowed": license_status == "approved_reuse",
                    "spdx": spdx,
                    "evidence_url": "https://creativecommons.org/publicdomain/zero/1.0/" if spdx == "CC0-1.0" else None,
                },
                "review": {
                    "status": "pending",
                    "reviewer_class": None,
                    "note": "Generated candidate; expert review required before training eligibility.",
                },
                "split": split,
                "source_split": lesson.get("split"),
                "split_assignment_method": split_method,
                "split_family": f"lesson-family:{lesson_id}",
                "parent_lesson_id": lesson_id,
                "record_origin": "generated_candidate_not_yet_verified",
            }
            candidates.append(record)

    return {
        "status": "generated_candidates" if candidates else "no_candidates",
        "candidate_count": len(candidates),
        "split_counts": {name: sum(1 for row in candidates if row["split"] == name) for name in ("train", "validation", "sealed_test")},
        "split_assignment_method": "stable_sha256_lesson_family_split_v1" if assign_by_family_hash else "source_declared_split",
        "rejected_lesson_or_task_count": len(rejected),
        "candidates": candidates,
        "rejected": rejected,
        "assurance": "Deterministic extraction only. Candidates remain unreviewed and unverified; this is not model training.",
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate auditable task candidates from an ADGI foundation curriculum")
    parser.add_argument("curriculum", type=Path)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--source-version")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL candidate file")
    parser.add_argument("--report", type=Path, required=True, help="Output JSON report")
    args = parser.parse_args()
    curriculum = json.loads(args.curriculum.read_text(encoding="utf-8"))
    result = generate_lesson_task_candidates(
        curriculum, source_url=args.source_url, source_version=args.source_version
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                for row in result["candidates"]),
        encoding="utf-8",
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in result.items() if key != "candidates"}
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in {"rejected", "assurance"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
