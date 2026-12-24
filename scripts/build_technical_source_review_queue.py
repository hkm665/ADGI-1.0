#!/usr/bin/env python3
"""Build a pending per-document source rights and quality review queue."""
from __future__ import annotations
import argparse, hashlib, json, re, unicodedata
from collections import defaultdict
from pathlib import Path, PurePosixPath

class ReviewQueueError(ValueError):
    pass

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _fingerprint(value: str) -> str:
    value = unicodedata.normalize("NFC", " ".join(value.split()).casefold())
    return _sha(value.encode("utf-8"))

def _metrics(value: str) -> dict:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    words = re.findall("[A-Za-z0-9_]+", value)
    repeated = len(lines) - len(set(lines))
    code_prefixes = ("SELECT ", "CREATE ", "ALTER ", "INSERT ", "UPDATE ", "DELETE ", "EXPLAIN ", "WITH ", "<", ">", "--", "/*")
    code_lines = sum(line.startswith(code_prefixes) for line in lines)
    return {
        "character_count": len(value), "word_count": len(words),
        "line_count": len(lines), "repeated_line_count": repeated,
        "repeated_line_ratio": round(repeated / max(1, len(lines)), 6),
        "code_like_line_count": code_lines,
        "code_like_line_ratio": round(code_lines / max(1, len(lines)), 6),
    }

def build_review_queue(raw_dir: Path, normalized_dir: Path, output_dir: Path) -> dict:
    acquisition_path = raw_dir / "acquisition-manifest.json"
    norm_path = normalized_dir / "normalization-manifest.json"
    records_path = normalized_dir / "normalized_documents.pending_review.jsonl"
    if not all(path.is_file() for path in (acquisition_path, norm_path, records_path)):
        raise ReviewQueueError("required acquisition/normalization input is missing")
    acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
    norm = json.loads(norm_path.read_text(encoding="utf-8"))
    if acquisition.get("status") != "acquired_pending_normalization_review":
        raise ReviewQueueError("acquisition state is not pending review")
    if norm.get("status") != "normalized_pending_rights_review_and_quality_review":
        raise ReviewQueueError("normalization state is not pending review")
    if norm.get("training_eligibility") != "NOT_APPROVED":
        raise ReviewQueueError("normalized data must remain training-ineligible")

    manifests = {}
    for source in acquisition.get("sources", []):
        sid = source.get("source_id")
        if not sid or sid in manifests:
            raise ReviewQueueError("invalid or duplicate source ID")
        path = raw_dir / sid / "source-manifest.json"
        if not path.is_file():
            raise ReviewQueueError("source manifest missing: " + sid)
        sm = json.loads(path.read_text(encoding="utf-8"))
        if sm.get("archive_sha256") != source.get("archive_sha256"):
            raise ReviewQueueError("source archive hash mismatch: " + sid)
        if sm.get("source_version") != source.get("source_version"):
            raise ReviewQueueError("source version mismatch: " + sid)
        manifests[sid] = sm

    rows, seen, exact = [], set(), defaultdict(list)
    source_counts = defaultdict(int)
    for line_no, line in enumerate(records_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReviewQueueError("invalid JSONL line " + str(line_no)) from exc
        rid = record.get("id")
        provenance = record.get("provenance", {})
        sid = provenance.get("source_id")
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ReviewQueueError("missing or duplicate record ID")
        seen.add(rid)
        if sid not in manifests:
            raise ReviewQueueError("unknown source for " + rid)
        sm = manifests[sid]
        if record.get("source_id") != sid:
            raise ReviewQueueError("top-level source ID mismatch for " + rid)
        if record.get("source_version") != sm.get("source_version"):
            raise ReviewQueueError("version mismatch for " + rid)
        if record.get("source_archive_sha256") != sm.get("archive_sha256"):
            raise ReviewQueueError("archive provenance mismatch for " + rid)
        if not record.get("acquisition_ref") or not record.get("source_corpus_id") or not record.get("split_family_id"):
            raise ReviewQueueError("normalized record lacks stable source lineage for " + rid)
        if record.get("license_status") != "unknown" or record.get("training_eligibility") != "not_approved":
            raise ReviewQueueError("unsafe rights/training state for " + rid)
        rel = PurePosixPath(record.get("source_document_path", ""))
        if rel.is_absolute() or not rel.parts or any(p in {"", ".", ".."} for p in rel.parts):
            raise ReviewQueueError("unsafe source path for " + rid)
        file_map = {item["relative_path"]: item for item in sm.get("files", [])}
        file_row = file_map.get(rel.as_posix())
        if file_row is None:
            raise ReviewQueueError("source file not found in manifest for " + rid)
        source_hash = record.get("source_content_sha256")
        if source_hash != file_row.get("sha256") or source_hash != provenance.get("content_hash"):
            raise ReviewQueueError("source file hash mismatch for " + rid)
        value = record.get("text")
        if not isinstance(value, str) or not value.strip():
            raise ReviewQueueError("empty normalized text for " + rid)
        fp = _fingerprint(value)
        metrics = _metrics(value)
        flags = []
        if metrics["character_count"] < 300:
            flags.append("short_document_manual_quality_check")
        if metrics["word_count"] < 40:
            flags.append("low_word_count_manual_quality_check")
        if metrics["repeated_line_ratio"] >= 0.20:
            flags.append("possible_template_or_extraction_noise")
        if metrics["code_like_line_ratio"] >= 0.50:
            flags.append("code_heavy_check_scope_and_domain")
        exact[fp].append(rid)
        source_counts[sid] += 1
        rows.append({
            "review_item_id": "RIGHTS-QUALITY-" + rid,
            "document_id": rid, "source_id": sid,
            "publisher": sm.get("publisher"), "catalog_url": sm.get("catalog_url"),
            "source_version": sm.get("source_version"), "source_ref": sm.get("source_ref"),
            "source_document_path": rel.as_posix(),
            "source_file_bytes": file_row["bytes"], "source_file_sha256": source_hash,
            "source_archive_sha256": sm["archive_sha256"],
            "license_name_claimed_by_source_adapter": sm.get("license_name"),
            "license_evidence_url": sm.get("license_evidence_url"),
            "catalog_license_url": sm.get("catalog_license_url"),
            "license_scope_note": sm.get("license_scope_note"),
            "per_file_license_status": "unknown", "normalized_text_sha256": fp,
            "quality_metrics": metrics, "quality_flags": flags,
            "review_excerpt": value[:200],
            "rights_review": {"decision": None, "reviewer": None, "reviewed_at": None,
                "evidence_reference": None, "third_party_material_checked": None,
                "attribution_requirements_checked": None, "license_compatibility_checked": None,
                "notes": None},
            "content_review": {"decision": None, "reviewer": None, "reviewed_at": None,
                "evidence_reference": None, "technical_accuracy_checked": None,
                "document_boundary_checked": None, "extraction_quality_checked": None,
                "notes": None},
            "verification_status": "not_run", "split_assignment_status": "not_assigned",
            "training_eligibility": "not_approved",
        })
    if len(rows) != norm.get("normalized_document_count"):
        raise ReviewQueueError("record count differs from normalization manifest")

    duplicates = []
    for fp, ids in sorted(exact.items()):
        if len(ids) > 1:
            duplicates.append({"fingerprint": fp, "document_ids": sorted(ids),
                "candidate_type": "exact_normalized_text_duplicate",
                "review_status": "pending", "automatic_merge": False})
    duplicate_ids = {rid for group in duplicates for rid in group["document_ids"]}
    for row in rows:
        row["duplicate_review"] = {"exact_duplicate_group": row["document_id"] in duplicate_ids,
            "decision": None, "reviewer": None, "evidence_reference": None}

    output_dir.mkdir(parents=True, exist_ok=True)
    queue_path = output_dir / "technical_source_review_queue.pending.jsonl"
    queue_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    dup_path = output_dir / "technical_source_exact_duplicate_candidates.json"
    dup_path.write_text(json.dumps(duplicates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    flags = sorted({flag for row in rows for flag in row["quality_flags"]})
    manifest = {
        "schema_version": "adgi-technical-source-review-queue-v1",
        "status": "pending_human_rights_and_content_review",
        "source_count": len(manifests), "document_count": len(rows),
        "source_document_counts": dict(sorted(source_counts.items())),
        "exact_duplicate_group_count": len(duplicates),
        "exact_duplicate_document_count": len(duplicate_ids),
        "quality_flag_counts": {flag: sum(flag in row["quality_flags"] for row in rows) for flag in flags},
        "review_queue_file": queue_path.name, "review_queue_sha256": _sha(queue_path.read_bytes()),
        "duplicate_candidates_file": dup_path.name, "duplicate_candidates_sha256": _sha(dup_path.read_bytes()),
        "rights_review": "pending_for_every_document", "content_review": "pending_for_every_document",
        "independent_verification": "not_run", "split_assignment": "not_assigned",
        "training_eligibility": "NOT_APPROVED", "training_status": "NOT_TRAINED",
        "model_checkpoint": None,
        "limitations": [
            "License statements are source-level claims, not per-file legal approval.",
            "Exact duplicates are candidates only; nothing is automatically removed or merged.",
            "This queue does not perform semantic near-duplicate detection.",
            "Quality metrics are triage signals only and do not determine training eligibility.",
        ],
    }
    manifest_path = output_dir / "technical_source_review_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--normalized-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_review_queue(args.raw_dir, args.normalized_dir, args.output_dir)
    print(json.dumps({key: manifest[key] for key in (
        "status", "document_count", "exact_duplicate_group_count",
        "exact_duplicate_document_count", "quality_flag_counts", "training_eligibility"
    )}, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
