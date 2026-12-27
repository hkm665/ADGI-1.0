#!/usr/bin/env python3
"""Bounded, revision-pinned Common Corpus sample for human review; never training-ready."""
from __future__ import annotations
import argparse, hashlib, json, math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

DATASET_ID = "PleIAs/common_corpus"
PREVIEW_CHARS = 1200

def _language_code(value):
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().replace("_", "-").split("-", 1)[0].lower()

def select_parquet_files(paths: Iterable[str], *, max_files: int) -> list[str]:
    if max_files <= 0:
        raise ValueError("max_files must be positive")
    candidates = sorted(p for p in paths if p.lower().endswith(".parquet")
                        and not p.startswith("/") and ".." not in Path(p).parts)
    if not candidates:
        raise ValueError("dataset revision contains no parquet files")
    if len(candidates) <= max_files:
        return candidates
    indexes = sorted({math.floor(i * len(candidates) / max_files) for i in range(max_files)})
    return [candidates[i] for i in indexes]

def collect_language_sample(records: Iterable[dict], *, per_language: int,
                            max_records: int, languages=("zh", "en")):
    if per_language <= 0 or max_records <= 0:
        raise ValueError("per_language and max_records must be positive")
    targets = {_language_code(code) for code in languages}
    if None in targets or not targets:
        raise ValueError("languages must contain valid language codes")
    rows, counts = [], {code: 0 for code in sorted(targets)}
    scanned = missing_license = missing_identifier = 0
    for record in records:
        if scanned >= max_records or all(counts[k] >= per_language for k in counts):
            break
        scanned += 1
        lang = _language_code(record.get("language"))
        if lang not in counts or counts[lang] >= per_language:
            continue
        body = record.get("text")
        if not isinstance(body, str) or not body.strip():
            continue
        license_value, identifier = record.get("license"), record.get("identifier")
        missing_license += int(not license_value)
        missing_identifier += int(not identifier)
        rows.append({
            "identifier": identifier, "collection": record.get("collection"),
            "creator": record.get("creator"), "date": record.get("date"),
            "language": lang, "license": license_value,
            "text_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "text_preview": body[:PREVIEW_CHARS], "text_char_count": len(body),
        })
        counts[lang] += 1
    return rows, {
        "records_scanned": scanned, "selected_per_language": counts,
        "selected_record_count": len(rows),
        "selected_missing_license_count": missing_license,
        "selected_missing_identifier_count": missing_identifier,
        "quotas_met": all(counts[k] >= per_language for k in counts),
    }

def audit_common_corpus(output_dir: Path, *, revision="main", max_files=4,
                        per_language=100, max_records=20000):
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi, hf_hub_url
    except ImportError as exc:
        raise RuntimeError("install optional dependencies: pip install 'datasets>=3.0' 'huggingface_hub>=0.25'") from exc
    api = HfApi()
    info = api.dataset_info(DATASET_ID, revision=revision)
    pinned = getattr(info, "sha", None)
    if not isinstance(pinned, str) or len(pinned) != 40:
        raise RuntimeError("Hugging Face did not return a full immutable dataset revision")
    paths = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset", revision=pinned)
    selected = select_parquet_files(paths, max_files=max_files)
    urls = [hf_hub_url(DATASET_ID, filename=p, repo_type="dataset", revision=pinned) for p in selected]
    stream = load_dataset("parquet", data_files={"train": urls}, split="train", streaming=True)
    rows, summary = collect_language_sample(stream, per_language=per_language, max_records=max_records)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = output_dir / "common-corpus-review-sample.jsonl"
    with sample_path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "schema": "adgi-common-corpus-review-sample-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": DATASET_ID, "requested_revision": revision,
        "pinned_revision": pinned, "selected_parquet_files": selected,
        "max_files": max_files, "per_language_target": per_language,
        "max_records_scanned": max_records, "sample_summary": summary,
        "sample_file": sample_path.name,
        "sample_file_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
        "training_eligibility": "NOT_APPROVED", "training_status": "NOT_TRAINED",
        "limitations": [
            "Bounded review sample, not a representative census.",
            "Language counts cover only scanned records in selected parquet files.",
            "Per-record license metadata must be checked against original source terms.",
            "Text previews and hashes are for review; this is not a training corpus.",
            "No legal approval, PII review, deduplication, or dataset split is implied.",
        ],
    }
    manifest_path = output_dir / "common-corpus-review-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path), "sample_path": str(sample_path)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-files", type=int, default=4)
    parser.add_argument("--per-language", type=int, default=100)
    parser.add_argument("--max-records", type=int, default=20000)
    args = parser.parse_args()
    result = audit_common_corpus(args.output_dir, revision=args.revision,
        max_files=args.max_files, per_language=args.per_language, max_records=args.max_records)
    print(json.dumps({k: result[k] for k in ("dataset_id","pinned_revision","sample_summary","training_eligibility","manifest_path","sample_path")}, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
