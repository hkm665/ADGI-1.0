#!/usr/bin/env python3
"""Bounded, revision-pinned Common Corpus sample for human review; never training-ready."""
from __future__ import annotations
import argparse, hashlib, json, math, random, unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

DATASET_ID = "PleIAs/common_corpus"
PREVIEW_CHARS = 1200  # English-first bounded review; previews are never training inputs.

def _language_code(value):
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip().replace("_", "-").split("-", 1)[0].lower()
    aliases = {"english": "en", "chinese": "zh"}
    return aliases.get(normalized, normalized)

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

def annotate_sample_languages(rows, classifier=None):
    """Annotate selected review rows with an independent text-level language guess."""
    if classifier is None:
        try:
            import langid
            classifier = langid.classify
        except ImportError:
            return {"status": "NOT_AVAILABLE", "detected_language_counts": {},
                    "metadata_language_mismatch_count": 0, "too_short_count": 0}
    counts = {}
    mismatch_count = too_short_count = 0
    for row in rows:
        sample_text = (row.get("text_preview") or "").strip()
        if len(sample_text) < 80:
            row["detected_language"] = "too_short"
            row["language_detection_score"] = None
            too_short_count += 1
            continue
        detected, score = classifier(sample_text)
        detected = _language_code(detected) or "unknown"
        row["detected_language"] = detected
        row["language_detection_score"] = float(score)
        counts[detected] = counts.get(detected, 0) + 1
        mismatch_count += int(detected != row.get("language"))
    return {
        "status": "COMPLETED",
        "detected_language_counts": dict(sorted(counts.items())),
        "metadata_language_mismatch_count": mismatch_count,
        "too_short_count": too_short_count,
        "score_semantics": "raw langid score; not a calibrated probability",
    }

def annotate_text_quality(rows):
    """Attach conservative, review-only text-quality signals; never auto-reject rows."""
    totals = {"too_short": 0, "low_alphabetic_density": 0,
              "high_numeric_density": 0, "replacement_characters": 0,
              "control_characters": 0}
    for row in rows:
        body = row.get("text_preview") or ""
        length = len(body)
        denominator = max(1, sum(not char.isspace() for char in body))
        alpha = sum(char.isalpha() for char in body)
        digits = sum(char.isdigit() for char in body)
        replacements = body.count("\ufffd")
        controls = sum(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in body)
        flags = []
        if length < 80:
            flags.append("too_short")
        if length >= 80 and alpha / denominator < 0.25:
            flags.append("low_alphabetic_density")
        if length >= 80 and digits / denominator > 0.35:
            flags.append("high_numeric_density")
        if replacements:
            flags.append("replacement_characters")
        if controls > max(3, length * 0.01):
            flags.append("control_characters")
        row["text_quality"] = {
            "review_only": True,
            "preview_char_count": length,
            "alphabetic_ratio": round(alpha / denominator, 4),
            "digit_ratio": round(digits / denominator, 4),
            "replacement_character_count": replacements,
            "control_character_count": controls,
            "flags": flags,
        }
        for flag in flags:
            totals[flag] = totals.get(flag, 0) + 1
    return {"status": "COMPLETED", "review_only": True, "flagged_row_counts": dict(sorted(totals.items()))}



def annotate_duplicate_and_pii(rows):
    """Review-only exact/near-duplicate and common-pattern PII triage; never emit matched text."""
    import re
    email_re = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
    ssn_re = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
    phone_re = re.compile(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(?\d{3}\)?[ .-]?)\d{3}[ .-]\d{4}(?!\w)")
    def normalized(text):
        return " ".join(unicodedata.normalize("NFC", text).casefold().split())
    def shingles(text):
        tokens = re.findall(r"\w+", normalized(text), flags=re.UNICODE)
        return {tuple(tokens[i:i+5]) for i in range(max(0, len(tokens)-4))}
    exact_groups = {}
    collection_pii = {}
    pii_totals = {"email": 0, "us_ssn_pattern": 0, "us_phone_pattern": 0}
    for index, row in enumerate(rows):
        body = row.get("text_preview") or ""
        digest = hashlib.sha256(normalized(body).encode("utf-8")).hexdigest()
        exact_groups.setdefault(digest, []).append(index)
        matches = {
            "email": len(email_re.findall(body)),
            "us_ssn_pattern": len(ssn_re.findall(body)),
            "us_phone_pattern": len(phone_re.findall(body)),
        }
        collection = str(row.get("collection") or "MISSING")
        source = collection_pii.setdefault(collection, {
            "rows_with_any_pattern": 0, "pattern_match_counts": dict.fromkeys(pii_totals, 0)
        })
        has_match = any(matches.values())
        source["rows_with_any_pattern"] += int(has_match)
        for kind, count in matches.items():
            pii_totals[kind] += count
            source["pattern_match_counts"][kind] += count
        # Redact detected patterns from the persisted preview; counts remain source-auditable.
        redacted = email_re.sub("[REDACTED_EMAIL]", body)
        redacted = ssn_re.sub("[REDACTED_US_SSN]", redacted)
        redacted = phone_re.sub("[REDACTED_US_PHONE]", redacted)
        row["text_preview"] = redacted
        row["privacy_triage"] = {
            "review_only": True,
            "pattern_match_counts": matches,
            "requires_manual_review": has_match,
            "preview_redacted": True,
        }
    duplicate_groups = [indices for indices in exact_groups.values() if len(indices) > 1]
    duplicate_member_count = sum(len(group) for group in duplicate_groups)
    near_pairs = []
    shingle_sets = []
    for row in rows:
        body = row.get("text_preview") or ""
        shingle_sets.append(shingles(body) if len(body) >= 100 else set())
    for i in range(len(rows)):
        if not shingle_sets[i]:
            continue
        for j in range(i+1, len(rows)):
            if not shingle_sets[j]:
                continue
            union = shingle_sets[i] | shingle_sets[j]
            similarity = len(shingle_sets[i] & shingle_sets[j]) / len(union) if union else 0.0
            if similarity >= 0.85 and normalized(rows[i].get("text_preview") or "") != normalized(rows[j].get("text_preview") or ""):
                near_pairs.append({"left_index": i, "right_index": j, "jaccard_5gram": round(similarity, 4)})
    return {
        "status": "COMPLETED", "review_only": True,
        "normalization": "Unicode NFC, casefold, collapse whitespace",
        "exact_duplicate_cluster_count": len(duplicate_groups),
        "exact_duplicate_row_count": duplicate_member_count,
        "exact_duplicate_excess_row_count": sum(len(group)-1 for group in duplicate_groups),
        "near_duplicate_pair_count": len(near_pairs),
        "near_duplicate_pairs": near_pairs,
        "near_duplicate_method": "5-word shingle Jaccard >= 0.85; preview text only",
        "pii_pattern_match_counts": pii_totals,
        "pii_rows_by_collection": dict(sorted(collection_pii.items())),
        "pii_scope_limitations": [
            "Pattern matching only; names, postal addresses, contextual identifiers, and indirect identifiers are not covered.",
            "Phone patterns can produce false positives; all matches require manual review.",
            "Only the first 1200 characters are inspected; no full-document PII clearance is implied.",
            "Matched strings are never included in the report.",
        ],
    }

def collect_language_sample(records: Iterable[dict], *, per_language: int,
                            max_records: int, languages=("zh", "en"), seed: int = 1729,
                            per_collection: int = 0, language_classifier=None):
    if per_language <= 0 or max_records <= 0 or per_collection < 0:
        raise ValueError("per_language and max_records must be positive; per_collection cannot be negative")
    targets = {_language_code(code) for code in languages}
    if None in targets or not targets:
        raise ValueError("languages must contain valid language codes")
    rng = random.Random(seed)
    rows = {code: [] for code in sorted(targets)}
    collection_rows = {code: {} for code in sorted(targets)}
    collection_seen = {code: {} for code in sorted(targets)}
    seen = {code: 0 for code in sorted(targets)}
    missing_license = {code: 0 for code in sorted(targets)}
    missing_identifier = {code: 0 for code in sorted(targets)}
    candidate_collection_counts = {code: {} for code in sorted(targets)}
    candidate_collection_tokens = {code: {} for code in sorted(targets)}
    candidate_token_counts = {code: {"known_token_count_sum": 0, "records_with_token_count": 0} for code in sorted(targets)}
    scanned = 0
    first_record_fields = None
    observed_language_values = {}
    missing_language_field_count = 0
    for record in records:
        if scanned >= max_records:
            break
        scanned += 1
        if first_record_fields is None:
            first_record_fields = sorted(str(key) for key in record.keys())
        raw_language = record.get("language")
        if raw_language is None:
            missing_language_field_count += 1
        else:
            label = str(raw_language)[:80]
            observed_language_values[label] = observed_language_values.get(label, 0) + 1
        lang = _language_code(raw_language)
        if lang not in rows:
            continue
        body = record.get("text")
        if not isinstance(body, str) or not body.strip():
            continue
        seen[lang] += 1
        license_value, identifier = record.get("license"), record.get("identifier")
        missing_license[lang] += int(not license_value)
        missing_identifier[lang] += int(not identifier)
        collection_name = str(record.get("collection") or "MISSING")
        candidate_collection_counts[lang][collection_name] = candidate_collection_counts[lang].get(collection_name, 0) + 1
        token_count = record.get("token_count")
        if isinstance(token_count, (int, float)) and not isinstance(token_count, bool):
            candidate_token_counts[lang]["known_token_count_sum"] += int(token_count)
            candidate_token_counts[lang]["records_with_token_count"] += 1
            collection_stat = candidate_collection_tokens[lang].setdefault(
                collection_name, {"known_token_count_sum": 0, "records_with_token_count": 0})
            collection_stat["known_token_count_sum"] += int(token_count)
            collection_stat["records_with_token_count"] += 1
        sample_row = {
            "identifier": identifier, "collection": record.get("collection"),
            "creator": record.get("creator"), "date": record.get("date"),
            "language": lang, "license": license_value, "token_count": token_count,
            "text_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "text_preview": body[:PREVIEW_CHARS], "text_char_count": len(body),
        }
        # Deterministic reservoir sampling avoids selecting only the first records.
        if len(rows[lang]) < per_language:
            rows[lang].append(sample_row)
        else:
            replacement_index = rng.randrange(seen[lang])
            if replacement_index < per_language:
                rows[lang][replacement_index] = sample_row
        if per_collection:
            bucket = collection_rows[lang].setdefault(collection_name, [])
            collection_seen[lang][collection_name] = collection_seen[lang].get(collection_name, 0) + 1
            bucket_seen = collection_seen[lang][collection_name]
            if len(bucket) < per_collection:
                bucket.append(sample_row)
            else:
                replacement_index = rng.randrange(bucket_seen)
                if replacement_index < per_collection:
                    bucket[replacement_index] = sample_row

    if per_collection:
        for lang in sorted(rows):
            by_hash = {row["text_sha256"]: row for row in rows[lang]}
            for bucket in collection_rows[lang].values():
                for row in bucket:
                    by_hash[row["text_sha256"]] = row
            rows[lang] = list(by_hash.values())
    selected = [row for lang in sorted(rows) for row in rows[lang]]
    language_detection = annotate_sample_languages(selected, classifier=language_classifier)
    text_quality = annotate_text_quality(selected)
    duplicate_privacy_triage = annotate_duplicate_and_pii(selected)
    collection_language_detection = {}
    for lang in sorted(rows):
        by_collection = {}
        for row in rows[lang]:
            collection_name = str(row.get("collection") or "MISSING")
            detected = row.get("detected_language") or "not_available"
            stats = by_collection.setdefault(collection_name, {
                "selected_records": 0, "detected_english": 0,
                "detected_non_english": 0, "too_short": 0,
                "detected_language_counts": {},
            })
            stats["selected_records"] += 1
            stats["detected_language_counts"][detected] = stats["detected_language_counts"].get(detected, 0) + 1
            if detected == "en":
                stats["detected_english"] += 1
            elif detected == "too_short":
                stats["too_short"] += 1
            elif detected == "not_available":
                pass
            else:
                stats["detected_non_english"] += 1
        collection_language_detection[lang] = {
            name: {**stats, "detected_language_counts": dict(sorted(stats["detected_language_counts"].items()))}
            for name, stats in sorted(by_collection.items())
        }
    selected_counts = {lang: len(rows[lang]) for lang in sorted(rows)}
    license_counts, collection_counts, token_counts = {}, {}, {}
    for lang in sorted(rows):
        license_counts[lang], collection_counts[lang] = {}, {}
        total_tokens = known_tokens = 0
        for row in rows[lang]:
            license_name = str(row["license"]) if row["license"] else "MISSING"
            collection_name = str(row["collection"]) if row["collection"] else "MISSING"
            license_counts[lang][license_name] = license_counts[lang].get(license_name, 0) + 1
            collection_counts[lang][collection_name] = collection_counts[lang].get(collection_name, 0) + 1
            value = row["token_count"]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                total_tokens += int(value)
                known_tokens += 1
        token_counts[lang] = {
            "known_token_count_sum": total_tokens,
            "records_with_token_count": known_tokens,
        }
    summary = {
        "records_scanned": scanned,
        "first_record_fields": first_record_fields or [],
        "missing_language_field_count": missing_language_field_count,
        "observed_language_values": dict(sorted(observed_language_values.items(), key=lambda item: (-item[1], item[0]))[:30]),
        "candidate_records_per_language": seen,
        "candidate_collection_counts": {lang: dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))) for lang, counts in candidate_collection_counts.items()},
        "candidate_collection_token_counts": {
            lang: dict(sorted(stats.items(), key=lambda item: (-item[1]["known_token_count_sum"], item[0])))
            for lang, stats in candidate_collection_tokens.items()
        },
        "candidate_token_counts": candidate_token_counts,
        "selected_per_language": selected_counts,
        "selected_license_counts": license_counts,
        "selected_collection_counts": collection_counts,
        "selected_token_counts": token_counts,
        "selected_missing_license_count": sum(not row["license"] for row in selected),
        "selected_missing_identifier_count": sum(not row["identifier"] for row in selected),
        "candidate_missing_license_count": sum(missing_license.values()),
        "candidate_missing_identifier_count": sum(missing_identifier.values()),
        "quotas_met": all(selected_counts[k] >= per_language for k in selected_counts),
        "selected_language_detection": language_detection,
        "selected_text_quality": text_quality,
        "selected_duplicate_privacy_triage": duplicate_privacy_triage,
        "selected_collection_language_detection": collection_language_detection,
        "selected_collection_sample_counts": {
            lang: dict(sorted({name: len(bucket) for name, bucket in collection_rows[lang].items()}.items()))
            for lang in sorted(collection_rows)
        },
        "per_collection_target": per_collection,
        "sampling_method": "deterministic_reservoir",
        "sampling_seed": seed,
    }
    return selected, summary

def audit_common_corpus(output_dir: Path, *, revision="main", max_files=4,
                        per_language=100, max_records=20000, seed=1729, languages=("en",),
                        per_collection=0):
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
    rows, summary = collect_language_sample(stream, per_language=per_language, max_records=max_records, seed=seed, languages=languages, per_collection=per_collection)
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
        "max_records_scanned": max_records, "sampling_seed": seed, "languages": list(languages),
        "per_collection_target": per_collection, "sample_summary": summary,
        "sample_file": sample_path.name,
        "sample_file_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
        "training_eligibility": "NOT_APPROVED", "training_status": "NOT_TRAINED",
        "limitations": [
            "Bounded review sample, not a representative census.",
            "Language counts cover only scanned records in selected parquet files.",
            "Per-record license metadata must be checked against original source terms.",
            "Text previews and hashes are for review; this is not a training corpus.",
            "PII pattern triage and preview redaction are bounded review signals only; no full PII clearance is implied.",
            "Duplicate detection uses sampled previews only; no corpus-wide deduplication is implied.",
            "No legal approval or dataset split is implied.",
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
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--per-collection", type=int, default=0, help="additional deterministic reservoir quota per language/collection; 0 disables")
    parser.add_argument("--languages", nargs="+", default=["en"], help="language codes to sample; defaults to English only")
    args = parser.parse_args()
    result = audit_common_corpus(args.output_dir, revision=args.revision,
        max_files=args.max_files, per_language=args.per_language, max_records=args.max_records, seed=args.seed, languages=tuple(args.languages), per_collection=args.per_collection)
    print(json.dumps({k: result[k] for k in ("dataset_id","pinned_revision","sample_summary","training_eligibility","manifest_path","sample_path")}, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
