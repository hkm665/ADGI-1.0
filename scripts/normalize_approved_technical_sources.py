#!/usr/bin/env python3
"""Normalize acquired SQLite/PostgreSQL docs into review-only text candidates.

The output deliberately retains unknown per-file rights status and no split.
It is not a native-pretraining input and cannot pass the strict provenance gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath


class NormalizationError(ValueError):
    """Raised when source manifests or source-file identity checks fail."""


class _TextExtractor(HTMLParser):
    BLOCK_TAGS = {
        "address", "article", "blockquote", "br", "caption", "dd", "div", "dl",
        "dt", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "pre",
        "section", "table", "tbody", "td", "th", "tr", "ul",
    }
    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "header", "footer"}
    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_tag: str | None = None
        self.skip_same_tag_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if self.skip_tag:
            # Track only nested instances of the skipped container itself.
            # HTML permits omitted </li>/<p> tags, so counting every nested
            # element would leak the skip state into the rest of the document.
            if tag == self.skip_tag and tag not in self.VOID_TAGS:
                self.skip_same_tag_depth += 1
            return
        attributes = {key.lower(): (value or "") for key, value in attrs}
        classes = set(attributes.get("class", "").split())
        if tag in self.SKIP_TAGS or (tag == "div" and "nosearch" in classes):
            self.skip_tag = tag
            self.skip_same_tag_depth = 1
            return
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag: str, attrs) -> None:
        # A self-closing tag never opens a skipped region or changes its depth.
        if not self.skip_tag and tag.lower() in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.skip_tag:
            if tag == self.skip_tag:
                self.skip_same_tag_depth -= 1
                if self.skip_same_tag_depth <= 0:
                    self.skip_tag = None
                    self.skip_same_tag_depth = 0
            return
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_tag:
            self.parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if not self.skip_tag:
            self.parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if not self.skip_tag:
            self.parts.append(f"&#{name};")

    def text(self) -> str:
        value = "".join(self.parts).replace("\r\n", "\n").replace("\r", "\n")
        lines = [re.sub(r"[\t\f\v ]+", " ", line).strip() for line in value.split("\n")]
        compact: list[str] = []
        for line in lines:
            if line:
                compact.append(line)
            elif compact and compact[-1] != "":
                compact.append("")
        return "\n".join(compact).strip()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise NormalizationError(f"unsafe source path: {value!r}")
    if "\\" in value or "\x00" in value:
        raise NormalizationError(f"unsafe source path: {value!r}")
    return path


def normalize_document(payload: bytes, *, format_hint: str | None = None) -> str:
    try:
        source = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise NormalizationError("source document is not valid UTF-8") from exc
    normalized_format = format_hint.lower().lstrip(".") if format_hint else None
    if normalized_format in {"txt", "sql"}:
        # Plain-text and SQL sources must not be interpreted as markup: valid
        # operators and literals such as "<", ">" and "<tag>" are source data.
        return source.replace("\r\n", "\n").replace("\r", "\n").strip()
    if normalized_format not in {None, "html", "htm", "sgml", "xml"}:
        raise NormalizationError(f"unsupported source format: {format_hint!r}")
    parser = _TextExtractor()
    try:
        parser.feed(source)
        parser.close()
    except Exception as exc:
        raise NormalizationError(f"document markup parse failed: {exc}") from exc
    return parser.text()


def normalize_acquisition(input_dir: Path, output_dir: Path) -> dict:
    acquisition_path = input_dir / "acquisition-manifest.json"
    if not acquisition_path.is_file():
        raise NormalizationError("missing acquisition-manifest.json")
    acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
    if acquisition.get("status") != "acquired_pending_normalization_review":
        raise NormalizationError("source acquisition status is not the expected pending state")
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    skipped = []
    source_summaries = []

    for source in acquisition.get("sources", []):
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            raise NormalizationError("source manifest has invalid source_id")
        source_manifest_path = input_dir / source_id / "source-manifest.json"
        if not source_manifest_path.is_file():
            raise NormalizationError(f"missing source manifest for {source_id}")
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if source_manifest.get("archive_sha256") != source.get("archive_sha256"):
            raise NormalizationError(f"archive identity mismatch for {source_id}")
        docs_count = 0
        chars = 0
        for item in source_manifest.get("files", []):
            relative = _safe_relative(item.get("relative_path", ""))
            if not relative.parts or relative.parts[0] != "docs":
                continue
            source_path = input_dir / source_id
            file_path = source_path.joinpath(*relative.parts)
            if not file_path.is_file():
                raise NormalizationError(f"missing acquired source file: {source_id}/{relative}")
            payload = file_path.read_bytes()
            if len(payload) != item.get("bytes") or _sha(payload) != item.get("sha256"):
                raise NormalizationError(f"source file hash/size mismatch: {source_id}/{relative}")
            text = normalize_document(payload, format_hint=file_path.suffix.lower())
            if len(text) < 80:
                skipped.append({
                    "source_id": source_id,
                    "source_path": relative.as_posix(),
                    "source_sha256": item["sha256"],
                    "reason": "normalized_text_under_80_characters",
                    "normalized_characters": len(text),
                })
                continue
            record_id = f"{source_id}:{hashlib.sha256(relative.as_posix().encode('utf-8')).hexdigest()[:20]}"
            source_version = source_manifest["source_version"]
            record = {
                "id": record_id,
                "text": text,
                "domain": "database",
                "language": "en",
                "acquisition_ref": f"{source_id}@{source_version}:{relative.as_posix()}",
                "collected_at": acquisition["created_at"],
                "source_id": source_id,
                "source_corpus_id": "ADGI-TECH-DOCS-SQLITE-3.50.4-POSTGRESQL-REL_18_1",
                "split_family_id": f"{source_id}:{relative.as_posix()}",
                "source_document_path": relative.as_posix(),
                "source_version": source_version,
                "source_archive_sha256": source_manifest["archive_sha256"],
                "source_content_sha256": item["sha256"],
                "normalization": {
                    "tool": "adgi-approved-source-normalizer",
                    "version": "1.0.1",
                    "format": file_path.suffix.lower(),
                },
                "provenance": {
                    "source_id": source_id,
                    "source_url": source_manifest["catalog_url"],
                    "source_version": source_manifest["source_version"],
                    "source_ref": source_manifest["source_ref"],
                    "content_hash": item["sha256"],
                    "archive_hash": source_manifest["archive_sha256"],
                },
                "license_status": "unknown",
                "license_ref": source_manifest["license_evidence_url"],
                "catalog_reuse_status": "approved_reuse",
                "review_status": "pending",
                "verification_status": "not_run",
                "split_assignment_status": "not_assigned",
                "training_eligibility": "not_approved",
            }
            records.append(record)
            docs_count += 1
            chars += len(text)
        source_summaries.append({
            "source_id": source_id,
            "source_version": source_manifest["source_version"],
            "normalized_document_count": docs_count,
            "normalized_characters": chars,
        })

    output_jsonl = output_dir / "normalized_documents.pending_review.jsonl"
    with output_jsonl.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "schema_version": "adgi-normalized-source-documents-v1",
        "status": "normalized_pending_rights_review_and_quality_review",
        "source_acquisition_status": acquisition["status"],
        "source_count": len(source_summaries),
        "normalized_document_count": len(records),
        "skipped_document_count": len(skipped),
        "normalized_character_count": sum(row["normalized_characters"] for row in source_summaries),
        "source_summaries": source_summaries,
        "skipped_documents": skipped,
        "output_file": output_jsonl.name,
        "output_sha256": _sha(output_jsonl.read_bytes()),
        "training_eligibility": "NOT_APPROVED",
        "training_status": "NOT_TRAINED",
        "model_checkpoint": None,
        "gate_state": {
            "per_file_rights_review": "pending",
            "expert_content_review": "pending",
            "independent_verification": "not_run",
            "train_validation_sealed_test_split": "not_assigned",
        },
        "limitations": [
            "Text extraction is a mechanical markup-to-text transform, not semantic validation.",
            "Unknown per-file license status is intentional until file-level rights review is complete.",
            "No examples, answers, difficulty labels or synthetic task variants are generated.",
            "No record is eligible for training; no split has been assigned.",
        ],
    }
    (output_dir / "normalization-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = normalize_acquisition(args.input_dir, args.output_dir)
    print(json.dumps({
        "status": manifest["status"],
        "source_count": manifest["source_count"],
        "normalized_document_count": manifest["normalized_document_count"],
        "skipped_document_count": manifest["skipped_document_count"],
        "normalized_character_count": manifest["normalized_character_count"],
        "training_eligibility": manifest["training_eligibility"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
