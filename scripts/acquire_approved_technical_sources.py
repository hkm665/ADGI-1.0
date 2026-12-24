#!/usr/bin/env python3
"""Acquire pinned, catalog-approved technical documentation sources.

This stages immutable raw source material with archive/file hashes and license
references. It does not normalize documents into examples, approve individual
records, or make anything training-eligible.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable

CATALOG = Path("knowledge/foundation/technical_foundation_source_catalog_v2.json")
MAX_ARCHIVE_BYTES = 250 * 1024 * 1024
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_TOTAL_EXTRACTED_BYTES = 200 * 1024 * 1024

SOURCES = (
    {
        "source_id": "SRC-SQLITE",
        "source_version": "3.50.4",
        "source_ref": "sqlite/sqlite tag version-3.50.4 commit 8ed5e7365e6f12f427910188bbf6b254daad2ef6",
        "archive_url": "https://www.sqlite.org/2025/sqlite-doc-3500400.zip",
        "archive_format": "zip",
        "license_name": "SQLite Public Domain",
        "license_ref": "https://www.sqlite.org/copyright.html",
        "scope": "Official SQLite documentation release archive; only HTML, TXT and SQL documentation files are staged.",
    },
    {
        "source_id": "SRC-POSTGRESQL",
        "source_version": "REL_18_1",
        "source_ref": "postgres/postgres commit 4b324845ba5d24682b9b3708a769f00d160afbd7",
        "archive_url": "https://codeload.github.com/postgres/postgres/tar.gz/4b324845ba5d24682b9b3708a769f00d160afbd7",
        "archive_format": "tar.gz",
        "license_name": "PostgreSQL License",
        "license_ref": "https://www.postgresql.org/about/licence/",
        "scope": "Pinned PostgreSQL source commit; documentation SGML/XML/TXT/SQL and root COPYRIGHT notice only.",
    },
)


class AcquisitionError(ValueError):
    """Raised when source identity, archive structure or extraction is unsafe."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise AcquisitionError(f"unsafe archive path: {name!r}")
    if "\\" in name or "\x00" in name:
        raise AcquisitionError(f"unsafe archive path: {name!r}")
    return path


def _catalog_entry(catalog: dict, source_id: str) -> dict:
    entries = [row for row in catalog.get("sources", []) if row.get("id") == source_id]
    if len(entries) != 1:
        raise AcquisitionError(f"source catalog must contain exactly one entry for {source_id}")
    entry = entries[0]
    if entry.get("status") != "approved_reuse" or entry.get("reuse_allowed") is not True:
        raise AcquisitionError(f"source is not explicitly approved for reuse: {source_id}")
    if not entry.get("license_url") or not entry.get("url"):
        raise AcquisitionError(f"source catalog entry lacks license/source URL: {source_id}")
    return entry


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "ADGI-Source-Acquisition/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        chunks = []
        total = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_ARCHIVE_BYTES:
                raise AcquisitionError(f"archive exceeds {MAX_ARCHIVE_BYTES} byte limit")
            chunks.append(chunk)
    if not chunks:
        raise AcquisitionError("downloaded archive is empty")
    return b"".join(chunks)


def _write_member(root: Path, relative: PurePosixPath, payload: bytes, state: dict) -> dict:
    if len(payload) > MAX_FILE_BYTES:
        raise AcquisitionError(f"extracted file exceeds per-file limit: {relative}")
    total = state["total"] + len(payload)
    if total > MAX_TOTAL_EXTRACTED_BYTES:
        raise AcquisitionError("extracted source exceeds total size limit")
    target = root.joinpath(*relative.parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    state["total"] = total
    row = {
        "relative_path": relative.as_posix(),
        "bytes": len(payload),
        "sha256": sha256(payload),
    }
    state["files"].append(row)
    return row


def _extract_sqlite(archive: bytes, root: Path) -> list[dict]:
    state = {"total": 0, "files": []}
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            for info in sorted(bundle.infolist(), key=lambda item: item.filename):
                if info.is_dir():
                    continue
                path = _safe_path(info.filename)
                if path.suffix.lower() not in {".html", ".txt", ".sql"}:
                    continue
                if info.file_size > MAX_FILE_BYTES:
                    raise AcquisitionError(f"SQLite documentation member too large: {path}")
                payload = bundle.read(info)
                # Strip only the archive's single top-level release directory.
                parts = path.parts[1:] if len(path.parts) > 1 else path.parts
                relative = PurePosixPath("docs", *parts)
                _write_member(root, relative, payload, state)
    except zipfile.BadZipFile as exc:
        raise AcquisitionError("SQLite source is not a valid ZIP archive") from exc
    if not state["files"]:
        raise AcquisitionError("SQLite archive contains no selected documentation files")
    return state["files"]


def _extract_postgresql(archive: bytes, root: Path) -> list[dict]:
    state = {"total": 0, "files": []}
    allowed = {".sgml", ".xml", ".txt", ".sql"}
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
            for member in sorted(bundle.getmembers(), key=lambda item: item.name):
                if not member.isfile():
                    continue
                path = _safe_path(member.name)
                parts = path.parts
                if parts[-1] == "COPYRIGHT" and len(parts) == 2:
                    relative = PurePosixPath("LICENSES", "COPYRIGHT")
                elif len(parts) >= 4 and parts[1:3] == ("doc", "src") and parts[3] == "sgml":
                    if path.suffix.lower() not in allowed:
                        continue
                    relative = PurePosixPath("docs", *parts[4:])
                    if not relative.parts or relative.name in {"", ".", ".."}:
                        continue
                else:
                    continue
                if member.size > MAX_FILE_BYTES:
                    raise AcquisitionError(f"PostgreSQL documentation member too large: {path}")
                stream = bundle.extractfile(member)
                if stream is None:
                    raise AcquisitionError(f"cannot read archive member: {path}")
                payload = stream.read(MAX_FILE_BYTES + 1)
                if len(payload) != member.size:
                    raise AcquisitionError(f"archive member size mismatch: {path}")
                _write_member(root, relative, payload, state)
    except (tarfile.TarError, OSError) as exc:
        raise AcquisitionError("PostgreSQL source is not a valid readable tar.gz archive") from exc
    if not any(row["relative_path"] == "LICENSES/COPYRIGHT" for row in state["files"]):
        raise AcquisitionError("PostgreSQL archive is missing its root COPYRIGHT notice")
    if not any(row["relative_path"].startswith("docs/") for row in state["files"]):
        raise AcquisitionError("PostgreSQL archive contains no selected documentation source files")
    return state["files"]


def acquire_sources(
    output_dir: Path,
    *,
    catalog_path: Path = CATALOG,
    downloader: Callable[[str], bytes] = _download,
) -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    collected_at = datetime.now(timezone.utc).isoformat()
    source_rows = []
    for spec in SOURCES:
        entry = _catalog_entry(catalog, spec["source_id"])
        # Catalog URLs and rights state are checked against the pinned adapter;
        # moving 'current' URLs are never accepted as acquisition identities.
        if spec["source_id"] == "SRC-SQLITE" and "sqlite.org" not in entry["url"]:
            raise AcquisitionError("SQLite source catalog URL does not match the pinned official source")
        if spec["source_id"] == "SRC-POSTGRESQL" and "postgresql.org" not in entry["url"]:
            raise AcquisitionError("PostgreSQL source catalog URL does not match the approved source")
        if entry.get("license_url") != spec["license_ref"]:
            raise AcquisitionError(f"pinned license evidence URL differs from catalog for {spec['source_id']}")
        archive = downloader(spec["archive_url"])
        if len(archive) > MAX_ARCHIVE_BYTES:
            raise AcquisitionError(f"archive exceeds {MAX_ARCHIVE_BYTES} byte limit")
        source_root = output_dir / spec["source_id"]
        source_root.mkdir(parents=True, exist_ok=True)
        archive_name = "source-archive.zip" if spec["archive_format"] == "zip" else "source-archive.tar.gz"
        (source_root / archive_name).write_bytes(archive)
        if spec["archive_format"] == "zip":
            files = _extract_sqlite(archive, source_root)
        else:
            files = _extract_postgresql(archive, source_root)
        source_row = {
            "source_id": spec["source_id"],
            "publisher": entry.get("publisher"),
            "catalog_url": entry["url"],
            "source_version": spec["source_version"],
            "source_ref": spec["source_ref"],
            "archive_url": spec["archive_url"],
            "archive_relative_path": f"{spec['source_id']}/{archive_name}",
            "archive_sha256": sha256(archive),
            "archive_bytes": len(archive),
            "license_name": spec["license_name"],
            "license_evidence_url": spec["license_ref"],
            "catalog_license_url": entry["license_url"],
            "license_scope_note": spec["scope"],
            "reuse_allowed_in_catalog": True,
            "acquired_file_count": len(files),
            "acquired_bytes": sum(row["bytes"] for row in files),
            "files": files,
            "normalization_status": "not_started",
            "expert_review_status": "pending",
            "training_eligibility": "not_approved",
        }
        source_root.joinpath("source-manifest.json").write_text(
            json.dumps(source_row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        source_rows.append(source_row)

    manifest = {
        "schema_version": "adgi-approved-source-acquisition-v1",
        "created_at": collected_at,
        "status": "acquired_pending_normalization_review",
        "sources": source_rows,
        "source_count": len(source_rows),
        "file_count": sum(row["acquired_file_count"] for row in source_rows),
        "acquired_bytes": sum(row["acquired_bytes"] for row in source_rows),
        "training_eligibility": "NOT_APPROVED",
        "training_status": "NOT_TRAINED",
        "model_checkpoint": None,
        "limitations": [
            "Acquisition and hashes do not independently adjudicate legal rights.",
            "Raw documentation is not yet normalized into task records.",
            "No expert review or independent answer verification has occurred.",
            "No train/validation/sealed-test partition has been assigned.",
            "This artifact is not approved for model training.",
        ],
    }
    (output_dir / "acquisition-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = acquire_sources(args.output_dir, catalog_path=args.catalog)
    print(json.dumps({
        "status": manifest["status"],
        "source_count": manifest["source_count"],
        "file_count": manifest["file_count"],
        "acquired_bytes": manifest["acquired_bytes"],
        "training_eligibility": manifest["training_eligibility"],
        "manifest": str(args.output_dir / "acquisition-manifest.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
