"""Audit cross-split source-family leakage using an explicit provenance sidecar.

The sidecar is JSONL with one row per shard document:
{"document_id":"...", "source_document_id":"...", "document_family_id":"...", "canonical_url":"..."}
At least one provenance identity is required per document. No content is deleted or reassigned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from adgi.generation_lifecycle import pin_current_generation, pin_generation


IDENTITY_FIELDS = ("source_document_id", "document_family_id", "canonical_url")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_source_provenance_leakage(shard_dir, provenance_jsonl=None, *, generation_id=None):
    root = Path(shard_dir)
    supplied_provenance = Path(provenance_jsonl) if provenance_jsonl is not None else None
    if supplied_provenance is not None and not supplied_provenance.is_file():
        raise FileNotFoundError(supplied_provenance)
    fd, db_name = tempfile.mkstemp(prefix="adgi-provenance-audit-", suffix=".sqlite")
    import os
    os.close(fd)
    db_path = Path(db_name)
    try:
        generation_lease = pin_generation(root, generation_id) if generation_id is not None else pin_current_generation(root)
        with generation_lease as generation:
            manifest_path = generation / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            provenance_meta = manifest.get("source_provenance")
            if supplied_provenance is None:
                if not isinstance(provenance_meta, dict) or provenance_meta.get("file") != "source_provenance.jsonl":
                    raise ValueError("generation does not contain a source provenance sidecar")
                provenance = generation / provenance_meta["file"]
                expected_provenance_sha = provenance_meta.get("sha256")
                if not provenance.is_file() or _sha256(provenance) != expected_provenance_sha:
                    raise ValueError("generation source provenance sidecar SHA-256 mismatch")
            else:
                provenance = supplied_provenance
            provenance_sha = _sha256(provenance)
            if manifest.get("schema") != "adgi-native-corpus-shards-v4":
                raise ValueError("unsupported shard manifest schema")
            selected_generation = manifest.get("generation_id")
            if selected_generation != generation.name:
                raise ValueError("shard manifest generation_id mismatch")
            with sqlite3.connect(db_path) as db:
                db.execute("CREATE TABLE documents (document_id TEXT PRIMARY KEY, split TEXT NOT NULL)")
                for split in ("train", "validation", "test"):
                    shard = generation / f"{split}.jsonl"
                    if _sha256(shard) != manifest.get("shard_sha256", {}).get(split):
                        raise ValueError(f"{split} shard SHA-256 mismatch")
                    with shard.open("r", encoding="utf-8") as handle:
                        for line_number, line in enumerate(handle, 1):
                            try:
                                row = json.loads(line)
                                document_id = row["document_id"]
                            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                                raise ValueError(f"invalid {split} shard row {line_number}") from exc
                            if not isinstance(document_id, str) or not document_id.strip():
                                raise ValueError(f"invalid document_id in {split} shard")
                            try:
                                db.execute("INSERT INTO documents VALUES (?, ?)", (document_id, split))
                            except sqlite3.IntegrityError as exc:
                                raise ValueError(f"duplicate document_id in shards: {document_id}") from exc
                expected_count = sum(manifest.get("document_counts", {}).values())
                actual_count = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
                if actual_count != expected_count:
                    raise ValueError("shard document count does not match manifest")
                db.execute("CREATE TABLE provenance_rows (document_id TEXT PRIMARY KEY)")
                db.execute("CREATE TABLE provenance (field TEXT NOT NULL, identity TEXT NOT NULL, document_id TEXT NOT NULL, split TEXT NOT NULL, PRIMARY KEY(field, identity, document_id))")
                seen = 0
                with provenance.open("r", encoding="utf-8") as handle:
                    for line_number, line in enumerate(handle, 1):
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"invalid provenance JSONL row {line_number}") from exc
                        if not isinstance(row, dict):
                            raise ValueError(f"invalid provenance row {line_number}")
                        document_id = row.get("document_id")
                        if not isinstance(document_id, str) or not document_id.strip():
                            raise ValueError(f"invalid provenance document_id at row {line_number}")
                        match = db.execute("SELECT split FROM documents WHERE document_id=?", (document_id,)).fetchone()
                        if match is None:
                            raise ValueError(f"unknown provenance document_id: {document_id}")
                        try:
                            db.execute("INSERT INTO provenance_rows VALUES (?)", (document_id,))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"duplicate provenance document_id: {document_id}") from exc
                        identities = 0
                        for field in IDENTITY_FIELDS:
                            value = row.get(field)
                            if value is None or value == "":
                                continue
                            if not isinstance(value, str) or not value.strip():
                                raise ValueError(f"invalid {field} for document_id {document_id}")
                            db.execute("INSERT INTO provenance VALUES (?, ?, ?, ?)", (field, value.strip(), document_id, match[0]))
                            identities += 1
                        if identities == 0:
                            raise ValueError(f"missing source provenance identity for document_id: {document_id}")
                        seen += 1
                if seen != actual_count:
                    raise ValueError("provenance sidecar must contain exactly one row per shard document")
                if _sha256(provenance) != provenance_sha:
                    raise RuntimeError("provenance sidecar changed during audit")
                groups = db.execute("""
                    SELECT field, identity, COUNT(DISTINCT document_id), COUNT(DISTINCT split)
                    FROM provenance GROUP BY field, identity
                    HAVING COUNT(DISTINCT split) > 1
                    ORDER BY field, identity
                """).fetchall()
                findings = []
                for field, identity, document_count, split_count in groups:
                    members = db.execute(
                        "SELECT document_id, split FROM provenance WHERE field=? AND identity=? ORDER BY document_id",
                        (field, identity),
                    ).fetchall()
                    findings.append({
                        "identity_field": field,
                        "identity": identity,
                        "document_count": document_count,
                        "splits": sorted({item[1] for item in members}),
                        "documents": [{"document_id": item[0], "split": item[1]} for item in members],
                    })
                return {
                    "schema": "adgi-native-source-provenance-leakage-v1",
                    "valid": True,
                    "complete": True,
                    "assessable": True,
                    "generation_id": selected_generation,
                    "manifest_sha256": _sha256(manifest_path),
                    "provenance_sidecar": provenance.name,
                    "provenance_sidecar_sha256": provenance_sha,
                    "document_count": actual_count,
                    "documents_with_provenance": seen,
                    "identity_fields_checked": list(IDENTITY_FIELDS),
                    "cross_split_identity_group_count": len(findings),
                    "cross_split_document_count": len({d["document_id"] for f in findings for d in f["documents"]}),
                    "findings": findings,
                    "limitations": [
                        "Only identities explicitly supplied in the provenance sidecar are checked.",
                        "A missing upstream family identifier cannot be inferred from text.",
                        "A cross-split identity group is a leakage risk requiring review; this tool does not move or delete records.",
                    ],
                }
    finally:
        db_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--provenance-jsonl", help="optional external provenance sidecar; defaults to the generation-preserved sidecar")
    parser.add_argument("--generation-id")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = audit_source_provenance_leakage(
        args.shard_dir, args.provenance_jsonl, generation_id=args.generation_id
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "findings"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
