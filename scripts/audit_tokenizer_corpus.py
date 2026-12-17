#!/usr/bin/env python3
"""Audit and deduplicate a provenance-qualified tokenizer corpus.

Input is UTF-8 JSONL. Each row must contain:
  id, text, source_url, license, source_family, split
Optional fields: language, domain.

The tool performs deterministic exact deduplication and conservative near-duplicate
candidate detection using 64-bit SimHash banding followed by shingle Jaccard.
It never moves records between splits. Any duplicate cluster spanning splits is
reported as leakage and causes a non-zero exit status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

REQUIRED = ("id", "text", "source_url", "license", "license_status", "source_family", "split")
SPLITS = {"train", "validation", "test"}


def _canonical(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _shingles(text: str, width: int) -> set[str]:
    compact = re.sub(r"\s+", " ", text).strip()
    if not compact:
        return set()
    if len(compact) <= width:
        return {compact}
    return {compact[i:i + width] for i in range(len(compact) - width + 1)}


def _simhash(shingles: set[str]) -> int:
    if not shingles:
        return 0
    votes = [0] * 64
    for item in shingles:
        digest = hashlib.blake2b(item.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        for bit in range(64):
            votes[bit] += 1 if (value >> bit) & 1 else -1
    result = 0
    for bit, vote in enumerate(votes):
        if vote >= 0:
            result |= 1 << bit
    return result


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {line_no}: row must be an object")
        missing = [key for key in REQUIRED if not isinstance(row.get(key), str) or not row[key].strip()]
        if missing:
            raise ValueError(f"line {line_no}: missing/non-string required fields: {missing}")
        if row["split"] not in SPLITS:
            raise ValueError(f"line {line_no}: split must be one of {sorted(SPLITS)}")
        if not str(row["source_url"]).startswith(("https://", "http://")):
            raise ValueError(f"line {line_no}: source_url must be an HTTP(S) URL")
        if row["license_status"] != "approved":
            raise ValueError(f"line {line_no}: license_status must be approved before tokenizer use")
        if not isinstance(row["permitted_uses"], list) or "tokenizer_training" not in row["permitted_uses"]:
            raise ValueError(f"line {line_no}: permitted_uses must explicitly include tokenizer_training")
        row = dict(row)
        row["text"] = _canonical(row["text"])
        if not row["text"]:
            raise ValueError(f"line {line_no}: text is empty")
        row["_line"] = line_no
        row["_sha256"] = _sha(row["text"])
        rows.append(row)
    if not rows:
        raise ValueError("input corpus is empty")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("record id values must be globally unique")
    return rows


def audit(rows: list[dict[str, Any]], shingle_width: int = 5,
          jaccard_threshold: float = 0.90, max_hamming: int = 8,
          max_candidate_pairs: int = 1_000_000) -> dict[str, Any]:
    normalized_rows: list[dict[str, Any]] = []
    for index, source_row in enumerate(rows, 1):
        row = dict(source_row)
        if not isinstance(row.get("text"), str) or not row["text"]:
            raise ValueError(f"row {index}: text must be a non-empty string")
        row["text"] = _canonical(row["text"])
        row["_sha256"] = _sha(row["text"])
        row["_line"] = row.get("_line", index)
        normalized_rows.append(row)
    rows = normalized_rows
    if not rows:
        raise ValueError("corpus is empty")
    if max_candidate_pairs < 1:
        raise ValueError("max_candidate_pairs must be >= 1")
    uf = _UnionFind(len(rows))
    exact: dict[str, int] = {}
    for i, row in enumerate(rows):
        digest = row["_sha256"]
        if digest in exact:
            uf.union(i, exact[digest])
        else:
            exact[digest] = i

    shingles = [_shingles(row["text"], shingle_width) for row in rows]
    hashes = [_simhash(items) for items in shingles]
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    candidate_pairs: set[tuple[int, int]] = set()
    # Four 16-bit bands generate candidate pairs only; this is not exhaustive LSH recall.
    for i, value in enumerate(hashes):
        row = rows[i]
        for band in range(4):
            key = (band, (value >> (band * 16)) & 0xFFFF)
            for other in buckets[key]:
                # Exact duplicates are already unioned; do not generate quadratic
                # candidate pairs for repeated copies of the same normalized text.
                if rows[other]["_sha256"] == row["_sha256"]:
                    continue
                candidate_pairs.add((other, i))
                if len(candidate_pairs) > max_candidate_pairs:
                    raise ValueError(
                        f"near-duplicate candidate limit exceeded ({max_candidate_pairs}); "
                        "use stricter source-family partitions or a scalable external index"
                    )
            buckets[key].append(i)

    near_pairs = 0
    for left, right in sorted(candidate_pairs):
        if _hamming(hashes[left], hashes[right]) > max_hamming:
            continue
        a, b = shingles[left], shingles[right]
        if not a or not b:
            continue
        similarity = len(a & b) / len(a | b)
        if similarity >= jaccard_threshold:
            uf.union(left, right)
            near_pairs += 1

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(len(rows)):
        clusters[uf.find(i)].append(i)

    leakage_clusters = []
    duplicate_clusters = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        splits = sorted({rows[i]["split"] for i in members})
        record_ids = sorted(rows[i]["id"] for i in members)
        item = {"record_ids": record_ids, "splits": splits, "size": len(members)}
        duplicate_clusters.append(item)
        if len(splits) > 1:
            leakage_clusters.append(item)

    # Deduplicate only within each split. Cross-split clusters are not silently resolved.
    kept_indices: set[int] = set()
    removed_ids: list[str] = []
    for members in clusters.values():
        by_split: dict[str, list[int]] = defaultdict(list)
        for i in members:
            by_split[rows[i]["split"]].append(i)
        for split_members in by_split.values():
            ordered = sorted(split_members, key=lambda i: (rows[i]["id"], rows[i]["_line"]))
            kept_indices.add(ordered[0])
            removed_ids.extend(rows[i]["id"] for i in ordered[1:])

    def partition_stats(indices: list[int]) -> dict[str, int]:
        selected = [rows[i] for i in indices]
        return {
            "records": len(selected),
            "utf8_bytes": sum(len(row["text"].encode("utf-8")) for row in selected),
            "unicode_codepoints": sum(len(row["text"]) for row in selected),
        }

    split_indices = {
        split: [i for i, row in enumerate(rows) if row["split"] == split]
        for split in sorted(SPLITS)
    }
    family_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        family_splits[row["source_family"]].add(row["split"])
    source_family_leakage = {
        family: sorted(splits) for family, splits in sorted(family_splits.items())
        if len(splits) > 1
    }
    kept_by_split = {
        split: [i for i in sorted(kept_indices) if rows[i]["split"] == split]
        for split in sorted(SPLITS)
    }
    return {
        "schema_version": "adgi.tokenizer_corpus_dedup_audit.v1",
        "normalization": "NFC; CRLF/CR normalized to LF; whitespace otherwise preserved",
        "algorithm": {
            "exact": "SHA-256 of normalized text",
            "near_duplicate_candidate": "64-bit BLAKE2b SimHash, four 16-bit bands",
            "near_duplicate_confirmation": "character-shingle Jaccard",
            "shingle_width": shingle_width,
            "jaccard_threshold": jaccard_threshold,
            "max_simhash_hamming_distance": max_hamming,
            "candidate_pairs_checked": len(candidate_pairs),
            "candidate_pair_limit": max_candidate_pairs,
            "confirmed_near_duplicate_pairs": near_pairs,
        },
        "input": partition_stats(list(range(len(rows)))),
        "input_by_split": {split: partition_stats(idx) for split, idx in split_indices.items()},
        "deduplicated_by_split": {split: partition_stats(idx) for split, idx in kept_by_split.items()},
        "duplicate_cluster_count": len(duplicate_clusters),
        "removed_record_ids": sorted(removed_ids),
        "duplicate_clusters": sorted(duplicate_clusters, key=lambda x: x["record_ids"]),
        "cross_split_leakage_clusters": sorted(leakage_clusters, key=lambda x: x["record_ids"]),
        "source_family_leakage": source_family_leakage,
        "source_families_by_split": {
            split: sorted({rows[i]["source_family"] for i in idx})
            for split, idx in split_indices.items()
        },
        "license_values": sorted({row["license"] for row in rows}),
        "exact_round_trip_input_bytes": sum(len(row["text"].encode("utf-8")) for row in rows),
        "status": "blocked_cross_split_leakage" if (leakage_clusters or source_family_leakage) else "audited",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="provenance-qualified UTF-8 JSONL")
    parser.add_argument("--report", type=Path, required=True, help="write JSON audit report")
    parser.add_argument("--deduplicated-jsonl", type=Path, help="write retained records as JSONL")
    parser.add_argument("--shingle-width", type=int, default=5)
    parser.add_argument("--jaccard-threshold", type=float, default=0.90)
    parser.add_argument("--max-hamming", type=int, default=8)
    parser.add_argument("--max-candidate-pairs", type=int, default=1_000_000)
    args = parser.parse_args()
    if (args.shingle_width < 1 or not 0 < args.jaccard_threshold <= 1
            or not 0 <= args.max_hamming <= 64 or args.max_candidate_pairs < 1):
        parser.error("invalid near-duplicate parameters")

    try:
        rows = load_rows(args.input)
        report = audit(rows, args.shingle_width, args.jaccard_threshold, args.max_hamming,
                       args.max_candidate_pairs)
    except (OSError, ValueError) as exc:
        print(f"corpus audit failed: {exc}", file=sys.stderr)
        return 2

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.deduplicated_jsonl:
        if report["cross_split_leakage_clusters"] or report["source_family_leakage"]:
            print("refusing to write deduplicated corpus: cross-split duplicate/family leakage detected", file=sys.stderr)
            return 3
        removed = set(report["removed_record_ids"])
        retained = [row for row in rows if row["id"] not in removed]
        args.deduplicated_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.deduplicated_jsonl.open("w", encoding="utf-8", newline="\n") as handle:
            for row in retained:
                clean = {key: value for key, value in row.items() if not key.startswith("_")}
                handle.write(json.dumps(clean, ensure_ascii=False) + "\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 3 if (report["cross_split_leakage_clusters"] or report["source_family_leakage"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
