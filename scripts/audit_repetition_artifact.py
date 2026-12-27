#!/usr/bin/env python3
"""Reproducibly audit repetition and language exposure in an ADGI run artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path


def normalize_document(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def longest_periodic_run(token_ids, *, max_period: int = 20, min_cycles: int = 3):
    """Return the longest exact repeated token period covering at least min_cycles."""
    ids = list(token_ids)
    best = None
    upper = min(max_period, len(ids) // min_cycles)
    for period in range(1, upper + 1):
        for start in range(0, len(ids) - 2 * period + 1):
            matched = 0
            while start + matched + period < len(ids) and (
                ids[start + matched] == ids[start + matched + period]
            ):
                matched += 1
            span = matched + period
            if span < min_cycles * period:
                continue
            candidate = {
                "start_token": start,
                "period_tokens": period,
                "span_tokens": span,
                "approx_cycles": round(span / period, 3),
            }
            if best is None or (
                candidate["span_tokens"], -candidate["start_token"], -candidate["period_tokens"]
            ) > (
                best["span_tokens"], -best["start_token"], -best["period_tokens"]
            ):
                best = candidate
    return best



def character_shingles(text: str, size: int = 5) -> set[str]:
    normalized = normalize_document(text)
    if len(normalized) < size:
        return {normalized} if normalized else set()
    return {normalized[index:index + size] for index in range(len(normalized) - size + 1)}


def near_duplicate_documents(documents, *, threshold: float = 0.80, max_df_fraction: float = 0.005):
    """Find high-Jaccard near-duplicate docs with bounded deterministic LSH candidates.

    Candidate generation uses at most 128 hash-selected character shingles per
    document and ignores shingles present in too many documents. Exact Jaccard
    is then computed on the full shingle sets for every candidate pair.
    """
    shingle_sets = [character_shingles(row["text"]) for row in documents]
    postings = {}
    max_document_frequency = max(8, int(len(documents) * max_df_fraction))
    sample_limit = 128
    for index, shingles in enumerate(shingle_sets):
        sample = sorted(
            shingles,
            key=lambda value: hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(),
        )[:sample_limit]
        for shingle in sample:
            postings.setdefault(shingle, []).append(index)
    shared_counts = Counter()
    for indices in postings.values():
        if len(indices) > max_document_frequency:
            continue
        for offset, left in enumerate(indices):
            for right in indices[offset + 1:]:
                shared_counts[(left, right)] += 1
    matches = []
    for (left, right), shared_sample in shared_counts.items():
        if shared_sample < 3:
            continue
        intersection = len(shingle_sets[left] & shingle_sets[right])
        union = len(shingle_sets[left]) + len(shingle_sets[right]) - intersection
        similarity = intersection / union if union else 1.0
        if similarity >= threshold:
            matches.append({
                "left_document_id": documents[left].get("id", str(left)),
                "right_document_id": documents[right].get("id", str(right)),
                "character_shingle_jaccard": round(similarity, 6),
            })
    return sorted(matches, key=lambda row: (-row["character_shingle_jaccard"], row["left_document_id"], row["right_document_id"]))


def repeated_paragraph_summary(documents, *, min_chars: int = 80):
    paragraph_documents = {}
    within_document_repeats = 0
    for row in documents:
        doc_id = row.get("id", "unknown")
        paragraphs = [
            " ".join(unicodedata.normalize("NFKC", part).casefold().split())
            for part in re.split(r"\n\s*\n", row["text"])
        ]
        paragraphs = [part for part in paragraphs if len(part) >= min_chars]
        counts = Counter(paragraphs)
        within_document_repeats += sum(count - 1 for count in counts.values() if count > 1)
        for paragraph in counts:
            paragraph_documents.setdefault(paragraph, set()).add(doc_id)
    repeated = [
        {"document_count": len(doc_ids), "character_count": len(paragraph)}
        for paragraph, doc_ids in paragraph_documents.items()
        if len(doc_ids) > 1
    ]
    return {
        "cross_document_repeated_paragraph_groups": len(repeated),
        "documents_in_cross_document_repeated_paragraphs": len({
            doc_id for paragraph, ids in paragraph_documents.items()
            if len(ids) > 1 for doc_id in ids
        }),
        "within_document_repeated_paragraph_extra_occurrences": within_document_repeats,
        "largest_repeated_paragraph_character_count": max(
            (row["character_count"] for row in repeated), default=0
        ),
    }

def _read_jsonl(data: bytes):
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def audit_artifact(path: str | Path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("source-manifest.json"))
        documents = _read_jsonl(archive.read("documents.jsonl"))
        generation_records = _read_jsonl(archive.read("heldout-generations.jsonl"))
        report = json.loads(archive.read("training-report.json"))
        checkpoint_name = report.get("best_checkpoint", "native-12l-causal.pt.best")
        checkpoint = __import__("torch").load(
            __import__("io").BytesIO(archive.read(Path(checkpoint_name).name)),
            map_location="cpu",
            weights_only=True,
        )
    generations = [row for row in generation_records if row.get("record_type") != "evaluation_summary"]
    result = {
        "artifact": str(path),
        "document_count": len(documents),
        "exact_duplicate_document_count": 0,
        "exact_duplicate_groups": 0,
        "train_target_tokens_by_language": {},
        "train_target_token_share_by_language": {},
        "tokenizer_sample": checkpoint["tokenizer_metadata"].get("tokenizer_sampling", {}),
        "generation_sample_count": len(generations),
        "modes": {},
    }
    normalized = Counter(normalize_document(row["text"]) for row in documents)
    result["exact_duplicate_document_count"] = sum(count for count in normalized.values() if count > 1)
    result["exact_duplicate_groups"] = sum(1 for count in normalized.values() if count > 1)
    near_duplicates = near_duplicate_documents(documents)
    result["near_duplicate_document_pair_count_at_0_80_jaccard"] = len(near_duplicates)
    result["near_duplicate_document_pairs"] = near_duplicates[:100]
    result["repeated_paragraphs"] = repeated_paragraph_summary(documents)
    corpus_meta = checkpoint["tokenizer_metadata"].get("corpus", {})
    by_language = corpus_meta.get("train_target_tokens_by_language", {})
    result["train_target_tokens_by_language"] = by_language
    total = sum(by_language.values())
    result["train_target_token_share_by_language"] = {
        key: round(value / total, 6) if total else None for key, value in by_language.items()
    }
    for mode in ("greedy", "sampled"):
        loops = []
        for index, row in enumerate(generations, start=1):
            ids = row.get(f"{mode}_raw_token_ids", [])
            loop = longest_periodic_run(ids)
            if loop:
                loops.append({
                    "sample_index": index,
                    "language": row.get("language_bucket"),
                    **loop,
                })
        ratios = [row.get(f"{mode}_metrics", {}).get("repeated_ngram_ratio") for row in generations]
        ratios = [value for value in ratios if isinstance(value, (int, float))]
        terminations = Counter(
            row.get(f"{mode}_termination", {}).get("termination_reason", "unknown")
            for row in generations
        )
        reserved = sum(
            token_id in (0, 1, 3)
            for row in generations
            for token_id in row.get(f"{mode}_raw_token_ids", [])
        )
        result["modes"][mode] = {
            "mean_repeated_ngram_ratio": sum(ratios) / len(ratios) if ratios else None,
            "samples_with_exact_periodic_run_at_least_3_cycles": len(loops),
            "periodic_runs": loops,
            "termination_reasons": dict(terminations),
            "generated_reserved_pad_bos_unk_token_count": reserved,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_zip", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_artifact(args.artifact_zip)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
