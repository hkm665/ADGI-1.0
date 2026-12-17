#!/usr/bin/env python3
"""Measure fixed-phrase coverage and family-frequency admission curves.

Input JSON:
{
  "training": [{"text": "..."}],
  "holdout": [{"text": "..."}],
  "candidates": [{"surface": "...", "family_id": "approval"}]
}
Family IDs are curated annotations; this tool does not infer semantic families.
Only training text determines candidate frequency and family maxima.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import unicodedata
from typing import Iterable


def _is_word_char(char: str) -> bool:
    # Treat combining marks as part of a word. Otherwise an ASCII candidate
    # such as "cafe" would falsely match the prefix of decomposed "cafe\\u0301".
    # This is a conservative Unicode-category boundary, not full UAX #29.
    category = unicodedata.category(char)
    return category[0] in {"L", "M", "N"} or category == "Pc"


def _matches_at(text: str, start: int, end: int, policy: str) -> bool:
    if policy == "substring":
        return True
    if policy == "unicode_word_boundary":
        left_ok = start == 0 or not _is_word_char(text[start - 1])
        right_ok = end == len(text) or not _is_word_char(text[end])
        return left_ok and right_ok
    raise ValueError(f"unsupported match policy: {policy}")


def _occurrences(text: str, needle: str, policy: str) -> int:
    count = 0
    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            return count
        end = index + len(needle)
        if _matches_at(text, index, end, policy):
            count += 1
        start = end


def _load_rows(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty array")
    result = []
    for i, row in enumerate(value):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"]:
            raise ValueError(f"{name}[{i}].text must be a non-empty string")
        result.append(row["text"])
    return result


def analyze(payload: dict, *, codeword_bytes: int = 2,
            thresholds: Iterable[float] = (0.0, 0.4, 0.6, 0.8, 1.0)) -> dict:
    if isinstance(codeword_bytes, bool) or not isinstance(codeword_bytes, int) or not 1 <= codeword_bytes <= 8:
        raise ValueError("codeword_bytes must be an integer from 1 through 8")
    train = _load_rows(payload.get("training"), "training")
    holdout = _load_rows(payload.get("holdout"), "holdout")
    raw_candidates = payload.get("candidates")
    if not isinstance(raw_candidates, list):
        raise ValueError("candidates must be an array")
    candidates: dict[str, tuple[str, str]] = {}
    for i, item in enumerate(raw_candidates):
        if not isinstance(item, dict):
            raise ValueError(f"candidates[{i}] must be an object")
        surface, family = item.get("surface"), item.get("family_id")
        policy = item.get("match_policy", "substring")
        if not isinstance(surface, str) or len(surface) < 2 or not isinstance(family, str) or not family:
            raise ValueError(f"candidates[{i}] requires surface (>=2 chars) and curated family_id")
        if not isinstance(policy, str) or policy not in {"substring", "unicode_word_boundary"}:
            raise ValueError(f"candidates[{i}].match_policy is unsupported: {policy!r}")
        # Spaces are valid inside multiword fixed expressions. Reject only
        # edge whitespace and control characters; preserve exact source form.
        if surface != surface.strip() or any(ord(ch) < 0x20 for ch in surface):
            raise ValueError(f"candidate {surface!r} has edge whitespace/control characters")
        if surface in candidates:
            raise ValueError(f"duplicate candidate surface: {surface!r}")
        candidates[surface] = (family, policy)

    completeness = payload.get("family_completeness")
    if not isinstance(completeness, dict):
        raise ValueError("family_completeness must explicitly declare each curated family complete")
    required_families = {family for family, _policy in candidates.values()}
    if set(completeness) != required_families or any(value is not True for value in completeness.values()):
        raise ValueError("every candidate family must be explicitly declared complete (true)")

    frequencies = {
        phrase: sum(_occurrences(text, phrase, policy) for text in train)
        for phrase, (_family, policy) in candidates.items()
    }
    family_max: dict[str, int] = defaultdict(int)
    for phrase, (family, _policy) in candidates.items():
        family_max[family] = max(family_max[family], frequencies[phrase])

    parsed_thresholds = sorted(set(float(t) for t in thresholds))
    if not parsed_thresholds or any(not 0.0 <= t <= 1.0 for t in parsed_thresholds):
        raise ValueError("at least one frequency-ratio threshold in [0, 1] is required")
    reserved_codewords = payload.get("reserved_codewords", 0)
    if isinstance(reserved_codewords, bool) or not isinstance(reserved_codewords, int) or reserved_codewords < 0:
        raise ValueError("reserved_codewords must be a non-negative integer")
    codeword_capacity = 1 << (8 * codeword_bytes)
    if reserved_codewords >= codeword_capacity:
        raise ValueError("reserved_codewords exhaust the fixed-width codeword space")
    usable_codewords = codeword_capacity - reserved_codewords

    results = []
    for threshold in parsed_thresholds:
        admitted = {
            phrase for phrase, (family, _policy) in candidates.items()
            if frequencies[phrase] > 0 and
            frequencies[phrase] / family_max[family] >= threshold
        }
        if len(admitted) > usable_codewords:
            raise ValueError(
                f"threshold {threshold} admits {len(admitted)} phrases but only "
                f"{usable_codewords} codewords are available after reservations"
            )
        # Trie-backed dynamic programming minimizes physical stream bytes.
        # A phrase costs one fixed-width codeword; fallback emits UTF-8 bytes.
        trie: dict = {}
        for phrase in admitted:
            node = trie
            for char in phrase:
                node = node.setdefault(char, {})
            node[None] = (phrase, candidates[phrase][1])
        source_bytes = fallback_bytes = encoded_bytes = logical_tokens = 0
        phrase_hits = covered_bytes = 0
        for text in holdout:
            n = len(text)
            best = [0] * (n + 1)
            choice: list[tuple[int, str | None] | None] = [None] * (n + 1)
            for i in range(n - 1, -1, -1):
                char_cost = len(text[i].encode("utf-8"))
                best[i] = char_cost + best[i + 1]
                choice[i] = (i + 1, None)
                node = trie
                j = i
                while j < n and text[j] in node:
                    node = node[text[j]]
                    j += 1
                    terminal = node.get(None)
                    if terminal is not None:
                        phrase, policy = terminal
                        if _matches_at(text, i, j, policy):
                            cost = codeword_bytes + best[j]
                            if cost < best[i]:
                                best[i] = cost
                                choice[i] = (j, phrase)
            source_bytes += len(text.encode("utf-8"))
            encoded_bytes += best[0]
            i = 0
            while i < n:
                selected = choice[i]
                assert selected is not None
                end, phrase = selected
                if phrase is None:
                    fallback_bytes += len(text[i].encode("utf-8"))
                    logical_tokens += len(text[i].encode("utf-8"))
                else:
                    phrase_hits += 1
                    covered_bytes += len(phrase.encode("utf-8"))
                    logical_tokens += 1
                i = end
        results.append({
            "family_frequency_ratio_threshold": threshold,
            "admitted_phrase_count": len(admitted),
            "holdout_source_bytes": source_bytes,
            "fixed_phrase_hits": phrase_hits,
            "fixed_phrase_covered_source_bytes": covered_bytes,
            "fixed_phrase_coverage": covered_bytes / source_bytes if source_bytes else 0.0,
            "fallback_bytes": fallback_bytes,
            "fallback_byte_rate": fallback_bytes / source_bytes if source_bytes else 0.0,
            "logical_token_count": logical_tokens,
            "tokens_per_source_byte": logical_tokens / source_bytes if source_bytes else 0.0,
            "encoded_stream_bytes_excluding_dictionary": encoded_bytes,
            "compression_ratio_excluding_dictionary": source_bytes / encoded_bytes if encoded_bytes else None,
            "codeword_bytes": codeword_bytes,
            "usable_codeword_capacity": usable_codewords,
        })
    return {
        "schema": "adgi-fixed-phrase-coverage-v1",
        "training_records": len(train),
        "holdout_records": len(holdout),
        "candidate_count": len(candidates),
        "family_count": len({family for family, _policy in candidates.values()}),
        "family_assignments": "curated_input_not_inferred",
        "frequency_source": "training_partition_only",
        "threshold_results": results,
        "limitations": [
            "Family IDs and family membership completeness are curated declarations; lexical strings cannot infer them.",
            "Frequency ratios are only meaningful relative to the explicitly enumerated complete candidate family.",
            "Matching is exact codepoint-string matching; no Unicode normalization or whitespace canonicalization is applied.",
            "Coverage is measured on holdout; no holdout text contributes to frequency or admission.",
            "Encoded bytes exclude dictionary/registry metadata, framing, indexes and model parameter costs.",
            "The byte-cost model assumes every admitted phrase receives one unique codeword; reserved_codewords must cover all non-phrase IDs.",
            "Match policy is explicit per candidate: substring or Unicode alphanumeric/underscore word boundary; neither policy performs semantic matching or language-specific Chinese segmentation.",
            "This is a fixed-phrase-vs-byte-fallback probe, not a BPE comparison or model-quality result.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--codeword-bytes", type=int, default=2)
    parser.add_argument("--thresholds", default="0,0.4,0.6,0.8,1")
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("input root must be an object")
        thresholds = [float(part) for part in args.thresholds.split(",") if part.strip()]
        report = analyze(payload, codeword_bytes=args.codeword_bytes, thresholds=thresholds)
        rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output:
            args.output.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
