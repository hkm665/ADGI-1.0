"""Deterministic lexical candidate retrieval over verified request-local chunks.

This is a bounded candidate generator, not semantic/vector retrieval and not an
authorization system. It preserves original chunk spans for downstream reranking.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

from adgi.context_intake import verify_context_manifest

_TOKEN_RE = re.compile(r"[a-z_][a-z0-9_]*|[0-9]+(?:\.[0-9]+)?|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", re.IGNORECASE)
_IDENTIFIER_PART_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _terms(text: str) -> list[str]:
    normalized = _normalize(text)
    terms: list[str] = []
    for match in _TOKEN_RE.finditer(normalized):
        token = match.group(0)
        terms.append(token)
        # Keep original identifier as well as useful sub-terms (camelCase/snake_case).
        if token.isascii() and ("_" in token or any(ch.isdigit() for ch in token)):
            parts = [part.casefold() for part in _IDENTIFIER_PART_RE.findall(token)]
            terms.extend(part for part in parts if part and part != token)
    return terms


def retrieve_context_chunks(
    manifest: dict[str, Any],
    query: str,
    *,
    top_k: int = 5,
    max_top_k: int = 20,
    k1: float = 1.2,
    b: float = 0.75,
) -> dict[str, Any]:
    """Rank verified source chunks with deterministic BM25 and exact provenance.

    CJK text is tokenized at character granularity, favoring recall over semantic
    precision. The caller must rerank/inspect candidates before making claims.
    """
    raw = verify_context_manifest(manifest)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if isinstance(max_top_k, bool) or not isinstance(max_top_k, int) or max_top_k < 1:
        raise ValueError("max_top_k must be a positive integer")
    if top_k > max_top_k or max_top_k > 50:
        raise ValueError("top_k exceeds the bounded retrieval limit (maximum 50)")
    if isinstance(k1, bool) or not isinstance(k1, (int, float)) or not math.isfinite(k1) or k1 <= 0:
        raise ValueError("k1 must be a finite positive number")
    if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or not 0 <= b <= 1:
        raise ValueError("b must be a finite number in [0, 1]")

    query_terms = _terms(query)
    if not query_terms:
        raise ValueError("query must contain at least one searchable token")

    chunks = manifest["chunks"]
    tokenized = [_terms(chunk["text"]) for chunk in chunks]
    document_count = len(tokenized)
    lengths = [len(tokens) for tokens in tokenized]
    average_length = sum(lengths) / document_count
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))

    query_counts = Counter(query_terms)
    normalized_query = " ".join(_normalize(query).split())
    scored = []
    for index, (chunk, tokens, length) in enumerate(zip(chunks, tokenized, lengths)):
        frequencies = Counter(tokens)
        score = 0.0
        matched = []
        for term, query_frequency in query_counts.items():
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            matched.append(term)
            df = document_frequency[term]
            inverse_document_frequency = math.log(
                1.0 + (document_count - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + k1 * (
                1.0 - b + b * length / max(average_length, 1.0)
            )
            score += inverse_document_frequency * (
                frequency * (k1 + 1.0) / denominator
            ) * min(query_frequency, 3)
        normalized_chunk = " ".join(_normalize(chunk["text"]).split())
        if normalized_query and normalized_query in normalized_chunk:
            score += 2.0
        if score > 0:
            scored.append((score, index, chunk, matched))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results = [
        {
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "chunk_index": index,
            "start_byte": chunk["start_byte"],
            "end_byte": chunk["end_byte"],
            "byte_length": chunk["byte_length"],
            "score": score,
            "matched_terms": matched,
            "text": chunk["text"],
        }
        for rank, (score, index, chunk, matched) in enumerate(scored[:top_k], start=1)
    ]
    return {
        "schema": "adgi-context-retrieval-v1",
        "request_id": manifest["request_id"],
        "query": query,
        "retrieval_mode": "deterministic_lexical_bm25",
        "candidate_count": len(scored),
        "returned_count": len(results),
        "results": results,
        "interpretation_boundary": (
            "Lexical candidate ranking only; not semantic recall, factual verification, "
            "authorization, or a guarantee that omitted chunks are irrelevant."
        ),
    }
