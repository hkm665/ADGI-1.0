"""Leakage-free, provider-agnostic retrieval evaluation for ADGI.

The evaluator consumes only explicitly labelled held-out queries and never exposes
their relevance labels to a retriever. It measures ranking quality, not answer
quality or semantic understanding.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence


def _validate_cases(cases: Sequence[Mapping[str, Any]]) -> list[dict]:
    if not isinstance(cases, (list, tuple)) or not cases:
        raise ValueError("cases must be a non-empty list or tuple")
    clean = []
    seen = set()
    required = ("query", "domain", "knowledge_kind", "trusted_scope")
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise TypeError(f"case {index} must be a mapping")
        for field in required:
            if field not in case:
                raise ValueError(f"case {index} missing {field}")
        for field in ("query", "domain", "knowledge_kind"):
            if not isinstance(case[field], str) or not case[field].strip():
                raise ValueError(f"case {index} {field} must be non-empty")
        if not isinstance(case["trusted_scope"], Mapping) or not case["trusted_scope"]:
            raise ValueError(f"case {index} trusted_scope must be a non-empty mapping")
        relevant = case.get("relevant_record_ids")
        if (not isinstance(relevant, (list, tuple)) or not relevant
                or any(not isinstance(item, str) or not item.strip() for item in relevant)):
            raise ValueError(f"case {index} needs non-empty relevant_record_ids")
        if len(set(relevant)) != len(relevant):
            raise ValueError(f"case {index} relevant_record_ids contains duplicates")
        case_id = case.get("case_id", str(index))
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError(f"case {index} case_id must be unique and non-empty")
        seen.add(case_id)
        entities = case.get("entities", [])
        if not isinstance(entities, list) or any(not isinstance(x, str) or not x.strip() for x in entities):
            raise ValueError(f"case {index} entities must be a list of non-empty strings")
        clean.append({
            "case_id": case_id,
            "query": case["query"],
            "domain": case["domain"],
            "knowledge_kind": case["knowledge_kind"],
            "entities": list(entities),
            "trusted_scope": dict(case["trusted_scope"]),
            "relevant_record_ids": set(relevant),
        })
    return clean


def _ranking_metrics(ranked_ids: list[str], relevant: set[str], k: int) -> dict[str, float]:
    top = ranked_ids[:k]
    hits = [1 if item in relevant else 0 for item in top]
    hit_count = sum(hits)
    reciprocal_rank = next((1.0 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0)
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {
        "recall": hit_count / len(relevant),
        "precision": hit_count / k,
        "mrr": reciprocal_rank,
        "ndcg": dcg / idcg if idcg else 0.0,
        "hit_rate": 1.0 if hit_count else 0.0,
    }


def evaluate_retrievers(
    cases: Sequence[Mapping[str, Any]],
    retrievers: Mapping[str, Any],
    *,
    k_values: Sequence[int] = (1, 5),
) -> dict:
    """Evaluate one or more callable providers against sealed relevance labels.

    Each provider receives query/domain/knowledge_kind/entities/limit/trusted_scope
    and authorization_required=True. Gold IDs are never passed to providers.
    """
    normalized = _validate_cases(cases)
    if not isinstance(retrievers, Mapping) or not retrievers:
        raise ValueError("retrievers must be a non-empty mapping")
    if any(not isinstance(name, str) or not name.strip() or not callable(provider)
           for name, provider in retrievers.items()):
        raise ValueError("retriever names must be non-empty and providers callable")
    if not isinstance(k_values, (list, tuple)) or not k_values:
        raise ValueError("k_values must be a non-empty list or tuple")
    ks = sorted(set(k_values))
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("k_values must contain positive integers")

    output = {
        "schema": "adgi-retrieval-evaluation-v1",
        "case_count": len(normalized),
        "metrics_scope": "retrieval_ranking_only",
        "retrievers": {},
    }
    for name, provider in retrievers.items():
        per_k = {k: defaultdict(list) for k in ks}
        case_results = []
        for case in normalized:
            limit = max(ks)
            hits = provider(
                query=case["query"],
                domain=case["domain"],
                knowledge_kind=case["knowledge_kind"],
                entities=list(case["entities"]),
                limit=limit,
                trusted_scope=dict(case["trusted_scope"]),
                authorization_required=True,
            )
            if not isinstance(hits, (list, tuple)):
                raise TypeError(f"retriever {name} must return a list or tuple")
            ranked_ids = []
            for hit in hits:
                evidence = getattr(hit, "evidence", None)
                record_id = getattr(evidence, "record_id", None)
                if not isinstance(record_id, str) or not record_id.strip():
                    raise ValueError(f"retriever {name} returned a hit without evidence.record_id")
                if record_id in ranked_ids:
                    raise ValueError(f"retriever {name} returned duplicate record_id {record_id}")
                ranked_ids.append(record_id)
            metrics_by_k = {}
            for k in ks:
                metrics = _ranking_metrics(ranked_ids, case["relevant_record_ids"], k)
                metrics_by_k[str(k)] = metrics
                for metric_name, value in metrics.items():
                    per_k[k][metric_name].append(value)
            case_results.append({
                "case_id": case["case_id"],
                "ranked_record_ids": ranked_ids,
                "relevant_count": len(case["relevant_record_ids"]),
                "metrics": metrics_by_k,
            })
        summary = {}
        for k in ks:
            summary[str(k)] = {
                metric_name: sum(values) / len(values)
                for metric_name, values in per_k[k].items()
            }
        output["retrievers"][name] = {
            "summary": summary,
            "cases": case_results,
        }
    return output
