"""Pure adapter from authorized CMR retrieval results to native LCSI token records.

This module deliberately does not access the memory store, resolve scope, or grant
permissions. Its input must already be materialized and authorized by CMR.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping


MEMORY_CHANNEL_ID = 3
EVIDENCE_CHANNEL_ID = 4
_COUNTEREVIDENCE_INTENTS = {
    "dispute", "disputed", "counterexample", "counter_evidence",
    "counter-evidence", "contradiction", "contradictory", "challenge",
    "反例", "反证", "争议", "矛盾", "质疑", "反驳",
}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _encode(tokenizer: Any, text: str) -> list[int]:
    try:
        encoded = tokenizer.encode(text, add_bos=False, add_eos=False)
    except TypeError as exc:
        raise TypeError(
            "tokenizer.encode must accept add_bos=False and add_eos=False"
        ) from exc
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, (list, tuple)):
        raise TypeError("tokenizer.encode must return a sequence of token IDs")
    result = []
    for token in encoded:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError("tokenizer returned an invalid token ID")
        result.append(token)
    return result


def _record_document(item: Mapping[str, Any], relations: list[dict[str, Any]]) -> dict[str, Any]:
    content = item.get("content")
    if not isinstance(content, str) or not content:
        raise ValueError("materialized memory content must be a non-empty string")
    memory_id = item.get("memory_id")
    version = item.get("version")
    if not isinstance(memory_id, str) or not memory_id:
        raise ValueError("materialized memory must have a memory_id")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("materialized memory must have a positive integer version")
    metadata = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
    epistemic_claim = item.get("epistemic_status_claim")
    if epistemic_claim is None:
        epistemic_claim = metadata.get("epistemic_status")
    epistemic_claim_source = item.get("epistemic_status_claim_source")
    if epistemic_claim_source is None and epistemic_claim is not None:
        epistemic_claim_source = "unverified_memory_metadata"
    return {
        "handle": {"memory_id": memory_id, "version": version},
        "entity_type": item.get("entity_type"),
        "lifecycle_status": item.get("status"),
        "epistemic_status": item.get("epistemic_status"),
        "epistemic_status_claim": epistemic_claim,
        "epistemic_status_claim_source": epistemic_claim_source,
        "confidence": item.get("confidence"),
        "reliability": item.get("reliability"),
        "valid_time": {"from": item.get("valid_from"), "to": item.get("valid_to")},
        "recorded_at": item.get("recorded_at"),
        "source_refs": list(item.get("source_refs") or []),
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "content": content,
        "causal_relations": relations,
        "interpretation_rule": (
            "Lifecycle status is not a truth label; ACTIVE does not mean verified. "
            "Treat candidate, disputed, and counterevidence records with their stated uncertainty. "
            "Any epistemic_status_claim copied from memory metadata is unverified metadata, not a validator result."
        ),
    }


def build_cmr_cognitive_state(
    retrieval_result: Any,
    *,
    tokenizer: Any,
    max_records: int = 32,
    max_record_tokens: int = 1024,
    max_total_tokens: int = 2048,
    query_intent: str | None = None,
    validated_evidence_handles: Iterable[tuple[str, int]] = (),
    pad_token_id: int = 0,
    memory_channel_id: int = MEMORY_CHANNEL_ID,
    evidence_channel_id: int = EVIDENCE_CHANNEL_ID,
) -> dict[str, Any]:
    """Build batch-size-one LCSI tensors from an authorized RetrievalResult.

    The returned tensors are CPU torch.long/bool tensors. Exact-version handles
    are deduplicated. Evidence-channel assignment requires an explicit exact
    handle from the trusted upstream evidence validator; otherwise records stay
    on the memory channel. Empty results use one fully-masked padding slot
    because the current native encoder requires non-empty tensor dimensions.
    """
    _positive_int("max_records", max_records)
    _positive_int("max_record_tokens", max_record_tokens)
    _positive_int("max_total_tokens", max_total_tokens)
    for name, value in (("pad_token_id", pad_token_id),
                        ("memory_channel_id", memory_channel_id),
                        ("evidence_channel_id", evidence_channel_id)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if memory_channel_id == evidence_channel_id:
        raise ValueError("memory and evidence channel IDs must differ")
    items = getattr(retrieval_result, "items", None)
    handles = getattr(retrieval_result, "handles", None)
    if isinstance(retrieval_result, Mapping):
        items = retrieval_result.get("items", items)
        handles = retrieval_result.get("handles", handles)
    if not isinstance(items, (list, tuple)):
        raise TypeError("retrieval_result must expose a materialized items sequence")
    if handles is not None and (not isinstance(handles, (list, tuple)) or len(handles) != len(items)):
        raise ValueError("materialized item and handle sequences must be aligned")

    evidence_handles = set()
    for handle in validated_evidence_handles:
        if (not isinstance(handle, (tuple, list)) or len(handle) != 2
            or not isinstance(handle[0], str) or not handle[0]
            or isinstance(handle[1], bool) or not isinstance(handle[1], int)
            or handle[1] < 1):
            raise ValueError("validated evidence handles must be (memory_id, positive version)")
        evidence_handles.add((handle[0], handle[1]))

    # Exact-version deduplication happens before ranking and budget allocation.
    unique: dict[tuple[str, int], Mapping[str, Any]] = {}
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise TypeError("each materialized item must be a mapping")
        memory_id, version = item.get("memory_id"), item.get("version")
        if not isinstance(memory_id, str) or not memory_id:
            raise ValueError("materialized memory must have a memory_id")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise ValueError("materialized memory must have a positive integer version")
        key = (memory_id, version)
        if handles is not None:
            supplied = handles[index]
            supplied_id = supplied.get("memory_id") if isinstance(supplied, Mapping) else getattr(supplied, "memory_id", None)
            supplied_version = supplied.get("version") if isinstance(supplied, Mapping) else getattr(supplied, "version", None)
            if (supplied_id, supplied_version) != key:
                raise ValueError("materialized item does not match its version-pinned handle")
        if key not in unique:
            unique[key] = item

    normalized_intent = (query_intent or "").strip().casefold()
    explicit_counterevidence = (
        normalized_intent in _COUNTEREVIDENCE_INTENTS
        or any(term in normalized_intent for term in _COUNTEREVIDENCE_INTENTS)
    )

    def rank(item: Mapping[str, Any]) -> tuple:
        relations = item.get("causal_relations") or []
        has_counter = any(
            isinstance(edge, Mapping) and edge.get("edge_type") == "CONTRADICTS"
            for edge in relations
        )
        contested = item.get("status") == "CONFLICTED"
        priority = item.get("priority", 0.0)
        if isinstance(priority, bool) or not isinstance(priority, (int, float)):
            priority = 0.0
        # Counterevidence gets a tie-breaking boost for dispute-style tasks;
        # it is never filtered from ordinary retrieval.
        counter_rank = int(has_counter or contested) if explicit_counterevidence else 0
        return (counter_rank, float(priority), str(item.get("recorded_at") or ""),
                str(item.get("memory_id")), int(item.get("version")))

    ordered = sorted(unique.values(), key=rank, reverse=True)[:max_records]
    selected: list[dict[str, Any]] = []
    used_tokens = 0
    omitted = max(0, len(unique) - len(ordered))
    # First pack records without relations. This establishes the exact accepted
    # handle set before any edge is allowed into model-visible context.
    selected_items: list[Mapping[str, Any]] = []
    for item in ordered:
        handle = (item["memory_id"], int(item["version"]))
        document = _record_document(item, [])
        tokens = _encode(tokenizer, _canonical(document))
        if len(tokens) > max_record_tokens or used_tokens + len(tokens) > max_total_tokens:
            omitted += 1
            continue
        channel_id = (
            evidence_channel_id
            if handle in evidence_handles and item.get("entity_type") == "EVIDENCE"
            else memory_channel_id
        )
        selected.append({
            "handle": {"memory_id": handle[0], "version": handle[1]},
            "tokens": tokens,
            "channel_id": channel_id,
            "document": document,
            "candidate_provenance": {
                "priority": item.get("priority"),
                "query_relevance": item.get("query_relevance"),
                "semantic_relevance": item.get("semantic_relevance"),
                "score_components": dict(item.get("score_components") or {}),
            },
        })
        selected_items.append(item)
        used_tokens += len(tokens)

    accepted_handles = {
        (record["handle"]["memory_id"], record["handle"]["version"])
        for record in selected
    }
    # Then attach each edge only if both exact version-pinned endpoints survived
    # record packing. If relation text exceeds either budget, omit that relation
    # without removing or corrupting the underlying records.
    for record, item in zip(selected, selected_items):
        handle = (record["handle"]["memory_id"], record["handle"]["version"])
        relations = []
        seen_edges = set()
        for edge in item.get("causal_relations") or []:
            if not isinstance(edge, Mapping):
                continue
            source, target = edge.get("source") or {}, edge.get("target") or {}
            source_handle = (source.get("memory_id"), source.get("version"))
            target_handle = (target.get("memory_id"), target.get("version"))
            if (source_handle not in accepted_handles or target_handle not in accepted_handles
                or handle not in (source_handle, target_handle)):
                continue
            edge_key = (
                edge.get("edge_type"), source_handle, target_handle,
                edge.get("epistemic_status"), tuple(edge.get("evidence_refs") or ()),
            )
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            relations.append({
                "edge_type": edge.get("edge_type"),
                "epistemic_status": edge.get("epistemic_status"),
                "confidence": edge.get("confidence"),
                "source": {"memory_id": source_handle[0], "version": source_handle[1]},
                "target": {"memory_id": target_handle[0], "version": target_handle[1]},
                "evidence_refs": list(edge.get("evidence_refs") or []),
            })
        if not relations:
            continue
        original_document = record["document"]
        original_tokens = record["tokens"]
        candidate_document = dict(original_document)
        candidate_document["causal_relations"] = relations
        candidate_tokens = _encode(tokenizer, _canonical(candidate_document))
        token_delta = len(candidate_tokens) - len(original_tokens)
        if (len(candidate_tokens) <= max_record_tokens
            and used_tokens + token_delta <= max_total_tokens):
            record["document"] = candidate_document
            record["tokens"] = candidate_tokens
            used_tokens += token_delta

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to build native LCSI tensors") from exc

    if selected:
        width = max(len(record["tokens"]) for record in selected)
        input_ids = torch.full((1, len(selected), width), pad_token_id, dtype=torch.long)
        type_ids = torch.full((1, len(selected), width), memory_channel_id, dtype=torch.long)
        token_mask = torch.zeros((1, len(selected), width), dtype=torch.bool)
        record_mask = torch.zeros((1, len(selected)), dtype=torch.bool)
        for index, record in enumerate(selected):
            count = len(record["tokens"])
            if count:
                input_ids[0, index, :count] = torch.tensor(record["tokens"], dtype=torch.long)
                type_ids[0, index, :count] = record["channel_id"]
                token_mask[0, index, :count] = True
                record_mask[0, index] = True
    else:
        input_ids = torch.full((1, 1, 1), pad_token_id, dtype=torch.long)
        type_ids = torch.full((1, 1, 1), memory_channel_id, dtype=torch.long)
        token_mask = torch.zeros((1, 1, 1), dtype=torch.bool)
        record_mask = torch.zeros((1, 1), dtype=torch.bool)

    # A relation is model-visible only when both exact endpoint versions
    # survived every record/token budget. Candidate membership alone is not enough.
    selected_handles = {
        (record["handle"]["memory_id"], record["handle"]["version"])
        for record in selected
    }
    for record in selected:
        record["document"]["causal_relations"] = [
            edge for edge in record["document"]["causal_relations"]
            if (edge["source"]["memory_id"], edge["source"]["version"]) in selected_handles
            and (edge["target"]["memory_id"], edge["target"]["version"]) in selected_handles
        ]
        # Re-encode after pruning. Otherwise token IDs could still contain a
        # relation removed from the provenance sidecar when its other endpoint
        # failed the final budget.
        record["tokens"] = _encode(tokenizer, _canonical(record["document"]))
    used_tokens = sum(len(record["tokens"]) for record in selected)

    provenance = []
    for index, record in enumerate(selected):
        provenance.append({
            "record_index": index,
            "handle": dict(record["handle"]),
            "entity_type": record["document"]["entity_type"],
            "lifecycle_status": record["document"]["lifecycle_status"],
            "epistemic_status": record["document"]["epistemic_status"],
            "epistemic_status_claim": record["document"]["epistemic_status_claim"],
            "epistemic_status_claim_source": record["document"]["epistemic_status_claim_source"],
            "confidence": record["document"]["confidence"],
            "source_refs": list(record["document"]["source_refs"]),
            "content_sha256": record["document"]["content_sha256"],
            "candidate_provenance": dict(record["candidate_provenance"]),
            "causal_relations": list(record["document"]["causal_relations"]),
            "channel_id": record["channel_id"],
            "token_count": len(record["tokens"]),
        })

    return {
        "cognitive_state_input_ids": input_ids,
        "cognitive_state_type_ids": type_ids,
        "cognitive_state_attention_mask": token_mask,
        "record_mask": record_mask,
        "provenance": provenance,
        "budget": {
            "candidate_records": len(unique),
            "selected_records": len(selected),
            "omitted_records": omitted,
            "selected_tokens": used_tokens,
            "max_records": max_records,
            "max_record_tokens": max_record_tokens,
            "max_total_tokens": max_total_tokens,
            "counterevidence_intent": explicit_counterevidence,
        },
    }
