"""HCCP-1: conservative, provenance-preserving context evidence pruning.

This is a deterministic pre-Transformer preparation stage, not a summarizer.
It only removes exact duplicates and explicitly superseded assertions. It never
infers that a later sentence corrects an earlier one from wording alone.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from typing import Any, Callable, Iterable


_PROTECTED_KINDS = {
    "fact", "constraint", "decision", "correction", "instruction",
    "safety_rule", "permission", "prohibition", "open_question",
    "preference", "user_preference", "goal", "temporal_constraint",
}


def _normalise_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", value).strip()


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _validate_record(record: dict[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise TypeError(f"records[{index}] must be a dict")
    item = dict(record)
    record_id = item.get("id")
    text = item.get("text")
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError(f"records[{index}].id must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"records[{index}].text must be a non-empty string")
    item["id"] = record_id.strip()
    item["text"] = text
    item["kind"] = str(item.get("kind", "unclassified")).lower()
    item["claim_key"] = str(item.get("claim_key", "")).strip()
    item["supersedes"] = list(item.get("supersedes", []))
    if any(not isinstance(value, str) or not value.strip() for value in item["supersedes"]):
        raise ValueError(f"records[{index}].supersedes must contain non-empty record IDs")
    if "importance" in item:
        score = item["importance"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
            raise ValueError(f"records[{index}].importance must be in [0, 1]")
    return item


def prepare_context_evidence(
    records: Iterable[dict[str, Any]],
    *,
    token_budget: int | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Deduplicate and resolve only explicit corrections, retaining full lineage.

    Each record has id/text and may include kind, claim_key, supersedes,
    importance, source, and arbitrary provenance fields. Exact duplicates are
    detected on normalized text plus claim_key. Contradictions are never merged.

    A token budget is optional. When supplied, a tokenizer callback is required.
    Protected semantic kinds and unclassified records are never silently dropped;
    if they cannot fit, this function raises instead of losing potentially useful
    evidence. Only explicitly low-priority, non-protected records may be omitted.
    """
    items = [_validate_record(record, i) for i, record in enumerate(records)]
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("record IDs must be unique")
    by_id = {item["id"]: item for item in items}

    # Explicit supersession graph. Reject dangling references and cycles.
    superseded_by: dict[str, list[str]] = defaultdict(list)
    for item in items:
        for old_id in item["supersedes"]:
            if old_id not in by_id:
                raise ValueError(f"{item['id']} supersedes unknown record {old_id}")
            if old_id == item["id"]:
                raise ValueError(f"{item['id']} cannot supersede itself")
            superseded_by[old_id].append(item["id"])

    # Explicit supersession must remain inside a declared claim scope.
    superseded_ids = set(superseded_by)
    for old_id in superseded_ids:
        old = by_id[old_id]
        if not old.get("claim_key") or any(
            by_id[new_id].get("claim_key") != old["claim_key"]
            for new_id in superseded_by[old_id]
        ):
            raise ValueError(
                f"superseding records for {old_id} must retain the same non-empty claim_key"
            )

    # Reject cycles in the supersession graph. A cyclic correction chain has
    # no well-defined active assertion and must never silently erase all nodes.
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(record_id: str) -> None:
        if record_id in visiting:
            raise ValueError("supersession graph contains a cycle")
        if record_id in visited:
            return
        visiting.add(record_id)
        for previous_id in by_id[record_id]["supersedes"]:
            visit(previous_id)
        visiting.remove(record_id)
        visited.add(record_id)

    for record_id in ids:
        visit(record_id)

    # Collapse only exact textual duplicates within the same claim scope and
    # semantic record kind; a correction is not interchangeable with a fact.
    duplicate_groups: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    for item in items:
        normalized = _normalise_text(item["text"])
        # Without an explicit claim scope, equal wording is not enough to prove
        # that two records refer to the same entity, time, or conversational task.
        # Keep each unscoped record independent rather than treating "" as a scope.
        scope_discriminator = "" if item["claim_key"] else item["id"]
        duplicate_groups[
            (item["claim_key"], item["kind"], _digest(normalized), scope_discriminator)
        ].append(item["id"])
    duplicate_of: dict[str, str] = {}
    for group in duplicate_groups.values():
        if len(group) < 2:
            continue
        canonical = group[0]
        for duplicate_id in group[1:]:
            duplicate_of[duplicate_id] = canonical

    # A duplicate that is explicitly corrected must not resurrect its content.
    # If one member of an exact-duplicate group is corrected, all aliases of
    # that same assertion become inactive; otherwise a duplicate could
    # accidentally resurrect a fact that the user explicitly corrected.
    duplicate_groups_by_id: dict[str, set[str]] = {}
    for group in duplicate_groups.values():
        group_ids = set(group)
        for record_id in group:
            duplicate_groups_by_id[record_id] = group_ids
    propagated_superseded = set(superseded_ids)
    for record_id in tuple(superseded_ids):
        propagated_superseded.update(duplicate_groups_by_id.get(record_id, set()))
    superseded_ids = propagated_superseded
    inactive_ids = superseded_ids | set(duplicate_of)
    active = [
        item for item in items
        if item["id"] not in inactive_ids
    ]

    omitted_for_budget: list[str] = []
    if token_budget is not None:
        if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0:
            raise ValueError("token_budget must be a positive integer")
        if token_counter is None:
            raise ValueError("token_counter is required when token_budget is set")
        if not callable(token_counter):
            raise TypeError("token_counter must be callable")

        def cost(item: dict[str, Any]) -> int:
            value = token_counter(item["text"])
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("token_counter must return a non-negative integer")
            return value

        mandatory = [
            item for item in active
            if item["kind"] in _PROTECTED_KINDS or item["kind"] == "unclassified"
            or item.get("protected") is True
        ]
        optional = [item for item in active if item not in mandatory]
        mandatory_cost = sum(cost(item) for item in mandatory)
        if mandatory_cost > token_budget:
            raise ValueError(
                "token budget is smaller than protected/unclassified evidence; "
                "increase budget or explicitly review the evidence"
            )
        selected = list(mandatory)
        remaining = token_budget - mandatory_cost
        # Stable priority ordering; source order is restored after selection.
        optional.sort(
            key=lambda item: (
                -float(item.get("importance", 0.0)),
                items.index(item),
            )
        )
        for item in optional:
            item_cost = cost(item)
            if item_cost <= remaining:
                selected.append(item)
                remaining -= item_cost
            else:
                omitted_for_budget.append(item["id"])
        selected_ids = {item["id"] for item in selected}
        active = [item for item in active if item["id"] in selected_ids]

    active_ids = {item["id"] for item in active}
    active_records = []
    for item in active:
        active_records.append({
            **item,
            "normalized_text": _normalise_text(item["text"]),
            "content_sha256": _digest(_normalise_text(item["text"])),
        })

    lineage = []
    for item in items:
        rid = item["id"]
        if rid in superseded_ids:
            state, reason = "superseded", "explicitly_superseded"
        elif rid in duplicate_of:
            state, reason = "duplicate", "exact_duplicate"
        elif rid in omitted_for_budget:
            state, reason = "budget_omitted", "optional_low_priority"
        elif rid in active_ids:
            state, reason = "active", "retained"
        else:
            state, reason = "inactive", "not_selected"
        lineage.append({
            "id": rid,
            "state": state,
            "reason": reason,
            "duplicate_of": duplicate_of.get(rid),
            "superseded_by": superseded_by.get(rid, []),
            "source": item.get("source"),
        })

    return {
        "schema": "adgi-hccp-semantic-pruning-v1",
        "input_record_count": len(items),
        "active_record_count": len(active_records),
        "exact_duplicate_count": len(duplicate_of),
        "explicitly_superseded_count": len(superseded_ids),
        "budget_omitted_count": len(omitted_for_budget),
        "active_records": active_records,
        "lineage": lineage,
        "safety_contract": {
            "no_inferred_corrections": True,
            "contradictions_preserved_unless_explicitly_superseded": True,
            "unclassified_records_are_protected": True,
            "superseded_records_remain_in_lineage": True,
            "byte_provenance_requires_source_metadata": True,
        },
    }
