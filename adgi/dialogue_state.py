"""Conservative, non-mutating projection of dialogue update proposals."""
from __future__ import annotations

from collections import defaultdict
import json
from typing import Any, Mapping


def build_dialogue_state_proposal(
    events: list[Mapping[str, Any]], *, context_complete: bool = True
) -> dict[str, Any]:
    """Reconcile only provenance-checked, explicitly resolved candidate updates."""
    if not isinstance(events, list):
        raise ValueError("dialogue update events must be a list")
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    unresolved: list[dict[str, Any]] = []
    supported = {"supplement", "correct", "retract", "clarify", "contradict"}
    for event in events:
        if not isinstance(event, Mapping):
            continue
        update = event.get("update")
        update = update if isinstance(update, Mapping) else {}
        validation = event.get("target_validation")
        validation = validation if isinstance(validation, Mapping) else {}
        target, field = update.get("target_turn_id"), update.get("target_field")
        scope_value = update.get("scope")
        scope_is_declared = (
            isinstance(scope_value, str) and bool(scope_value.strip())
        ) or (isinstance(scope_value, Mapping) and bool(scope_value))
        try:
            scope_key = (
                json.dumps(
                    scope_value, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"), allow_nan=False,
                )
                if scope_is_declared else None
            )
        except (TypeError, ValueError):
            scope_key = None
        eligible = (
            scope_key is not None
            and validation.get("status") == "resolved_user_turn"
            and event.get("epistemic_status") == "candidate_not_verified_fact"
            and update.get("status") == "resolved"
            and update.get("update_type") in supported
            and isinstance(target, str) and bool(target.strip())
            and isinstance(field, str) and bool(field.strip())
        )
        item = {
            "event_id": event.get("event_id"),
            "source_turn_id": event.get("source_turn_id"),
            "source_interpretation_id": event.get("source_interpretation_id"),
            "target_turn_id": target, "target_field": field,
            "target_validation_status": validation.get("status", "unknown_target_validation"),
            "update_type": update.get("update_type", "unknown"),
            "previous_value": update.get("previous_value"),
            "new_value": update.get("new_value"),
            "scope": update.get("scope"),
            "status": "candidate_pending_review" if eligible else "needs_clarification",
            "applied": False, "epistemic_status": "candidate_not_verified_fact",
        }
        (grouped[(target, field, scope_key)] if eligible else unresolved).append(item)

    reconciled, conflicts, superseded, retracted = [], 0, 0, 0
    for records in grouped.values():
        current = None
        conflict_latched = False
        for item in records:
            kind = item["update_type"]
            # Once two candidate values conflict, later model proposals cannot
            # silently choose a winner. Only an external adjudication workflow
            # may clear this group; the reducer itself remains proposal-only.
            if conflict_latched:
                item["status"] = "conflicted"
                item["blocked_by_prior_conflict"] = True
                reconciled.append(item)
                continue
            if kind == "contradict":
                item["status"] = "conflicted"
                if current is not None:
                    current["status"] = "conflicted"
                conflicts += 1
                current = None
                conflict_latched = True
            elif kind == "retract":
                if current is None or item["previous_value"] != current["new_value"]:
                    item["status"] = "needs_clarification"
                else:
                    item["status"] = "retracted_candidate"
                    retracted += 1
                    current["status"] = "superseded_candidate"
                    superseded += 1
                current = None
            elif current is None:
                current = item
            elif item["previous_value"] is not None and item["previous_value"] == current["new_value"]:
                current["status"] = "superseded_candidate"
                superseded += 1
                current = item
            elif item["new_value"] == current["new_value"]:
                item["status"] = "duplicate_candidate"
            else:
                current["status"] = item["status"] = "conflicted"
                conflicts += 1
                current = None
                conflict_latched = True
            reconciled.append(item)

    items = reconciled + unresolved
    if not context_complete:
        # A visible event subset cannot establish a complete reconciliation.
        for item in items:
            item["pre_incomplete_status"] = item["status"]
            item["status"] = "needs_clarification"
        conflicts = superseded = retracted = 0

    return {
        "schema_version": "adgi-dialogue-state-proposal-v1",
        "status": "incomplete_requires_clarification" if not context_complete
                 else ("needs_review" if items else "no_proposals"),
        "items": items,
        "summary": {
            "proposal_count": len(items),
            "unresolved_count": sum(x["status"] == "needs_clarification" for x in items),
            "conflict_count": conflicts,
            "superseded_candidate_count": superseded,
            "retracted_candidate_count": retracted,
        },
        "context_complete": bool(context_complete),
        "reconciliation_suppressed": not context_complete,
        "applied": False, "world_state_mutated": False, "dispatch_authority": "none",
        "epistemic_status": "candidate_not_verified_fact",
    }
