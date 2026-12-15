"""Turn a stored NLP interpretation into a non-executable task-model candidate.

This is a provenance-checked normalization boundary, not a capability resolver.
No model field can select a registered capability, create an executable workflow,
authorize an action, or assert user confirmation.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from .nlp_system import ConversationStore, NLPSystemError


class TaskModelCandidateError(ValueError):
    """Invalid or ungrounded task-model candidate request."""


def _text(value: Any, field: str, *, required: bool = False) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or (required and not value.strip()):
        raise TaskModelCandidateError(f"{field} must be a non-empty string")
    return value.strip()


def _list(value: Any, field: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TaskModelCandidateError(f"semantic frame {field} must be a list")
    return value


def prepare_task_model_candidate(
    store: ConversationStore,
    *,
    conversation_id: str,
    turn_id: str,
    interpretation_id: str,
) -> dict[str, Any]:
    """Build a reviewable candidate only from the exact persisted user turn.

    The caller must supply identifiers returned by nlp_system_process. This
    prevents a detached semantic frame or an interpretation from another turn
    being silently attached to a task.
    """
    for field, value in (
        ("conversation_id", conversation_id),
        ("turn_id", turn_id),
        ("interpretation_id", interpretation_id),
    ):
        _text(value, field, required=True)

    state = store.load(conversation_id)
    turn = next((item for item in state.turns if item.turn_id == turn_id), None)
    if turn is None:
        raise TaskModelCandidateError("turn_id is not present in the requested conversation")
    if turn.role != "user" or turn.source != "user_input":
        raise TaskModelCandidateError("task candidates must originate from a persisted user_input turn")
    latest_user_turn = next(
        (item for item in reversed(state.turns)
         if item.role == "user" and item.source == "user_input"),
        None,
    )
    if latest_user_turn is None or latest_user_turn.turn_id != turn_id:
        raise TaskModelCandidateError(
            "turn_id is stale; prepare the task candidate from the latest user turn"
        )

    interpretation = next(
        (item for item in state.interpretations
         if item.interpretation_id == interpretation_id), None)
    if interpretation is None:
        raise TaskModelCandidateError("interpretation_id is not present in the requested conversation")
    if interpretation.turn_id != turn_id:
        raise TaskModelCandidateError("interpretation does not belong to the supplied user turn")
    if interpretation.status not in {"semantic_frame_drafted", "needs_clarification"} or not isinstance(
        interpretation.semantic_frame, Mapping
    ):
        raise TaskModelCandidateError("interpretation has no usable semantic frame")

    frame = dict(interpretation.semantic_frame)
    operation_hint = _text(frame.get("operation_hint"), "operation_hint") or "unknown"
    user_goal = _text(frame.get("user_goal"), "user_goal")
    speech_act = _text(frame.get("speech_act"), "speech_act") or "other"
    arguments = frame.get("arguments", {})
    if not isinstance(arguments, Mapping):
        raise TaskModelCandidateError("semantic frame arguments must be an object")

    entities = _list(frame.get("entities"), "entities")
    relations = _list(frame.get("relations"), "relations")
    constraints = _list(frame.get("constraints"), "constraints")
    temporal = frame.get("temporal_context", [])
    if isinstance(temporal, Mapping):
        temporal = [dict(temporal)]
    temporal = _list(temporal, "temporal_context")
    coreferences = _list(frame.get("coreferences"), "coreferences")
    ambiguities = _list(frame.get("ambiguities"), "ambiguities")
    questions = _list(frame.get("clarification_questions"), "clarification_questions")

    unresolved: list[dict[str, Any]] = []
    for index, value in enumerate(ambiguities):
        unresolved.append({"kind": "ambiguity", "index": index, "candidate": value})
    for index, value in enumerate(questions):
        unresolved.append({"kind": "clarification_question", "index": index, "candidate": value})
    if not user_goal:
        unresolved.append({"kind": "missing_user_goal"})
    if operation_hint == "unknown":
        unresolved.append({"kind": "unknown_operation_hint"})
    if interpretation.context_truncated:
        unresolved.append({
            "kind": "context_incomplete",
            "context_loss_manifest": interpretation.context_loss_manifest or {},
        })

    # All model-provided structures remain untrusted candidate data. The digest
    # binds the normalized object to the exact persisted utterance and IDs.
    candidate = {
        "schema": "adgi-task-model-candidate-v1",
        "candidate_id": hashlib.sha256(
            (conversation_id + "\\0" + turn_id + "\\0" + interpretation_id).encode("utf-8")
        ).hexdigest(),
        "provenance": {
            "conversation_id": conversation_id,
            "conversation_version": state.version,
            "turn_id": turn_id,
            "interpretation_id": interpretation_id,
            "source": "persisted_user_input",
            "source_text_digest": hashlib.sha256(turn.content.encode("utf-8")).hexdigest(),
            "interpretation_status": interpretation.status,
            "epistemic_status": interpretation.epistemic_status,
            "interpretation_audit_digest": interpretation.audit_digest,
            "context_truncated": interpretation.context_truncated,
            "context_loss_manifest": interpretation.context_loss_manifest or {
                "dropped_turns": [], "dropped_interpretations": []},
        },
        "source_text": turn.content,
        "intent": {
            "operation_hint": operation_hint,
            "user_goal": user_goal,
            "speech_act": speech_act,
        },
        "entities": entities,
        "relations": relations,
        "candidate_arguments": dict(arguments),
        "constraints": constraints,
        "temporal_context": temporal,
        "coreferences": coreferences,
        "unresolved_slots": unresolved,
        "review_status": "needs_clarification" if unresolved else "awaiting_user_confirmation",
        "required_next_step": (
            "resolve_unresolved_slots_then_rebuild_candidate"
            if unresolved else "obtain_explicit_user_confirmation"
        ),
        "executable": False,
        "capability_id": None,
        "dispatch_authority": "none",
        "user_confirmed": False,
        "world_state_mutated": False,
    }
    canonical = json.dumps(candidate, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    candidate["candidate_digest"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return candidate
