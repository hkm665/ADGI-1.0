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
from .language_understanding import build_semantic_graph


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


def _semantic_graph_projection(graph: Any) -> dict[str, Any] | None:
    """Validate and consume the persisted graph as the canonical semantic projection.

    Graph nodes are still model candidates, not facts. This boundary checks graph
    integrity and uses its typed nodes as task-candidate input; it does not ground
    entities or relations against external reality.
    """
    if graph is None:
        return None  # Legacy persisted interpretations remain readable.
    if not isinstance(graph, Mapping):
        raise TaskModelCandidateError("semantic_graph must be an object")
    if graph.get("schema_version") != "adgi-semantic-graph-v1":
        raise TaskModelCandidateError("unsupported semantic_graph schema")
    if graph.get("epistemic_status") != "candidate_interpretation_not_world_fact":
        raise TaskModelCandidateError("semantic_graph epistemic status is invalid")
    nodes = graph.get("nodes")
    edges = graph.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise TaskModelCandidateError("semantic_graph nodes and edges must be lists")
    by_id: dict[str, Mapping[str, Any]] = {}
    for index, node in enumerate(nodes):
        if not isinstance(node, Mapping):
            raise TaskModelCandidateError(f"semantic_graph.nodes[{index}] must be an object")
        node_id, node_type = node.get("id"), node.get("type")
        if not isinstance(node_id, str) or not node_id or node_id in by_id:
            raise TaskModelCandidateError("semantic_graph node ids must be unique non-empty strings")
        if not isinstance(node_type, str) or not node_type:
            raise TaskModelCandidateError(f"semantic_graph.nodes[{index}].type must be non-empty")
        by_id[node_id] = node
    if sum(1 for node in nodes if node.get("type") == "intent") != 1:
        raise TaskModelCandidateError("semantic_graph must contain exactly one intent node")
    for index, edge in enumerate(edges):
        if not isinstance(edge, Mapping):
            raise TaskModelCandidateError(f"semantic_graph.edges[{index}] must be an object")
        if edge.get("source") not in by_id or edge.get("target") not in by_id:
            raise TaskModelCandidateError(f"semantic_graph.edges[{index}] references an unknown node")
        if not isinstance(edge.get("relation"), str) or not edge["relation"]:
            raise TaskModelCandidateError(f"semantic_graph.edges[{index}].relation must be non-empty")

    intent_nodes = [node for node in nodes if node.get("type") == "intent"]
    intent_node = intent_nodes[0]
    if intent_node.get("epistemic_status") != "model_generated_candidate_not_verified_fact":
        raise TaskModelCandidateError("semantic_graph intent epistemic status is invalid")
    projected: dict[str, Any] = {
        "intent": {key: value for key, value in intent_node.items()
                   if key not in {"id", "type", "epistemic_status"}},
        "entities": [], "relations": [], "constraints": [],
        "temporal_context": [], "coreferences": [], "ambiguities": [],
        "clarification_questions": [], "discourse_updates": [],
    }
    node_type_to_field = {
        "entity": "entities", "relation": "relations",
        "constraint": "constraints", "temporal_context": "temporal_context",
        "coreference": "coreferences", "ambiguity": "ambiguities",
        "clarification_question": "clarification_questions",
        "discourse_update": "discourse_updates",
    }
    for node in nodes:
        field = node_type_to_field.get(node["type"])
        if field is None:
            continue
        if node["type"] in {"entity", "relation"}:
            item = {key: value for key, value in node.items()
                    if key not in {"id", "type", "epistemic_status"}}
            projected[field].append(item)
        else:
            if "value" not in node:
                raise TaskModelCandidateError(
                    f"semantic_graph {node['type']} node must contain value")
            projected[field].append(node["value"])
    return projected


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
    graph_projection = _semantic_graph_projection(interpretation.semantic_graph)
    if graph_projection is not None:
        expected_graph = build_semantic_graph(turn.content, frame)["semantic_graph"]
        expected_digest = hashlib.sha256(json.dumps(
            expected_graph, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        actual_digest = hashlib.sha256(json.dumps(
            interpretation.semantic_graph, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        if actual_digest != expected_digest:
            raise TaskModelCandidateError(
                "semantic_graph does not match the persisted semantic frame and source turn")
    intent_source = graph_projection["intent"] if graph_projection is not None else frame
    operation_hint = _text(intent_source.get("operation_hint"), "operation_hint") or "unknown"
    user_goal = _text(intent_source.get("user_goal"), "user_goal")
    speech_act = _text(intent_source.get("speech_act"), "speech_act") or "other"
    arguments = intent_source.get("arguments", {})
    if not isinstance(arguments, Mapping):
        raise TaskModelCandidateError("semantic frame arguments must be an object")

    if graph_projection is None:
        # Backward compatibility for interpretations persisted before semantic graphs.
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
    else:
        # The typed graph is now an actual consumer input, not a stored-only artifact.
        entities = graph_projection["entities"]
        relations = graph_projection["relations"]
        constraints = graph_projection["constraints"]
        temporal = graph_projection["temporal_context"]
        coreferences = graph_projection["coreferences"]
        ambiguities = graph_projection["ambiguities"]
        questions = graph_projection["clarification_questions"]

    unresolved: list[dict[str, Any]] = []
    for index, value in enumerate(ambiguities):
        unresolved.append({"kind": "ambiguity", "index": index, "candidate": value})
    for index, value in enumerate(questions):
        unresolved.append({"kind": "clarification_question", "index": index, "candidate": value})
    discourse_updates = (
        graph_projection["discourse_updates"] if graph_projection is not None
        else _list(frame.get("discourse_updates"), "discourse_updates")
    )
    turn_positions = {item.turn_id: position for position, item in enumerate(state.turns)}
    current_turn_position = turn_positions[turn_id]
    for index, update in enumerate(discourse_updates):
        if not isinstance(update, Mapping):
            raise TaskModelCandidateError(
                f"discourse_updates[{index}] must be an object")
        unresolved_reason = None
        if update.get("status") in {"ambiguous", "unresolved"}:
            unresolved_reason = "model_marked_update_unresolved"
        elif update.get("update_type") in {"contradict", "unknown"}:
            unresolved_reason = "update_type_requires_clarification"
        elif update.get("status") == "resolved" and update.get("update_type") in {
            "correct", "retract", "clarify"
        }:
            target_turn_id = update.get("target_turn_id")
            target_position = turn_positions.get(target_turn_id)
            if target_position is None:
                unresolved_reason = "target_turn_not_found"
            elif target_position >= current_turn_position:
                unresolved_reason = "target_turn_is_not_prior"
            else:
                target_turn = state.turns[target_position]
                if target_turn.role != "user" or target_turn.source != "user_input":
                    unresolved_reason = "target_turn_is_not_user_input"
        if unresolved_reason is not None:
            unresolved.append({
                "kind": "unresolved_discourse_update",
                "index": index,
                "reason": unresolved_reason,
                "candidate": dict(update),
            })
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
            "semantic_graph_digest": hashlib.sha256(json.dumps(
                interpretation.semantic_graph, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
                if interpretation.semantic_graph is not None else None,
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
        "semantic_graph": dict(interpretation.semantic_graph) if interpretation.semantic_graph is not None else None,
        "entities": entities,
        "relations": relations,
        "candidate_arguments": dict(arguments),
        "constraints": constraints,
        "temporal_context": temporal,
        "coreferences": coreferences,
        "discourse_updates": discourse_updates,
        "dialogue_update_policy": "append_only_proposal_not_applied",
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
