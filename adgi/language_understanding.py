"""Convert an LLM language draft into an inspectable, non-factual semantic graph.

The graph is a candidate interpretation of an utterance, not a world-state update.
Ambiguity is preserved; no capability is selected or executed here.
"""
from __future__ import annotations

from typing import Any, Mapping

from .language_provider import LanguageProvider, LanguageRequest, invoke_language_provider


def _as_list(value: Any, field: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"semantic frame field {field} must be a list")
    return value


def _node(node_id: str, node_type: str, **attributes: Any) -> dict[str, Any]:
    return {"id": node_id, "type": node_type, **attributes}


def build_semantic_graph(text: str, frame: Mapping[str, Any]) -> dict[str, Any]:
    """Build an inspectable graph while preserving the candidate/fact distinction."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be non-empty")
    if not isinstance(frame, Mapping):
        raise ValueError("semantic frame must be an object")

    nodes = [_node("utterance:1", "utterance", text=text)]
    edges = []
    intent = {
        "operation_hint": frame.get("operation_hint", "unknown"),
        "user_goal": frame.get("user_goal"),
        "speech_act": frame.get("speech_act", "other"),
        "arguments": frame.get("arguments", {}),
        "language": frame.get("language"),
        "confidence": frame.get("confidence"),
        "epistemic_status": "model_generated_candidate_not_verified_fact",
    }
    nodes.append(_node("intent:1", "intent", **intent))
    edges.append({"source": "utterance:1", "relation": "expresses_candidate", "target": "intent:1"})

    for index, entity in enumerate(_as_list(frame.get("entities"), "entities"), 1):
        if not isinstance(entity, Mapping):
            raise ValueError(f"entities[{index - 1}] must be an object")
        node_id = f"entity:{index}"
        attributes = dict(entity)
        attributes.pop("id", None)
        attributes.pop("type", None)
        attributes["epistemic_status"] = "model_extracted_candidate"
        nodes.append(_node(node_id, "entity", **attributes))
        edges.append({"source": "intent:1", "relation": "mentions", "target": node_id})

    for index, relation in enumerate(_as_list(frame.get("relations"), "relations"), 1):
        if not isinstance(relation, Mapping):
            raise ValueError(f"relations[{index - 1}] must be an object")
        node_id = f"relation:{index}"
        attributes = dict(relation)
        attributes.pop("id", None)
        attributes.pop("type", None)
        attributes["epistemic_status"] = "model_extracted_candidate"
        nodes.append(_node(node_id, "relation", **attributes))
        edges.append({"source": "intent:1", "relation": "proposes_relation", "target": node_id})

    for field, node_type in (
        ("constraints", "constraint"), ("temporal_context", "temporal_context"),
        ("coreferences", "coreference"), ("ambiguities", "ambiguity"),
        ("clarification_questions", "clarification_question"),
    ):
        value = frame.get(field)
        if field == "temporal_context" and isinstance(value, Mapping):
            value = [dict(value)]
        for index, item in enumerate(_as_list(value, field), 1):
            node_id = f"{node_type}:{index}"
            nodes.append(_node(node_id, node_type, value=item,
                               epistemic_status="model_extracted_candidate"))
            edges.append({"source": "intent:1", "relation": f"has_{node_type}", "target": node_id})

    ambiguities = _as_list(frame.get("ambiguities"), "ambiguities")
    questions = _as_list(frame.get("clarification_questions"), "clarification_questions")
    missing_core = not frame.get("user_goal") and frame.get("operation_hint") in {None, "", "unknown"}
    status = "needs_clarification" if ambiguities or questions or missing_core else "semantic_frame_drafted"
    return {
        "status": status,
        "semantic_frame": dict(frame),
        "semantic_graph": {
            "schema_version": "adgi-semantic-graph-v1",
            "nodes": nodes, "edges": edges,
            "epistemic_status": "candidate_interpretation_not_world_fact",
        },
        "requires_clarification": status == "needs_clarification",
        "world_state_mutated": False,
        "dispatch_authority": "none",
    }



def validate_coreference_provenance(
    frame: Mapping[str, Any], context: Mapping[str, Any]
) -> dict[str, Any]:
    """Downgrade references not grounded in earlier, explicit user-input turns."""
    result = dict(frame)
    raw_coreferences = result.get("coreferences", [])
    if raw_coreferences is None:
        raw_coreferences = []
    if not isinstance(raw_coreferences, list):
        raise ValueError("semantic frame field coreferences must be a list")

    turns = context.get("recent_turns", [])
    if not isinstance(turns, list):
        turns = []
    user_turns = {
        turn.get("turn_id"): {
            "content": turn.get("content", ""),
            "tokens": set(),
        }
        for turn in turns
        if isinstance(turn, Mapping)
        and turn.get("role") == "user"
        and turn.get("source") == "user_input"
        and isinstance(turn.get("turn_id"), str)
        and isinstance(turn.get("content"), str)
    }
    prior_candidates = context.get("prior_interpretation_candidates", [])
    if not isinstance(prior_candidates, list):
        prior_candidates = []
    for candidate in prior_candidates:
        if not isinstance(candidate, Mapping):
            continue
        turn_id = candidate.get("turn_id")
        if (
            not isinstance(turn_id, str)
            or turn_id not in user_turns
            or candidate.get("epistemic_status") != "candidate_not_verified_fact"
        ):
            continue
        semantic_frame = candidate.get("semantic_frame")
        if not isinstance(semantic_frame, Mapping):
            continue
        entities = semantic_frame.get("entities", [])
        if not isinstance(entities, list):
            continue
        for entity in entities:
            if not isinstance(entity, Mapping):
                continue
            for key in ("id", "value", "name", "entity_id", "canonical_id"):
                value = entity.get(key)
                if isinstance(value, str) and value.strip():
                    user_turns[turn_id]["tokens"].add(value.strip())

    def grounded(referent: str, turn_id: str | None = None) -> bool:
        sources = (
            [user_turns[turn_id]]
            if turn_id in user_turns else []
        ) if turn_id is not None else list(user_turns.values())
        return any(
            referent in source["tokens"] or referent in source["content"]
            for source in sources
        )

    coreferences = []
    added_ambiguities = []
    added_questions = []
    for raw in raw_coreferences:
        if not isinstance(raw, Mapping):
            raise ValueError("semantic frame coreferences must contain objects")
        item = dict(raw)
        mention = item.get("mention", "该指代")
        status = item.get("resolution_status")
        if status == "resolved":
            referent = item.get("referent_id")
            source_turn = item.get("source_turn_id")
            if (
                isinstance(referent, str) and referent.strip()
                and isinstance(source_turn, str) and grounded(referent, source_turn)
            ):
                item["provenance_status"] = "verified_prior_user_input"
            else:
                item.pop("referent_id", None)
                item["resolution_status"] = "unresolved"
                item["provenance_status"] = "rejected_untrusted_or_unverifiable_source"
                item["provenance_reason"] = "referent_not_grounded_in_prior_user_input"
                added_ambiguities.append({
                    "kind": "coreference", "mention": mention,
                    "reason": "referent_not_grounded_in_prior_user_input",
                })
                added_questions.append(f"你说的“{mention}”具体指什么？")
        elif status == "ambiguous":
            candidates = item.get("candidate_referent_ids", [])
            grounded_candidates = [
                candidate for candidate in candidates
                if isinstance(candidate, str) and grounded(candidate)
            ]
            item["candidate_referent_ids"] = grounded_candidates
            if len(grounded_candidates) >= 2:
                item["provenance_status"] = "candidates_grounded_in_prior_user_input"
                added_ambiguities.append({
                    "kind": "coreference", "mention": mention,
                    "candidate_referent_ids": grounded_candidates,
                })
                added_questions.append(f"你说的“{mention}”指的是哪一个对象？")
            else:
                item.pop("referent_id", None)
                item["resolution_status"] = "unresolved"
                item["provenance_status"] = "rejected_insufficient_grounded_candidates"
                item["provenance_reason"] = "fewer_than_two_grounded_candidates"
                added_ambiguities.append({
                    "kind": "coreference", "mention": mention,
                    "candidate_referent_ids": grounded_candidates,
                    "reason": "fewer_than_two_grounded_candidates",
                })
                added_questions.append(f"你说的“{mention}”具体指什么？")
        else:
            item["provenance_status"] = "unresolved"
            added_ambiguities.append({
                "kind": "coreference", "mention": mention,
                "reason": "no_resolved_referent",
            })
            added_questions.append(f"你说的“{mention}”具体指什么？")
        coreferences.append(item)

    result["coreferences"] = coreferences
    ambiguities = result.get("ambiguities", [])
    questions = result.get("clarification_questions", [])
    if ambiguities is None:
        ambiguities = []
    if questions is None:
        questions = []
    if not isinstance(ambiguities, list) or not isinstance(questions, list):
        raise ValueError("ambiguities and clarification_questions must be lists")
    result["ambiguities"] = list(ambiguities) + added_ambiguities
    result["clarification_questions"] = list(questions) + [
        question for question in added_questions if question not in questions
    ]
    return result

def understand_text(provider: LanguageProvider | None,
                    request: LanguageRequest) -> dict[str, Any]:
    """Run provider interpretation and convert it into an ADGI semantic graph."""
    result = invoke_language_provider(provider, request)
    if result["status"] != "drafted" or result.get("intent_draft") is None:
        return {
            "status": result["status"], "semantic_frame": None, "semantic_graph": None,
            "requires_clarification": True, "world_state_mutated": False,
            "dispatch_authority": "none", "audit": result["audit"],
        }
    grounded_frame = validate_coreference_provenance(
        result["intent_draft"], request.context
    )
    graph = build_semantic_graph(request.text, grounded_frame)
    return {**graph, "audit": result["audit"], "provider_status": result["status"]}
