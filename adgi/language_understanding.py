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
        entity_type = attributes.pop("type", None)
        if entity_type is not None and "entity_type" not in attributes:
            attributes["entity_type"] = entity_type
        attributes["epistemic_status"] = "model_extracted_candidate"
        nodes.append(_node(node_id, "entity", **attributes))
        edges.append({"source": "intent:1", "relation": "mentions", "target": node_id})

    for index, relation in enumerate(_as_list(frame.get("relations"), "relations"), 1):
        if not isinstance(relation, Mapping):
            raise ValueError(f"relations[{index - 1}] must be an object")
        node_id = f"relation:{index}"
        attributes = dict(relation)
        attributes.pop("id", None)
        relation_type = attributes.pop("type", None)
        if relation_type is not None and "relation_type" not in attributes:
            attributes["relation_type"] = relation_type
        attributes["epistemic_status"] = "model_extracted_candidate"
        nodes.append(_node(node_id, "relation", **attributes))
        edges.append({"source": "intent:1", "relation": "proposes_relation", "target": node_id})

    for field, node_type in (
        ("constraints", "constraint"), ("temporal_context", "temporal_context"),
        ("coreferences", "coreference"), ("ambiguities", "ambiguity"),
        ("clarification_questions", "clarification_question"),
        ("discourse_updates", "discourse_update"),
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


def understand_text(provider: LanguageProvider | None,
                    request: LanguageRequest) -> dict[str, Any]:
    """Run provider interpretation and convert it into an ADGI semantic graph."""
    result = invoke_language_provider(provider, request)
    if result["status"] != "drafted" or result.get("intent_draft") is None:
        return {
            "status": result["status"], "semantic_frame": None, "semantic_graph": None,
            "requires_clarification": True, "world_state_mutated": False,
            "dispatch_authority": "none", "audit": result["audit"],
            "context_truncated": bool(request.context.get("context_truncated", False)),
            "context_continuity_status": request.context.get(
                "context_continuity_status", "complete"),
            "context_loss_manifest": request.context.get("context_loss_manifest", {}),
        }
    graph = build_semantic_graph(request.text, result["intent_draft"])
    response_body = (result.get("audit") or {}).get("response_body") or {}
    raw_response = response_body.get("raw_response") or {}
    return {
        **graph,
        "audit": result["audit"],
        "provider_status": result["status"],
        "context_truncated": bool(
            request.context.get("context_truncated", False)
            or raw_response.get("context_truncated", False)
        ),
        "context_continuity_status": raw_response.get(
            "context_continuity_status",
            request.context.get("context_continuity_status", "complete")),
        "context_loss_manifest": raw_response.get(
            "context_loss_manifest",
            request.context.get("context_loss_manifest", {})),
    }
