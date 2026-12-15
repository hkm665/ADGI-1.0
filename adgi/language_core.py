"""ADGI compositional language cognition core.

This module unifies independently tested lexical grounding, relational grammar,
negation and binary-connective induction into one versioned language model.
It is a bounded research core over tokenized corpora, not an open-domain LLM.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from .semantic_formation import learn_lexical_grounding, interpret_composition as interpret_lexical
from .relational_semantics import induce_relational_grammar, interpret_event
from .semantic_operators import induce_negation_operator, interpret_with_operator
from .semantic_composition import induce_binary_connective, interpret_composition as interpret_binary


class LanguageCoreError(ValueError):
    pass


def _fingerprint(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def train_language_core(corpus: dict[str, Any]) -> dict[str, Any]:
    """Induce a compositional language model from aligned observations.

    Required corpus sections: lexical, relational, negation, connective. Each
    section retains its own evidence contract; no labels are silently shared.
    """
    if not isinstance(corpus, dict):
        raise LanguageCoreError("corpus must be an object")
    required = ("lexical", "relational", "negation", "connective")
    missing = [key for key in required if not isinstance(corpus.get(key), dict)]
    if missing:
        raise LanguageCoreError(f"missing corpus sections: {', '.join(missing)}")

    lexical = learn_lexical_grounding(corpus["lexical"])
    relational = induce_relational_grammar(corpus["relational"])
    negation = induce_negation_operator(corpus["negation"])
    connective = induce_binary_connective(corpus["connective"])

    components = {
        "lexical_grounding": lexical.get("status"),
        "relational_grammar": relational.get("status"),
        "negation_operator": negation.get("status"),
        "binary_connective": connective.get("status"),
    }
    required_status = {
        "lexical_grounding": "learned_with_uncertainty",
        "relational_grammar": "grammar_induced",
        "negation_operator": "operator_induced",
        "binary_connective": "connective_induced",
    }
    failed = [name for name, expected in required_status.items() if components[name] != expected]
    model = {
        "schema_version": 1,
        "model_type": "adgi_compositional_language_core",
        "model_version": "0.1.0",
        "model_id": "lang-" + _fingerprint({"corpus": corpus})[:16],
        "status": "ready" if not failed else "conditional",
        "components": components,
        "lexical_model": lexical,
        "relational_model": relational,
        "negation_model": negation,
        "connective_model": connective,
        "provenance": {
            "corpus_sha256": _fingerprint(corpus),
            "training_sections": list(required),
            "training_data_is_external_supervision": True,
        },
        "limitations": [
            "tokenized, controlled training corpora are required",
            "lexical grounding depends on paired world-fact observations",
            "relational grammar is limited to agent-action-patient transitive clauses",
            "negation and binary composition are limited to the induced marker forms",
            "no general Chinese word segmentation, coreference, tense, modality, quantification, or open-domain dialogue",
            "semantic interpretation does not independently establish real-world truth",
        ],
    }
    return {"status": model["status"], "failed_components": failed,
            "model": model, "component_status": components,
            "assurance": "unified compositional model assembly; each component remains bounded by its own training evidence"}


def _tokens(utterance: Any) -> list[str]:
    if isinstance(utterance, list) and all(isinstance(x, str) and x for x in utterance):
        return list(utterance)
    if isinstance(utterance, str) and utterance.strip():
        return utterance.split()
    raise LanguageCoreError("utterance must be non-empty text or a non-empty token list")


def _meaning_graph(event: dict[str, str], polarity: bool, source: str) -> dict[str, Any]:
    nodes = [
        {"id": "e1", "type": "entity", "value": event["agent"]},
        {"id": "p1", "type": "predicate", "value": event["action"]},
        {"id": "e2", "type": "entity", "value": event["patient"]},
        {"id": "q1", "type": "proposition", "polarity": polarity},
    ]
    edges = [
        {"source": "q1", "role": "agent", "target": "e1"},
        {"source": "q1", "role": "action", "target": "p1"},
        {"source": "q1", "role": "patient", "target": "e2"},
    ]
    return {"kind": "event_proposition", "nodes": nodes, "edges": edges,
            "truth_condition": "event_holds" if polarity else "event_does_not_hold",
            "source_utterance": source}


def interpret_language(model: dict[str, Any], utterance: Any, *, mode: str = "event",
                       left_truth: bool | None = None, right_truth: bool | None = None) -> dict[str, Any]:
    """Interpret one utterance using a trained language core.

    Modes: lexical (fact composition), event (role frame), proposition
    (event with induced negation), and binary (two-clause connective).
    """
    if not isinstance(model, dict) or model.get("model_type") != "adgi_compositional_language_core":
        raise LanguageCoreError("invalid language model")
    if model.get("status") != "ready":
        return {"status": "unknown", "reason": "language_model_not_ready", "model_id": model.get("model_id")}
    source = utterance if isinstance(utterance, str) else " ".join(utterance) if isinstance(utterance, list) else ""
    tokens = _tokens(utterance)

    if mode == "lexical":
        result = interpret_lexical(tokens, model["lexical_model"])
        return {"status": result.get("status", "unknown"), "meaning": result,
                "model_id": model["model_id"], "mode": mode}
    if mode == "event":
        result = interpret_event(tokens, model["relational_model"])
        if result.get("status") != "interpreted":
            return {"status": "unknown", "reason": result, "model_id": model["model_id"], "mode": mode}
        graph = _meaning_graph(result["event"], True, source)
        return {"status": "interpreted", "semantic_graph": graph,
                "model_id": model["model_id"], "mode": mode}
    if mode == "proposition":
        result = interpret_with_operator(tokens, model["negation_model"])
        if result.get("status") != "interpreted":
            return {"status": "unknown", "reason": result, "model_id": model["model_id"], "mode": mode}
        proposition = result["proposition"]
        graph = _meaning_graph(proposition["event"], proposition["polarity"], source)
        return {"status": "interpreted", "semantic_graph": graph,
                "model_id": model["model_id"], "mode": mode}
    if mode == "binary":
        result = interpret_binary(tokens, model["connective_model"], left_truth, right_truth)
        return {"status": result.get("status", "unknown"), "meaning": result,
                "model_id": model["model_id"], "mode": mode}
    raise LanguageCoreError("mode must be lexical, event, proposition, or binary")


def evaluate_language_core(corpus: dict[str, Any]) -> dict[str, Any]:
    """Train the integrated model and replay each component's untouched holdout."""
    trained = train_language_core(corpus)
    if trained["status"] != "ready":
        return {"status": "failed", "training": trained, "holdout": None}
    model = trained["model"]
    checks: list[dict[str, Any]] = []
    for row in corpus["relational"].get("holdout", []):
        actual = interpret_language(model, row.get("utterance"), mode="event")
        expected_status = row.get("expected_status", "interpreted")
        ok = actual["status"] == "unknown" if expected_status == "unknown" else (
            actual["status"] == "interpreted" and
            {e["role"]: next(n["value"] for n in actual["semantic_graph"]["nodes"] if n["id"] == e["target"])
             for e in actual["semantic_graph"]["edges"]} == row.get("expected_event"))
        checks.append({"family": "relational", "utterance": row.get("utterance"), "passed": ok, "actual_status": actual["status"]})
    for row in corpus["negation"].get("holdout", []):
        actual = interpret_language(model, row.get("utterance"), mode="proposition")
        expected_status = row.get("expected_status", "interpreted")
        if expected_status == "unknown":
            ok = actual["status"] == "unknown"
        else:
            graph = actual.get("semantic_graph", {})
            expected = row.get("expected", {})
            actual_event = {e["role"]: next(n["value"] for n in graph.get("nodes", []) if n["id"] == e["target"])
                            for e in graph.get("edges", [])}
            polarity = next((n.get("polarity") for n in graph.get("nodes", []) if n["type"] == "proposition"), None)
            ok = actual["status"] == "interpreted" and actual_event == expected.get("event") and polarity is (expected.get("polarity") is True)
        checks.append({"family": "negation", "utterance": row.get("utterance"), "passed": ok, "actual_status": actual["status"]})
    for row in corpus["lexical"].get("compositional_holdout", []):
        actual = interpret_language(model, row.get("utterance"), mode="lexical")
        expected_status = row.get("expected_status", "interpreted")
        ok = actual["status"] == "unknown" if expected_status == "unknown" else (
            actual["status"] == "interpreted" and set(actual["meaning"].get("predicted_facts", [])) == set(row.get("expected_facts", [])))
        checks.append({"family": "lexical", "utterance": row.get("utterance"), "passed": ok, "actual_status": actual["status"]})
    for row in corpus["connective"].get("holdout", []):
        actual = interpret_language(model, row.get("utterance"), mode="binary",
                                   left_truth=row.get("left_truth"), right_truth=row.get("right_truth"))
        expected_status = row.get("expected_status", "interpreted")
        ok = actual["status"] == "unknown" if expected_status == "unknown" else (
            actual["status"] == "interpreted" and actual["meaning"].get("result_truth") is row.get("expected_result_truth"))
        checks.append({"family": "connective", "utterance": row.get("utterance"), "passed": ok, "actual_status": actual["status"]})
    passed = sum(x["passed"] for x in checks)
    return {"status": "passed" if checks and passed == len(checks) else "failed",
            "model": model, "holdout": {"case_count": len(checks), "passed_count": passed,
            "failed_count": len(checks) - passed, "cases": checks},
            "assurance": "cross-component replay over predeclared component holdouts; this is not an independent open-domain language benchmark"}
