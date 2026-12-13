"""Raw-text Chinese natural-language ingress for ADGI.

This is an honest first-stage parser: raw text -> sentence boundaries -> learned
character-span hypotheses -> clause-local semantic frames -> conservative
cross-sentence coreference. It does not claim open-domain comprehension,
calibrated confidence, general coreference, or world truth.
Unknown and structurally ambiguous input is preserved and rejected rather than
silently converted into executable state changes.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from .induced_language_grounding import InductionError, interpret_with_induced_model


class NaturalLanguageError(ValueError):
    pass


_MAX_TEXT_CHARS = 20_000
_SENTENCE_END = re.compile(r"[。！？!?；;\n]+")
_QUESTION_CUES = ("吗", "呢", "什么", "谁", "哪里", "何时", "为什么", "怎么", "是否", "几")
_REQUEST_PREFIXES = ("请", "麻烦", "帮我", "劳驾", "请勿", "不要")


def _normalize(text: Any) -> str:
    if not isinstance(text, str):
        raise NaturalLanguageError("input must be raw text")
    value = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[\t\f\v ]+", " ", value).strip()
    if not value:
        raise NaturalLanguageError("input text must be non-empty")
    if len(value) > _MAX_TEXT_CHARS:
        raise NaturalLanguageError(f"input exceeds {_MAX_TEXT_CHARS} characters")
    return value


def _sentences(text: str) -> list[dict[str, Any]]:
    """Split only on explicit sentence punctuation; preserve exact normalized offsets."""
    result = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        left, right = start, end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            result.append({"text": text[left:right], "start": left, "end": right})
        start = end
    left, right = start, len(text)
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    if left < right:
        result.append({"text": text[left:right], "start": left, "end": right})
    return result


def _speech_act(sentence: str) -> str:
    if sentence.endswith(("？", "?")) or any(cue in sentence for cue in _QUESTION_CUES):
        return "question"
    if sentence.startswith(_REQUEST_PREFIXES):
        return "request_or_instruction"
    return "assertion_candidate"


def _event_graph(clause: dict[str, Any], source: str, offset: int, speech_act: str,
                 actor_resolution: dict[str, Any] | None = None) -> dict[str, Any]:
    actors = clause.get("actor", [])
    if not actors and actor_resolution and actor_resolution.get("actor"):
        actors = [actor_resolution["actor"]]
    actions = clause.get("actions", [])
    objects = clause.get("objects", [])
    recipients = clause.get("recipients", [])
    if len(actors) != 1 or len(actions) != 1 or len(objects) != 1 or len(recipients) > 1:
        return {"status": "ambiguous", "reason": "event frame requires exactly one actor/action/object and at most one recipient",
                "observed_roles": {"actor": actors, "action": actions, "object": objects, "recipient": recipients}}
    nodes = [
        {"id": "e1", "type": "entity", "value": actors[0]},
        {"id": "p1", "type": "predicate", "value": actions[0]},
        {"id": "e2", "type": "entity", "value": objects[0]},
        {"id": "q1", "type": "proposition", "polarity": not bool(clause.get("negated")),
         "asserted": speech_act == "assertion_candidate",
         "truth_condition": (("event_does_not_hold" if clause.get("negated") else "event_holds")
                            if speech_act == "assertion_candidate" else "not_asserted"),
         "illocutionary_force": speech_act},
    ]
    edges = [
        {"source": "q1", "role": "agent", "target": "e1"},
        {"source": "q1", "role": "action", "target": "p1"},
        {"source": "q1", "role": "patient", "target": "e2"},
    ]
    if recipients:
        nodes.append({"id": "e3", "type": "entity", "value": recipients[0]})
        edges.append({"source": "q1", "role": "recipient", "target": "e3"})
    for index, adjunct in enumerate(clause.get("adjuncts", []), start=1):
        node_id = f"a{index}"
        nodes.append({"id": node_id, "type": "context", "value": adjunct})
        edges.append({"source": "q1", "role": "adjunct", "target": node_id})
    return {
        "status": "interpreted",
        "semantic_graph": {
            "kind": "event_proposition", "nodes": nodes, "edges": edges,
            "truth_condition": (("event_does_not_hold" if clause.get("negated") else "event_holds")
                                if speech_act == "assertion_candidate" else "not_asserted"),
            "illocutionary_force": speech_act,
            "asserted": speech_act == "assertion_candidate",
            "actor_resolution": actor_resolution or {"method": "explicit_span", "inferred": False},
            "source_text": source, "source_offset": offset,
        },
    }


def _lexical_segmentation(sentence: str, lexicon_model: dict[str, Any] | None) -> dict[str, Any]:
    if lexicon_model is None:
        return {"status": "not_requested", "tokens": None,
                "assurance": "No word segmentation is claimed; role spans are not a general tokenizer."}
    from .unsupervised_chinese import segment_raw_chinese
    segmented = segment_raw_chinese(sentence, lexicon_model)
    return {**segmented, "assurance": "unsupervised lexical hypotheses; not gold-standard segmentation"}



_ACTOR_PRONOUNS = {"他", "她"}
_OBJECT_PRONOUNS = {"它"}
_UNSUPPORTED_PRONOUNS = {"他们", "她们", "它们", "其", "自己"}


def _resolve_discourse_coreference(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve only uniquely supported, role-compatible Chinese singular pronouns.

    This is deliberately conservative: actor pronouns may refer to a previously
    mentioned agent/recipient; object pronouns may refer to a previously
    mentioned patient. Ambiguous, plural, non-asserted, and unsupported cases
    remain unresolved. No entity is invented and no world state is changed.
    """
    history: list[dict[str, Any]] = []
    chains: dict[str, dict[str, Any]] = {}
    mentions: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    pronoun_count = 0

    for sentence_index, report in enumerate(reports):
        if report.get("speech_act") != "assertion_candidate":
            continue
        for clause_index, clause in enumerate(report.get("semantic_clauses", [])):
            if clause.get("status") != "interpreted":
                continue
            graph = clause.get("semantic_graph", {})
            nodes = graph.get("nodes", [])
            role_by_target = {
                edge.get("target"): edge.get("role")
                for edge in graph.get("edges", [])
                if edge.get("role") in {"agent", "patient", "recipient"}
            }
            clause_offset = graph.get("source_offset", clause.get("offset", 0))
            graph_mentions = []
            clause_text = clause.get("text", "")
            mention_cursor = 0
            for node in nodes:
                if node.get("type") != "entity" or node.get("id") not in role_by_target:
                    continue
                role = role_by_target[node["id"]]
                surface = node.get("value")
                local_position = clause_text.find(surface, mention_cursor) if isinstance(surface, str) else -1
                if local_position < 0 and isinstance(surface, str):
                    local_position = clause_text.find(surface)
                local_position = max(0, local_position)
                mention_offset = clause_offset + local_position
                if isinstance(surface, str) and local_position >= mention_cursor:
                    mention_cursor = local_position + len(surface)
                pronoun = (surface in _ACTOR_PRONOUNS or surface in _OBJECT_PRONOUNS
                           or surface in _UNSUPPORTED_PRONOUNS)
                if pronoun:
                    pronoun_count += 1
                    if surface in _UNSUPPORTED_PRONOUNS:
                        compatible_roles = set()
                    elif surface in _ACTOR_PRONOUNS and role == "agent":
                        compatible_roles = {"agent", "recipient"}
                    elif surface in _OBJECT_PRONOUNS and role == "patient":
                        compatible_roles = {"patient"}
                    else:
                        compatible_roles = set()
                    candidates = [item for item in history if item["role"] in compatible_roles]
                    by_entity = {}
                    for item in candidates:
                        by_entity.setdefault(item["entity_id"], item)
                    candidates = list(by_entity.values())
                    if len(candidates) == 1:
                        antecedent = candidates[0]
                        entity_id = antecedent["entity_id"]
                        node["surface_form"] = surface
                        node["value"] = antecedent["value"]
                        node["discourse_entity_id"] = entity_id
                        resolution = {
                            "status": "resolved", "surface_form": surface,
                            "referent": antecedent["value"], "entity_id": entity_id,
                            "antecedent_source_offset": antecedent["source_offset"],
                            "mention_source_offset": mention_offset,
                            "policy": "unique_role_compatible_antecedent",
                        }
                        graph_mentions.append(resolution)
                        mentions.append(resolution)
                        history.append({
                            "value": antecedent["value"], "role": role,
                            "entity_id": entity_id, "source_offset": mention_offset,
                        })
                        chains.setdefault(entity_id, {
                            "entity_id": entity_id, "canonical_value": antecedent["value"],
                            "mentions": [antecedent["source_offset"]],
                        })["mentions"].append(mention_offset)
                    else:
                        reason = ("unsupported_pronoun_form" if surface in _UNSUPPORTED_PRONOUNS else
                                  "no_compatible_antecedent" if not candidates else
                                  "multiple_compatible_antecedents")
                        resolution = {
                            "status": "unresolved", "surface_form": surface,
                            "reason": reason, "candidate_count": len(candidates),
                            "mention_source_offset": mention_offset,
                            "policy": "unique_role_compatible_antecedent",
                        }
                        graph_mentions.append(resolution)
                        mentions.append(resolution)
                        unresolved.append(resolution)
                    continue

                is_inherited_ellipsis = (
                    role == "agent" and graph.get("actor_resolution", {}).get("inferred", False)
                    and surface not in clause_text
                )
                if is_inherited_ellipsis:
                    prior = [item for item in history if item["value"] == surface]
                    prior_entities = {item["entity_id"] for item in prior}
                    if len(prior_entities) == 1:
                        entity_id = next(iter(prior_entities))
                        node["discourse_entity_id"] = entity_id
                        graph_mentions.append({"status": "inherited_ellipsis", "surface_form": None,
                                               "referent": surface, "entity_id": entity_id,
                                               "mention_source_offset": mention_offset})
                        chains.setdefault(entity_id, {
                            "entity_id": entity_id, "canonical_value": surface,
                            "mentions": [prior[0]["source_offset"]],
                        })["mentions"].append(mention_offset)
                        continue
                entity_id = f"entity:{surface}"
                node["surface_form"] = surface
                node["discourse_entity_id"] = entity_id
                history.append({
                    "value": surface, "role": role, "entity_id": entity_id,
                    "source_offset": mention_offset,
                })
                if entity_id in chains:
                    chains[entity_id]["mentions"].append(mention_offset)
                else:
                    chains[entity_id] = {
                        "entity_id": entity_id, "canonical_value": surface,
                        "mentions": [mention_offset],
                    }
                graph_mentions.append({
                    "status": "explicit", "surface_form": surface,
                    "referent": surface, "entity_id": entity_id,
                    "mention_source_offset": mention_offset,
                })
                mentions.append(graph_mentions[-1])
            graph["coreference"] = {
                "mentions": graph_mentions,
                "resolved_count": sum(x["status"] == "resolved" for x in graph_mentions),
                "unresolved_count": sum(x["status"] == "unresolved" for x in graph_mentions),
                "assurance": "conservative role-compatible discourse heuristic; not general coreference",
            }

    return {
        "status": ("no_anaphora" if pronoun_count == 0 else
                   "resolved" if not unresolved else
                   "partially_resolved" if any(x["status"] == "resolved" for x in mentions) else "unresolved"),
        "entity_chains": list(chains.values()),
        "mentions": mentions,
        "unresolved": unresolved,
        "policy": "singular 他/她 as agent -> unique prior agent/recipient; singular 它 as patient -> unique prior patient; no guessing",
        "limitations": [
            "Plural pronouns, zero anaphora beyond existing clause-local subject ellipsis, bridging, and cross-document reference are not resolved.",
            "Entity type and gender are not inferred; role compatibility is only a conservative heuristic.",
            "Repeated surface names are treated as the same discourse entity within this bounded pass.",
        ],
    }


def interpret_raw_chinese(text: str, language_model: dict[str, Any], *,
                          lexicon_model: dict[str, Any] | None = None) -> dict[str, Any]:
    """Interpret raw unsegmented Chinese text without mutating a world state."""
    normalized = _normalize(text)
    if not isinstance(language_model, dict) or language_model.get("schema_version") != 1:
        raise NaturalLanguageError("a trained induced Chinese language model is required")
    segments = _sentences(normalized)
    reports = []
    for item in segments:
        sentence = item["text"]
        act = _speech_act(sentence)
        try:
            parsed = interpret_with_induced_model(sentence, language_model)
        except InductionError as exc:
            raise NaturalLanguageError(str(exc)) from exc
        lexical = _lexical_segmentation(sentence, lexicon_model)
        clauses = []
        if parsed.get("status") == "conditional":
            # The learned parser exposes clause-local role lists; each clause is
            # independently framed so negation does not leak across conjunctions.
            cursor = 0
            previous_actor = None
            previous_clause_text = ""
            for clause in parsed.get("clauses", []):
                local_text = clause.get("text", "")
                position = sentence.find(local_text, cursor)
                if position < 0:
                    position = cursor
                cursor = position + len(local_text)
                actor_resolution = None
                if not clause.get("actor") and previous_actor and any(
                    marker in previous_clause_text for marker in ("而且", "并且", "并", "且")
                ):
                    actor_resolution = {"actor": previous_actor, "method": "coordinated_subject_ellipsis",
                                        "inferred": True, "antecedent_clause": previous_clause_text}
                frame = _event_graph(clause, local_text, item["start"] + position, act, actor_resolution)
                clauses.append({"text": local_text, "offset": item["start"] + position,
                                "negated": bool(clause.get("negated")), **frame})
                if clause.get("actor") and len(clause["actor"]) == 1:
                    previous_actor = clause["actor"][0]
                elif actor_resolution:
                    previous_actor = actor_resolution["actor"]
                else:
                    previous_actor = None
                previous_clause_text = local_text
        accepted = parsed.get("status") == "conditional" and clauses and all(
            clause["status"] == "interpreted" for clause in clauses
        )
        if act != "assertion_candidate":
            # Parse is retained as a semantic hypothesis, but never treated as
            # an asserted fact or executable instruction.
            sentence_status = "interpreted_non_assertion" if accepted else parsed.get("status", "unknown")
        else:
            sentence_status = "interpreted" if accepted else parsed.get("status", "unknown")
        reports.append({
            "text": sentence, "start": item["start"], "end": item["end"],
            "speech_act": act, "status": sentence_status,
            "semantic_clauses": clauses if accepted else [],
            "candidate_parse": None if accepted else {
                "status": parsed.get("status"),
                "candidate_spans": parsed.get("candidate_spans", []),
                "reason": parsed.get("reason"),
            },
            "lexical_segmentation": lexical,
            "parser_confidence": parsed.get("confidence"),
            "diagnostics": parsed.get("diagnostics"),
            "state_mutated": False,
        })
    discourse = _resolve_discourse_coreference(reports)
    interpreted = sum(x["status"] in {"interpreted", "interpreted_non_assertion"} for x in reports)
    if interpreted == len(reports):
        status = "interpreted"
    elif interpreted:
        status = "partially_interpreted"
    else:
        status = "unknown"
    return {
        "status": status, "normalized_text": normalized,
        "sentences": reports, "sentence_count": len(reports),
        "interpreted_sentence_count": interpreted,
        "speech_acts": [x["speech_act"] for x in reports],
        "discourse": discourse,
        "semantic_graphs": [clause["semantic_graph"] for report in reports
                            for clause in report["semantic_clauses"] if clause.get("status") == "interpreted"],
        "state_delta": [], "state_mutated": False,
        "limitations": [
            "The character-span parser is trained on annotated finite-domain examples; this is not open-domain language understanding.",
            "Raw Chinese word segmentation is optional and comes from a separate unsupervised lexicon model.",
            "Confidence is an uncalibrated sequence-margin abstention heuristic, not a probability.",
            "General coreference beyond the bounded singular-pronoun heuristic, nested syntax, modality, quantifier scope, temporal reasoning, and discourse relations are not solved.",
            "Question/request classification uses conservative surface cues and is not a full speech-act model.",
            "No world-state update or action execution is performed by language interpretation.",
        ],
        "assurance": "raw-text ingress with sentence boundaries, learned role hypotheses, clause-local polarity, conservative cross-sentence entity linking, explicit abstention, and non-mutating semantic graphs",
    }



def interpret_and_predict_raw_chinese(text: str, language_model: dict[str, Any],
                                      action_model: dict[str, Any], *,
                                      state: dict[str, Any] | None = None,
                                      lexicon_model: dict[str, Any] | None = None) -> dict[str, Any]:
    """End-to-end raw Chinese -> semantic graph -> learned action prediction.

    Predictions are proposals only. Questions, requests, and negated events are
    never fed to the positive-effect action model. Multiple events are evaluated
    independently against the same observed state; no hypothetical delta is
    silently applied between clauses.
    """
    from .induced_action_models import ActionInductionError, predict_action_from_roles
    current_state = {"facts": []} if state is None else state
    if not isinstance(current_state, dict) or not isinstance(current_state.get("facts"), list):
        raise NaturalLanguageError("state must be an object containing a facts list")
    if not isinstance(action_model, dict) or not isinstance(action_model.get("schemas"), dict):
        raise NaturalLanguageError("a trained induced action model is required")
    language = interpret_raw_chinese(text, language_model, lexicon_model=lexicon_model)
    predictions = []
    for sentence in language["sentences"]:
        for clause in sentence.get("semantic_clauses", []):
            graph = clause.get("semantic_graph", {})
            proposition = next((node for node in graph.get("nodes", [])
                                if node.get("type") == "proposition"), {})
            source = {"sentence": sentence["text"], "clause": clause.get("text", ""),
                      "speech_act": sentence["speech_act"],
                      "source_offset": graph.get("source_offset")}
            if not graph.get("asserted", False):
                predictions.append({**source, "status": "not_asserted",
                                    "reason": "questions and requests are semantic hypotheses, not asserted world facts",
                                    "proposed_delta": [], "state_mutated": False})
                continue
            if proposition.get("polarity") is False:
                predictions.append({**source, "status": "negated_event_not_supported",
                                    "reason": "the current action learner models positive effects only",
                                    "proposed_delta": [], "state_mutated": False})
                continue
            node_values = {node["id"]: node.get("value") for node in graph.get("nodes", [])}
            role_values = {edge.get("role"): node_values.get(edge.get("target"))
                           for edge in graph.get("edges", [])}
            roles = {"actor": role_values.get("agent"), "action": role_values.get("action"),
                     "object": role_values.get("patient")}
            try:
                prediction = predict_action_from_roles(roles, current_state, action_model)
            except ActionInductionError as exc:
                raise NaturalLanguageError(str(exc)) from exc
            predictions.append({**source, **prediction})
    proposed = [item["proposed_delta"] for item in predictions
                if item.get("status") == "conditional_prediction"]
    if not language["semantic_graphs"]:
        status = "unknown"
    elif predictions and all(item.get("status") == "conditional_prediction" for item in predictions):
        status = "conditional_predictions"
    elif predictions:
        status = "partially_grounded"
    else:
        status = "unknown"
    return {
        "status": status, "language_understanding": language,
        "event_predictions": predictions, "proposed_deltas": proposed,
        "state_before": {"facts": [dict(fact) for fact in current_state["facts"]]},
        "state_after": {"facts": [dict(fact) for fact in current_state["facts"]]},
        "state_delta": [], "state_mutated": False,
        "assurance": "Raw text is parsed before action prediction; proposals are grounded against the supplied state and learned action schemas but are never committed.",
        "limitations": [
            "The language parser is a bounded character-span model trained on finite annotated examples, not open-domain comprehension.",
            "Only asserted positive event propositions are passed to the current positive-effect action learner.",
            "Questions, requests, and negated events are retained but do not trigger positive world-state predictions.",
            "Events in one utterance are evaluated independently against the same observed state; causal sequencing and hypothetical state roll-forward are not implemented.",
            "Predicted effects remain conditional hypotheses and require independent observation or verification before state commitment."
        ]
    }
