"""Explicit registry of bounded capabilities exposed by the unified runtime.

Each adapter has a deliberately small, documented JSON input contract.  The
registry is not a plugin loader: handlers are statically imported and no user
code or dynamic imports are executed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

from .active_experiment import design_next_observation
from .experiment_cycle import start_cycle, ingest_round_observation
from .exploration_loop import design_experiment, submit_observation
from .modeler import model_text, model_candidates
from .active_exploration import identify_unknowns, rank_exploration_questions, find_discriminator
from .causal_grounding import learn_interventional_grounding
from .experiment_design import design_discriminating_observations
from .grammar_induction import induce_sequence_grammar
from .grounded_learning import learn_grounded_events, update_with_feedback
from .foundation_corpus import validate_records as validate_foundation_records, build_manifest as build_foundation_manifest
from .foundation_task_generation import generate_lesson_task_candidates
from .foundation_scenario_adapter import generate_scenario_task_candidates
from .foundation_skill_ledger import load_ledger
from .foundation_skill_runtime import execute_active_skill, payload_sha256
from .foundation_skill_synthesizer import synthesize_and_record_candidate, screen_rule_candidate_on_validation
from .foundation_oracles import run_foundation_oracle
from .language_provider import (LanguageRequest, OpenAICompatibleLanguageProvider,
                                get_configured_language_provider, invoke_language_provider)
from .language_understanding import understand_text
from .nlp_system import NLPSystem, InMemoryConversationStore, SQLiteConversationStore
from .nlp_memory_bridge import (record_nlp_candidate_from_path,
                               retrieve_nlp_memory_candidates_from_path)
from .nlp_task_pipeline import run_nlp_task_pipeline
from .task_model import prepare_task_model_candidate
from .task_candidate_compiler import compile_task_candidate_to_csp
from .capability_binding import prepare_capability_binding_candidate
from .capability_schemas import CAPABILITY_INPUT_SCHEMAS
from .expert_routing import propose_expert_routes
from .expert_orchestration import prepare_expert_orchestration, reconcile_expert_results

_NLP_RUNTIME_STORE = InMemoryConversationStore()
from .induction import induce_constant_delta_operator
from .model_misspecification import diagnose_and_expand
from .model_revision import revise_model_set
from .observation_update import ingest_and_reassess
from .question_generation import generate_relation_questions
from .relation_induction import induce_pairwise_relations
from .relation_reasoning import reason_affine_relations
from .relational_semantics import evaluate_relational_semantics
from .representation_reconstruction import reconstruct_representation
from .representation_validation import evaluate_representations
from .semantic_composition import evaluate_binary_connective
from .semantic_formation import evaluate_semantic_formation
from .semantic_operators import evaluate_semantic_operators
from .semantic_scope import evaluate_semantic_scope
from .semantic_structure_discovery import discover_unparenthesized_structure
from .structure_competition import compete_model_structures
from .structure_revision import revise_model_structure
from .transfer_diagnosis import diagnose_transfer
from .personal_income_tax import run_chinese_tax_case
from .language_core import train_language_core, interpret_language, evaluate_language_core
from .natural_language import interpret_raw_chinese, interpret_and_predict_raw_chinese
from .unsupervised_chinese import train_raw_chinese, segment_raw_chinese
from .induced_action_models import predict_action_from_roles
from .nested_structure import train_nested_structure_model, parse_nested_structure
from .annotation_audit import audit_annotation_dataset
from .structural_grammar import induce_repair_grammar, parse_with_induced_grammar, evaluate_structural_generalization
from .abstract_patterns import (induce_abstract_patterns, evaluate_abstract_patterns,
                               reconstruct_masked)
from .component_patterns import induce_component_patterns, evaluate_component_patterns


def _required(payload: dict[str, Any], key: str) -> Any:
    if key not in payload:
        raise ValueError(f"missing required input field: {key}")
    return payload[key]


def _active_design(p: dict[str, Any]) -> dict[str, Any]:
    data = _required(p, "dataset")
    variable = p.get("x_variable") or (data.get("variables") or [None])[0]
    return design_next_observation(data, variable, _required(p, "tolerance"),
                                   _required(p, "domain_min"), _required(p, "domain_max"),
                                   p.get("top_k", 5))


def _experiment_cycle(p: dict[str, Any]) -> dict[str, Any]:
    dataset = _required(p, "dataset")
    variable = p.get("x_variable") or (dataset.get("variables") or [None])[0]
    return start_cycle(dataset, x_variable=variable, tolerance=_required(p, "tolerance"),
                       domain_min=_required(p, "domain_min"), domain_max=_required(p, "domain_max"),
                       max_rounds=p.get("max_rounds", 5), top_k=p.get("top_k", 5),
                       output_unit=p.get("output_unit", "unspecified"))


def _experiment_observation(p: dict[str, Any]) -> dict[str, Any]:
    return ingest_round_observation(_required(p, "cycle"), _required(p, "observation"))


def _exploration_plan(p: dict[str, Any]) -> dict[str, Any]:
    return design_experiment(_required(p, "data"), _required(p, "experiment_id"))


def _exploration_observation(p: dict[str, Any]) -> dict[str, Any]:
    return submit_observation(_required(p, "plan"), _required(p, "observed_value"),
                             _required(p, "source"), _required(p, "ledger_path"),
                             p.get("observation_id"))


def _bounded_nl_model(p: dict[str, Any]) -> dict[str, Any]:
    return model_text(_required(p, "text"))


def _bounded_nl_candidates(p: dict[str, Any]) -> dict[str, Any]:
    return model_candidates(_required(p, "text"))


def _unknowns(p: dict[str, Any]) -> dict[str, Any]:
    return identify_unknowns(_required(p, "dataset"), p.get("candidate_forms"))


def _questions(p: dict[str, Any]) -> dict[str, Any]:
    return rank_exploration_questions(_required(p, "dataset"), p.get("questions"), p.get("weights"))


def _discriminator(p: dict[str, Any]) -> dict[str, Any]:
    return find_discriminator(_required(p, "dataset"))


def _experiment_design(p: dict[str, Any]) -> dict[str, Any]:
    return design_discriminating_observations(_required(p, "data"),
        points_per_variable=p.get("points_per_variable", 5), max_candidates=p.get("max_candidates", 1000))


def _grounded_update(p: dict[str, Any]) -> dict[str, Any]:
    return update_with_feedback(_required(p, "dataset"), _required(p, "feedback"))


def _misspecification(p: dict[str, Any]) -> dict[str, Any]:
    return diagnose_and_expand(_required(p, "dataset"), _required(p, "training"),
        _required(p, "holdout"), p.get("edit_deltas"), p.get("max_candidates", 1000))


def _model_revision(p: dict[str, Any]) -> dict[str, Any]:
    return revise_model_set(_required(p, "dataset"), _required(p, "observations"),
                            p.get("edit_steps"), p.get("max_candidates", 500))


def _observation_update(p: dict[str, Any]) -> dict[str, Any]:
    return ingest_and_reassess(_required(p, "design"), _required(p, "observations"),
                               **p.get("options", {}))


def _relation_reasoning(p: dict[str, Any]) -> dict[str, Any]:
    return reason_affine_relations(_required(p, "data"))


def _structure_competition(p: dict[str, Any]) -> dict[str, Any]:
    return compete_model_structures(_required(p, "dataset"), _required(p, "training"),
                                    _required(p, "holdout"), **p.get("options", {}))


def _structure_revision(p: dict[str, Any]) -> dict[str, Any]:
    return revise_model_structure(_required(p, "dataset"), _required(p, "observations"),
                                  **p.get("options", {}))


def _representation_reconstruction(p: dict[str, Any]) -> dict[str, Any]:
    return reconstruct_representation(_required(p, "dataset"), **p.get("options", {}))


def _representation_validation(p: dict[str, Any]) -> dict[str, Any]:
    return evaluate_representations(_required(p, "dataset"), **p.get("options", {}))


def _personal_income_tax(p: dict[str, Any]) -> dict[str, Any]:
    return run_chinese_tax_case(_required(p, "text"), tax_year=p.get("tax_year", 2026),
                                bonus_mode=p.get("bonus_mode", "compare"))


def _language_core_train(p: dict[str, Any]) -> dict[str, Any]:
    return evaluate_language_core(_required(p, "corpus"))


def _raw_chinese_train(p: dict[str, Any]) -> dict[str, Any]:
    return train_raw_chinese(_required(p, "corpus"), min_frequency=p.get("min_frequency", 2),
                             max_word_length=p.get("max_word_length", 5))


def _raw_chinese_segment(p: dict[str, Any]) -> dict[str, Any]:
    return segment_raw_chinese(_required(p, "text"), _required(p, "model"))


def _raw_chinese_learn_and_segment(p: dict[str, Any]) -> dict[str, Any]:
    model = train_raw_chinese(_required(p, "corpus"), min_frequency=p.get("min_frequency", 2),
                              max_word_length=p.get("max_word_length", 5))
    return {"status": "completed" if model["status"] == "learned" else model["status"],
            "model": model, "segmentation": segment_raw_chinese(_required(p, "text"), model)}


def _language_core_interpret(p: dict[str, Any]) -> dict[str, Any]:
    return interpret_language(_required(p, "model"), _required(p, "utterance"),
                              mode=p.get("mode", "event"),
                              left_truth=p.get("left_truth"), right_truth=p.get("right_truth"))


def _raw_chinese_natural_language_ingress(p: dict[str, Any]) -> dict[str, Any]:
    report = interpret_raw_chinese(_required(p, "text"), _required(p, "language_model"),
                                   lexicon_model=p.get("lexicon_model"))
    # A safe abstention is a successful execution of the ingress, not a
    # successful semantic claim. Keep those statuses separate for the ledger.
    return {"status": "succeeded", "interpretation_status": report["status"],
            "interpretation": report, "state_mutated": False,
            "epistemic_status": "semantic_hypothesis_not_fact"}


# name -> (handler, owning source module, concise input contract, capability family)
def _zh_world_state(p: dict[str, Any]) -> dict[str, Any]:
    return interpret_and_predict_raw_chinese(
        _required(p, "text"), _required(p, "language_model"), _required(p, "action_model"),
        state=p.get("state", {"facts": []}), lexicon_model=p.get("lexicon_model"))


def _nested_structure_train(p: dict[str, Any]) -> dict[str, Any]:
    return train_nested_structure_model(_required(p, "dataset"), epochs=p.get("epochs", 12),
                                        max_span_length=p.get("max_span_length", 16))


def _nested_structure_parse(p: dict[str, Any]) -> dict[str, Any]:
    return parse_nested_structure(_required(p, "text"), _required(p, "model"))

def _annotation_audit(p: dict[str, Any]) -> dict[str, Any]:
    return audit_annotation_dataset(_required(p, "dataset"))


def _structural_grammar_induction(p: dict[str, Any]) -> dict[str, Any]:
    dataset = _required(p, "dataset")
    model = induce_repair_grammar(dataset, max_rules=p.get("max_rules", 256),
                                  min_frequency=p.get("min_frequency", 2))
    report = evaluate_structural_generalization(dataset, model) if dataset.get("holdout") else None
    return {"status": "induced", "model": model, "evaluation": report}


def _foundation_skill_execute(p: dict[str, Any]) -> dict[str, Any]:
    ledger_path = _required(p, "ledger_path")
    if not isinstance(ledger_path, str) or not ledger_path.strip():
        raise ValueError("ledger_path must be a non-empty path string")
    payload = _required(p, "payload")
    anchor_path = p.get("anchor_path")
    anchor_key_env = p.get("anchor_key_env")
    require_anchor = p.get("require_external_anchor", False)
    if not isinstance(require_anchor, bool):
        raise ValueError("require_external_anchor must be boolean")
    if bool(anchor_path) != bool(anchor_key_env):
        raise ValueError("anchor_path and anchor_key_env must be supplied together")
    anchor = None
    anchor_key = None
    if anchor_path:
        if not isinstance(anchor_path, str) or not isinstance(anchor_key_env, str):
            raise ValueError("anchor_path and anchor_key_env must be non-empty strings")
        anchor = json.loads(Path(anchor_path).read_text(encoding="utf-8"))
        anchor_key = os.environ.get(anchor_key_env)
        if not anchor_key:
            raise ValueError(f"external anchor key environment variable is unavailable: {anchor_key_env}")
        require_anchor = True
    ledger = load_ledger(ledger_path, anchor=anchor, anchor_key=anchor_key,
                         require_anchor=require_anchor)
    result = execute_active_skill(ledger, _required(p, "skill_id"), payload)
    result["input_sha256"] = payload_sha256(payload)
    result["state_mutated"] = False
    result["external_anchor_verified"] = bool(anchor is not None)
    result["claim_scope"] = ("Executed one hash-verified promoted declarative skill; external HMAC custody anchor verified."
        if anchor is not None else
        "Executed one locally loaded, hash-verified promoted declarative skill without an external custody anchor; no external identity, authorization, or business-state verification is implied.")
    return result

def _language_request(p: dict[str, Any]) -> LanguageRequest:
    return LanguageRequest(
        request_id=_required(p, "request_id"), text=_required(p, "text"),
        context=p.get("context", {}), temperature=p.get("temperature", 0.0),
        max_tokens=p.get("max_tokens", 1024),
        prompt_version=p.get("prompt_version", "adgi-intent-draft-v1"))


def _configured_language_provider():
    provider = get_configured_language_provider()
    return provider if provider is not None else OpenAICompatibleLanguageProvider.from_environment()


def _language_provider_intent_draft(p: dict[str, Any]) -> dict[str, Any]:
    request = _language_request(p)
    result = invoke_language_provider(_configured_language_provider(), request)
    result["dispatch_authority"] = "none"
    result["state_mutated"] = False
    result["claim_scope"] = (
        "Provider output is an untrusted intent draft only; capability resolution, "
        "input validation, permissions, policy and user confirmation remain ADGI Runtime duties.")
    return result

def _language_understand(p: dict[str, Any]) -> dict[str, Any]:
    result = understand_text(_configured_language_provider(), _language_request(p))
    result["claim_scope"] = (
        "Semantic graph is a model-generated candidate interpretation only; it is not "
        "verified world truth and has no capability-dispatch authority.")
    return result

def _nlp_system_process(p: dict[str, Any]) -> dict[str, Any]:
    conversation_db_path = p.get("conversation_db_path") or os.environ.get("ADGI_CONVERSATION_DB_PATH")
    conversation_store = (
        SQLiteConversationStore(conversation_db_path)
        if conversation_db_path else _NLP_RUNTIME_STORE
    )
    system = NLPSystem.from_environment(store=conversation_store)
    raw_text = _required(p, "text")
    result = system.process(
        _required(p, "conversation_id"),
        raw_text,
        request_id=p.get("request_id"),
        expected_version=p.get("expected_version"),
    )
    result["runtime_store_scope"] = (
        "durable_sqlite" if conversation_db_path else "process_lifetime_in_memory")
    # Persistence is opt-in and explicit: only a drafted semantic candidate with
    # actual provider audit metadata may enter the existing cognitive ledger.
    cognitive_path = p.get("cognitive_state_path")
    candidate_scope = p.get("scope")
    if candidate_scope is not None and not isinstance(candidate_scope, dict):
        raise ValueError("scope must be an object")
    if cognitive_path and result.get("semantic_frame") is not None:
        audit = result.get("audit") or {}
        provider = audit.get("provider")
        model = audit.get("model")
        if not provider or not model:
            result["memory_record"] = {
                "status": "not_recorded",
                "reason": "provider_audit_metadata_unavailable",
            }
        else:
            result["memory_record"] = record_nlp_candidate_from_path(
                cognitive_path,
                conversation_id=result["conversation_id"],
                turn_id=result["turn_id"],
                interpretation_id=result["interpretation_id"],
                raw_text=raw_text,
                semantic_frame=result["semantic_frame"],
                provider=provider,
                model=model,
                prompt_version=system.config.prompt_version,
                scope=candidate_scope,
            )
    else:
        result["memory_record"] = {
            "status": "not_configured" if not cognitive_path else "no_semantic_candidate",
        }
    return result


def _nlp_candidate_record(p: dict[str, Any]) -> dict[str, Any]:
    """Record an NLP interpretation in the existing CognitiveStateStore as a candidate only."""
    scope = p.get("scope")
    if scope is not None and not isinstance(scope, dict):
        raise ValueError("scope must be an object")
    result = record_nlp_candidate_from_path(
        _required(p, "cognitive_state_path"),
        conversation_id=_required(p, "conversation_id"),
        turn_id=_required(p, "turn_id"),
        interpretation_id=_required(p, "interpretation_id"),
        raw_text=_required(p, "raw_text"),
        semantic_frame=_required(p, "semantic_frame"),
        provider=_required(p, "provider"),
        model=_required(p, "model"),
        prompt_version=_required(p, "prompt_version"),
        scope=scope,
    )
    result["memory_store"] = "existing_cognitive_state_store"
    result["dispatch_authority"] = "none"
    return result


def _nlp_memory_retrieve(p: dict[str, Any]) -> dict[str, Any]:
    """Retrieve evidence-backed reusable knowledge; lexical matching is not semantic search."""
    scope = p.get("target_scope")
    if scope is not None and not isinstance(scope, dict):
        raise ValueError("target_scope must be an object")
    result = retrieve_nlp_memory_candidates_from_path(
        _required(p, "cognitive_state_path"),
        query=_required(p, "query"),
        target_scope=scope,
        limit=p.get("limit", 10),
    )
    result["memory_store"] = "existing_cognitive_state_store"
    result["dispatch_authority"] = "none"
    return result


def _nlp_task_pipeline(p: dict[str, Any]) -> dict[str, Any]:
    """Run bounded retrieval-to-verified-plan pipeline; never dispatch external tools."""
    return run_nlp_task_pipeline(p)

def _prepare_task_candidate_from_payload(p: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Load the exact latest user turn and keep runtime metadata outside its digest."""
    conversation_db_path = p.get("conversation_db_path") or os.environ.get("ADGI_CONVERSATION_DB_PATH")
    store = SQLiteConversationStore(conversation_db_path) if conversation_db_path else _NLP_RUNTIME_STORE
    result = prepare_task_model_candidate(
        store,
        conversation_id=_required(p, "conversation_id"),
        turn_id=_required(p, "turn_id"),
        interpretation_id=_required(p, "interpretation_id"),
    )
    scope = "durable_sqlite" if conversation_db_path else "process_lifetime_in_memory"
    return result, scope


def _nlp_task_model_candidate(p: dict[str, Any]) -> dict[str, Any]:
    """Bind a semantic interpretation to its exact stored user turn; no dispatch."""
    candidate, scope = _prepare_task_candidate_from_payload(p)
    # Scope is runtime envelope metadata. If exposed on this legacy candidate
    # response, include it in a freshly computed envelope digest rather than
    # silently invalidating the digest produced by task_model.
    candidate["conversation_store_scope"] = scope
    payload = {key: value for key, value in candidate.items() if key != "candidate_digest"}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    candidate["candidate_digest"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return candidate


def _normalize_trusted_domain_contract(contract: Any) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Validate caller-authored variable semantics and extract finite domains.

    This validates contract shape and provenance declarations only. It cannot
    authenticate the caller's authority or prove that meanings/units match reality.
    """
    if not isinstance(contract, dict) or set(contract) != {"schema", "contract_id", "version", "variables"}:
        raise ValueError("trusted_domain_contract must contain exactly schema, contract_id, version, variables")
    if contract.get("schema") != "adgi-trusted-domain-contract-v1":
        raise ValueError("unsupported trusted_domain_contract schema")
    for key in ("contract_id", "version"):
        if not isinstance(contract.get(key), str) or not contract[key].strip():
            raise ValueError(f"trusted_domain_contract.{key} must be a non-empty string")
    variables = contract.get("variables")
    if not isinstance(variables, dict) or not variables:
        raise ValueError("trusted_domain_contract.variables must be a non-empty object")
    domains: dict[str, list[Any]] = {}
    normalized_variables: dict[str, dict[str, Any]] = {}
    for name, spec in variables.items():
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("trusted contract variable names must be non-empty, trimmed strings")
        if not isinstance(spec, dict) or set(spec) != {"meaning", "unit", "source", "domain"}:
            raise ValueError(f"trusted contract variable {name!r} must contain meaning, unit, source, domain")
        for field in ("meaning", "unit", "source"):
            if not isinstance(spec.get(field), str) or not spec[field].strip():
                raise ValueError(f"trusted contract variable {name!r} requires non-empty {field}")
        if spec["unit"].strip().lower() in {"unknown", "unspecified", "tbd"}:
            raise ValueError(f"trusted contract variable {name!r} must declare an explicit unit or 'unitless'")
        if not isinstance(spec.get("domain"), list) or not spec["domain"]:
            raise ValueError(f"trusted contract variable {name!r} requires a non-empty finite domain")
        domains[name] = list(spec["domain"])
        normalized_variables[name] = {
            "meaning": spec["meaning"].strip(),
            "unit": spec["unit"].strip(),
            "source": spec["source"].strip(),
            "domain": list(spec["domain"]),
        }
    # Hash the normalized contract that is actually returned to downstream
    # consumers. Keeping domains inside the hashed envelope makes the digest
    # independently reproducible and prevents a metadata/domain split-brain.
    normalized_contract = {
        "schema": contract["schema"],
        "contract_id": contract["contract_id"].strip(),
        "version": contract["version"].strip(),
        "variables": normalized_variables,
    }
    canonical = json.dumps(normalized_contract, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    contract_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return domains, {
        **normalized_contract,
        "digest": contract_digest,
        "semantic_status": "caller_asserted_not_independently_verified",
    }


def _nlp_task_candidate_csp_proposal_v2(p: dict[str, Any]) -> dict[str, Any]:
    """Compile against an explicitly versioned caller-authored semantic domain contract."""
    candidate, store_scope = _prepare_task_candidate_from_payload(p)
    domains, contract_meta = _normalize_trusted_domain_contract(
        _required(p, "trusted_domain_contract"))
    proposal = compile_task_candidate_to_csp(
        candidate,
        problem_id=_required(p, "problem_id"),
        trusted_domains=domains,
        max_assignments=p.get("max_assignments", 1_000_000),
    )
    proposal["conversation_store_scope"] = store_scope
    proposal["trusted_contract"] = {
        "problem_id": p["problem_id"],
        **contract_meta,
    }
    return proposal


def _nlp_task_candidate_csp_proposal(p: dict[str, Any]) -> dict[str, Any]:
    """Compile the latest persisted user-turn candidate against caller-trusted domains.

    This is a review-only semantic consumer. Trusted domains and problem identity
    are supplied by the caller; model text cannot create either.
    """
    candidate, store_scope = _prepare_task_candidate_from_payload(p)
    proposal = compile_task_candidate_to_csp(
        candidate,
        problem_id=_required(p, "problem_id"),
        trusted_domains=_required(p, "trusted_domains"),
        max_assignments=p.get("max_assignments", 1_000_000),
    )
    proposal["conversation_store_scope"] = store_scope
    proposal["trusted_contract"] = {
        "problem_id": p["problem_id"],
        "schema": "adgi-csp-trusted-domain-contract-v1",
        "caller_supplied": True,
    }
    return proposal


def _nlp_expert_route_proposal(p: dict[str, Any]) -> dict[str, Any]:
    """Propose domain experts from a caller-supplied, provenance-bound candidate."""
    return propose_expert_routes(_required(p, "task_candidate"))


def _nlp_expert_orchestration_plan(p: dict[str, Any]) -> dict[str, Any]:
    """Validate a bounded expert DAG and return a proposal-only execution schedule."""
    return prepare_expert_orchestration(
        _required(p, "task_candidate"),
        _required(p, "routing_proposal"),
        _required(p, "work_items"),
    )


def _nlp_expert_result_reconciliation(p: dict[str, Any]) -> dict[str, Any]:
    """Validate expert result provenance and expose conflicts without auto-resolution."""
    return reconcile_expert_results(
        _required(p, "orchestration_plan"),
        _required(p, "results"),
    )


def _nlp_task_expert_route_proposal(p: dict[str, Any]) -> dict[str, Any]:
    """Build the task candidate from stored conversation, then propose experts.

    Clarification-incomplete candidates are returned as blocked; they are never
    routed using an unresolved interpretation.
    """
    candidate, store_scope = _prepare_task_candidate_from_payload(p)
    if candidate.get("review_status") != "awaiting_user_confirmation":
        return {
            "schema": "adgi-task-expert-routing-result-v1",
            "routing_status": "task_clarification_required",
            "task_candidate": candidate,
            "conversation_store_scope": store_scope,
            "proposals": [],
            "selected_expert_id": None,
            "human_review_required": True,
            "executable": False,
            "capability_id": None,
            "user_confirmed": False,
            "dispatch_authority": "none",
            "world_state_mutated": False,
        }
    route = propose_expert_routes(candidate)
    return {
        "schema": "adgi-task-expert-routing-result-v1",
        "routing_status": route["routing_status"],
        "task_candidate": candidate,
        "conversation_store_scope": store_scope,
        "routing_proposal": route,
        "proposals": route["proposals"],
        "selected_expert_id": route["selected_expert_id"],
        "human_review_required": True,
        "executable": False,
        "capability_id": None,
        "user_confirmed": False,
        "dispatch_authority": "none",
        "world_state_mutated": False,
    }


def _nlp_capability_binding_candidate(p: dict[str, Any]) -> dict[str, Any]:
    """Create a review-only binding against the static registry; never dispatch."""
    result = prepare_capability_binding_candidate(
        _required(p, "task_candidate"),
        capability_id=_required(p, "capability_id"),
        arguments=_required(p, "arguments"),
        capability_schemas=CAPABILITY_INPUT_SCHEMAS,
    )
    result["registry_source"] = "static_capability_registry"
    return result


def _foundation_skill_synthesize(p: dict[str, Any]) -> dict[str, Any]:
    ledger_path = _required(p, "ledger_path")
    if not isinstance(ledger_path, str) or not ledger_path.strip():
        raise ValueError("ledger_path must be a non-empty path string")
    ledger = load_ledger(ledger_path)
    report = synthesize_and_record_candidate(
        ledger, _required(p, "source_examples"),
        skill_id=_required(p, "skill_id"), task_family=_required(p, "task_family"),
        description=_required(p, "description"), dataset_id=_required(p, "dataset_id"),
        dataset_version=_required(p, "dataset_version"), code_version=_required(p, "code_version"),
        dependency_version=_required(p, "dependency_version"),
        validator_version=_required(p, "validator_version"),
        generator_id=_required(p, "generator_id"))
    if report.get("ledger_candidate"):
        from .foundation_skill_ledger import save_ledger
        save_ledger(ledger_path, ledger)
    return report


def _foundation_skill_screen_validation(p: dict[str, Any]) -> dict[str, Any]:
    return screen_rule_candidate_on_validation(_required(p, "skill"),
                                         _required(p, "validation_records"),
                                         validation_run_id=_required(p, "validation_run_id"))

def _foundation_oracle(p: dict[str, Any]) -> dict[str, Any]:
    return run_foundation_oracle(_required(p, "kind"), _required(p, "case"),
                                 max_vm_steps=p.get("max_vm_steps", 100_000),
                                 max_rows=p.get("max_rows", 1_000))


CAPABILITIES: dict[str, tuple[Callable[[dict[str, Any]], dict[str, Any]], str, str, str]] = {
    "bounded_counter_problem_modeling": ( _bounded_nl_model, "modeler", "text", "language_to_problem"),
    "bounded_counter_problem_candidates": (_bounded_nl_candidates, "modeler", "text", "language_to_problem"),
    "closed_loop_experiment_start": (_experiment_cycle, "experiment_cycle", "dataset,tolerance,domain_min,domain_max[,x_variable,max_rounds,top_k,output_unit]", "experimentation"),
    "closed_loop_experiment_observation": (_experiment_observation, "experiment_cycle", "cycle,observation", "experimentation"),
    "finite_domain_exploration_design": (_exploration_plan, "exploration_loop", "data,experiment_id", "experimentation"),
    "finite_domain_exploration_observation": (_exploration_observation, "exploration_loop", "plan,observed_value,source,ledger_path[,observation_id]", "experimentation"),
    "active_observation_design": (_active_design, "active_experiment", "dataset,tolerance,domain_min,domain_max[,x_variable,top_k]", "experimentation"),
    "unknown_identification": (_unknowns, "active_exploration", "dataset[,candidate_forms]", "experimentation"),
    "exploration_question_ranking": (_questions, "active_exploration", "dataset[,questions,weights]", "experimentation"),
    "model_discriminator": (_discriminator, "active_exploration", "dataset", "experimentation"),
    "discriminating_experiment_design": (_experiment_design, "experiment_design", "data[,points_per_variable,max_candidates]", "experimentation"),
    "causal_intervention_grounding": (lambda p: learn_interventional_grounding(_required(p, "dataset")), "causal_grounding", "dataset", "grounding"),
    "sequence_grammar_induction": (lambda p: induce_sequence_grammar(_required(p, "dataset")), "grammar_induction", "dataset", "language"),
    "grounded_event_learning": (lambda p: learn_grounded_events(_required(p, "dataset")), "grounded_learning", "dataset", "grounding"),
    "grounded_event_update": (_grounded_update, "grounded_learning", "dataset,feedback", "grounding"),
    "constant_delta_operator_induction": (lambda p: induce_constant_delta_operator(_required(p, "dataset")), "induction", "dataset", "discovery"),
    "model_misspecification_diagnosis": (_misspecification, "model_misspecification", "dataset,training,holdout[,max_joint_edits,max_candidates]", "model_revision"),
    "model_set_revision": (_model_revision, "model_revision", "dataset,observations,models", "model_revision"),
    "observation_assimilation": (_observation_update, "observation_update", "design,observations[,options]", "experimentation"),
    "relation_question_generation": (lambda p: generate_relation_questions(_required(p, "data")), "question_generation", "data", "reasoning"),
    "pairwise_relation_induction": (lambda p: induce_pairwise_relations(_required(p, "dataset"), p.get("coefficient_bound", 2)), "relation_induction", "dataset[,coefficient_bound]", "discovery"),
    "affine_relation_reasoning": (_relation_reasoning, "relation_reasoning", "data", "reasoning"),
    "relational_semantic_evaluation": (lambda p: evaluate_relational_semantics(_required(p, "dataset")), "relational_semantics", "dataset", "language"),
    "lexical_semantic_formation": (lambda p: evaluate_semantic_formation(_required(p, "dataset")), "semantic_formation", "dataset", "language"),
    "semantic_operator_evaluation": (lambda p: evaluate_semantic_operators(_required(p, "dataset")), "semantic_operators", "dataset", "language"),
    "semantic_composition_evaluation": (lambda p: evaluate_binary_connective(_required(p, "dataset")), "semantic_composition", "dataset", "language"),
    "semantic_scope_evaluation": (lambda p: evaluate_semantic_scope(_required(p, "dataset")), "semantic_scope", "dataset", "language"),
    "unparenthesized_structure_discovery": (lambda p: discover_unparenthesized_structure(_required(p, "dataset")), "semantic_structure_discovery", "dataset", "language"),
    "model_structure_competition": (_structure_competition, "structure_competition", "dataset,training,holdout[,options]", "model_revision"),
    "model_structure_revision": (_structure_revision, "structure_revision", "dataset,observations[,options]", "model_revision"),
    "representation_reconstruction": (_representation_reconstruction, "representation_reconstruction", "dataset[,options]", "representation"),
    "representation_holdout_validation": (_representation_validation, "representation_validation", "dataset[,options]", "representation"),
    "context_transfer_diagnosis": (lambda p: diagnose_transfer(_required(p, "data"), p.get("max_added_features", 2)), "transfer_diagnosis", "data[,max_added_features]", "transfer"),
    "chinese_personal_income_tax_annual_settlement": (_personal_income_tax, "personal_income_tax", "text,tax_year[,bonus_mode]", "business_calculation"),
    "chinese_sentence_to_world_state": (_zh_world_state, "natural_language+induced_action_models", "raw_text,language_model,action_model[,state{facts},lexicon_model]", "language_grounding"),
    "unsupervised_chinese_lexicon_learning": (_raw_chinese_train, "unsupervised_chinese", "corpus{sentences}[,min_frequency,max_word_length]", "language_learning"),
    "unsupervised_chinese_learning_and_segmentation": (_raw_chinese_learn_and_segment, "unsupervised_chinese", "corpus{sentences},text[,min_frequency,max_word_length]", "language_learning"),
    "unsupervised_chinese_text_segmentation": (_raw_chinese_segment, "unsupervised_chinese", "model,text", "language_learning"),
    "raw_chinese_natural_language_ingress": (_raw_chinese_natural_language_ingress, "natural_language", "text,language_model[,lexicon_model]", "language"),
    "compositional_language_core_training": (_language_core_train, "language_core", "corpus{lexical,relational,negation,connective}", "language"),
    "compositional_language_core_interpretation": (_language_core_interpret, "language_core", "model,utterance[,mode,left_truth,right_truth]", "language"),
    "nested_language_structure_training": (_nested_structure_train, "nested_structure", "dataset{training,holdout}[,epochs,max_span_length]", "language_learning"),
    "nested_language_structure_parsing": (_nested_structure_parse, "nested_structure", "text,model", "language"),
    "annotation_dataset_audit": (_annotation_audit, "annotation_audit", "dataset{training,holdout[,validation,fixed_oov_ids]}", "data_quality"),
    "unsupervised_repeated_subsequence_structural_discovery": (_structural_grammar_induction, "structural_grammar", "dataset{training:[{id,tokens}],holdout:[{id,tokens,gold_spans}]}[,max_rules,min_frequency]", "structural_learning"),
    "unsupervised_variable_slot_abstraction": (lambda p: {"model": (m := induce_abstract_patterns(_required(p, "dataset"), min_support=p.get("min_support", 3), max_window=p.get("max_window", 8), max_slots=p.get("max_slots", 2), min_fixed=p.get("min_fixed", 2))), "evaluation": evaluate_abstract_patterns(p["dataset"], m) if p["dataset"].get("holdout") else None}, "abstract_patterns", "dataset{training:[{id,tokens}],holdout:[{id,tokens,gold_spans}]}[,min_support,max_window,max_slots,min_fixed]", "structural_learning"),
    "masked_token_reconstruction": (lambda p: {"reconstruction": reconstruct_masked(
        _required(p, "dataset"), p.get("model") or induce_abstract_patterns(
            _required(p, "dataset"), min_support=p.get("min_support", 2),
            max_slots=p.get("max_slots", 3), min_fixed=p.get("min_fixed", 2)),
        training_rows=p.get("training_rows", False))}, "abstract_patterns", "dataset{training,holdout}[,model,min_support,max_slots,min_fixed,training_rows]", "structural_learning"),
    "component_slot_pattern_induction": (lambda p: {"model": (m := induce_component_patterns(
        _required(p, "dataset"), min_support=p.get("min_support", 2),
        max_slot_width=p.get("max_slot_width", 3), max_slots=p.get("max_slots", 3),
        min_fixed=p.get("min_fixed", 2), max_window=p.get("max_window", 10))),
        "evaluation": evaluate_component_patterns(p["dataset"], m) if p["dataset"].get("holdout") else None},
        "component_patterns", "dataset{training:[{id,tokens}],holdout:[{id,tokens,gold_spans}]}[,min_support,max_slot_width,max_slots,min_fixed,max_window]", "structural_learning"),
    "cross_generator_transfer": (lambda p: {"ledger": _transfer_ledger(
        (p.get("model") and p["model"]) or induce_abstract_patterns(
            _required(p, "source"), min_support=p.get("min_support", 5),
            max_slots=p.get("max_slots", 4), min_fixed=p.get("min_fixed", 2),
            max_window=p.get("max_window", 9)),
        _required(p, "targets"))["rows"]},
        "transfer", "source{training,holdout}[,targets{name:dataset}][,min_support,max_slots,min_fixed,max_window]", "structural_evaluation"),
    "bounded_recursive_parsing": (lambda p: {"grammar": (g := _induce_recursive_grammar(
        _required(p, "dataset"), min_support=p.get("min_support", 2), max_window=3)),
        "evaluation": _evaluate_recursive(p["dataset"], g, max_depth=p.get("max_depth", 4),
                                          strategy=p.get("strategy", "right")) if p["dataset"].get("holdout") else None},
        "recursive_patterns", "dataset{training,holdout:[{id,tokens,gold_brackets,gold_depth}]}[,max_depth,strategy]", "structural_learning"),
    "frame_alignment_from_fillers": (lambda p: {"alignment": [
        {"id": row.get("id"),
         "slot_positions": (lambda m: m["slot_positions"] if m else None)(
             _frame_alignment(row["tokens"], p.get("model") or induce_abstract_patterns(
                 _required(p, "dataset"), min_support=5, max_slots=4, min_fixed=2,
                 max_window=10))[0]),
         "ambiguous_candidates": _frame_alignment(row["tokens"], p.get("model") or
                                                  induce_abstract_patterns(
                                                      _required(p, "dataset"),
                                                      min_support=5, max_slots=4,
                                                      min_fixed=2, max_window=10))[1]}
        for row in _required(p, "rows")],
        "note": ("a row is aligned only when one frame's slot distributions beat the runner-up "
                 "by the margin; otherwise it is refused")},
        "lexical_classes", "dataset,rows", "structure_transfer"),
    "frame_key_selection": (lambda p: _select_frame_key(
        _required(p, "dataset"),
        _required(p, "dev_rows") if "dev_rows" in p else _required(p, "dataset")["holdout_seen_frame"],
        word_ordinal=p.get("word_ordinal", 2),
        target_ordinal=p.get("target_ordinal", 3),
        candidates=tuple(p.get("candidates", ("literal", "layout", "width", "gaps", "shape")))),
        "frame_selection", "dataset,dev_rows[,word_ordinal,target_ordinal,candidates]", "structure_transfer"),
    "frame_shift_class_transfer": (lambda p: {
        "classes": _induce_joint_fill_classes(
            p.get("model") or induce_abstract_patterns(_required(p, "dataset"),
                                                       min_support=p.get("min_support", 5),
                                                       max_slots=p.get("max_slots", 4),
                                                       min_fixed=p.get("min_fixed", 2),
                                                       max_window=p.get("max_window", 10)),
            word_ordinal=p.get("word_ordinal", 2),
            dims=tuple(p.get("dims", ("frame", "anchor"))),
            frame_key=p.get("frame_key", "layout")),
        "transfer": _frame_shift_transfer(
            _required(p, "rows"),
            p.get("model") or induce_abstract_patterns(_required(p, "dataset"),
                                                       min_support=p.get("min_support", 5),
                                                       max_slots=p.get("max_slots", 4),
                                                       min_fixed=p.get("min_fixed", 2),
                                                       max_window=p.get("max_window", 10)),
            word_ordinal=p.get("word_ordinal", 2),
            target_ordinal=p.get("target_ordinal", 3),
            frame_key=p.get("frame_key", "layout")),
    }, "lexical_classes", "dataset,rows,word_ordinal,target_ordinal[,frame_key]", "structure_transfer"),
    "interaction_filler_class_transfer": (lambda p: {
        "classes": _induce_joint_fill_classes(
            p.get("model") or induce_abstract_patterns(_required(p, "dataset"),
                                                       min_support=p.get("min_support", 5),
                                                       max_slots=p.get("max_slots", 4),
                                                       min_fixed=p.get("min_fixed", 2),
                                                       max_window=p.get("max_window", 10)),
            word_ordinal=p.get("word_ordinal", 2),
            dims=tuple(p.get("dims", ("frame", "anchor")))),
        "transfer": _evaluate_joint_transfer(
            _required(p, "dataset").get("holdout") or [],
            p.get("model") or induce_abstract_patterns(_required(p, "dataset"),
                                                       min_support=p.get("min_support", 5),
                                                       max_slots=p.get("max_slots", 4),
                                                       min_fixed=p.get("min_fixed", 2),
                                                       max_window=p.get("max_window", 10)),
            word_ordinal=p.get("word_ordinal", 2),
            target_ordinal=p.get("target_ordinal", 3),
            dims=tuple(p.get("dims", ("frame", "anchor")))),
    }, "lexical_classes", "dataset,word_ordinal,target_ordinal[,dims]", "structure_transfer"),
    "learned_filler_class_transfer": (lambda p: {"classes": (c := _induce_fill_classes(
        (p.get("model") or induce_abstract_patterns(_required(p, "dataset"),
                                                    min_support=p.get("min_support", 5),
                                                    max_slots=p.get("max_slots", 4),
                                                    min_fixed=2, max_window=9)),
        purity=p.get("purity", 0.8))),
        "transfer": _evaluate_novel_word_transfer(p["dataset"]["holdout"], p.get("model") or
                                                  induce_abstract_patterns(p["dataset"], min_support=5,
                                                                           max_slots=4, min_fixed=2,
                                                                           max_window=9),
                                                  slot=p.get("slot", 1), anchor=p.get("anchor", 2))},
        "lexical_classes", "dataset{training,holdout}[,slot,anchor,purity,min_support,max_slots]", "structural_learning"),
    "acs02_protocol": (lambda p: _acs02_report(p), "acs", "seeds,delta[,budget,correction]", "selection_protocol"),
    "acs03_mechanism": (lambda p: _acs03_report(p), "acs", "[seeds,delta,feasible_n]", "selection_protocol"),
    "acs04_separation": (lambda p: _acs04_report(p), "acs", "[seeds]", "selection_protocol"),
    "acs05_raw_entry": (lambda p: _acs05_report(p), "acs", "[seeds]", "selection_protocol"),
    "acs06_identity_provenance": (lambda p: _acs06_report(p), "acs", "[]",
                                  "identity_provenance"),
    "alpha83_autonomous_discovery": (lambda p: _alpha83_report(p), "acs", "[]",
                                     "autonomous_discovery"),
    "foundation_corpus_validate": (lambda p: validate_foundation_records(_required(p, "records"),
        near_duplicate_threshold=p.get("near_duplicate_threshold", 0.92)), "foundation_corpus",
        "records[,near_duplicate_threshold]", "foundation_learning"),
    "foundation_corpus_manifest": (lambda p: build_foundation_manifest(
        validate_foundation_records(_required(p, "records"),
            near_duplicate_threshold=p.get("near_duplicate_threshold", 0.92))),
        "foundation_corpus", "records[,near_duplicate_threshold]", "foundation_learning"),
    "foundation_tasks_generate": (lambda p: generate_lesson_task_candidates(
        _required(p, "curriculum"), source_url=_required(p, "source_url"),
        source_version=p.get("source_version")), "foundation_task_generation",
        "curriculum,source_url[,source_version]", "foundation_learning"),
    "foundation_scenarios_generate": (lambda p: generate_scenario_task_candidates(
        _required(p, "dataset"), source_url=_required(p, "source_url"),
        source_version=p.get("source_version")), "foundation_scenario_adapter",
        "dataset{records},source_url[,source_version]", "foundation_learning"),
    "foundation_skill_execute_active": (_foundation_skill_execute, "foundation_skill_runtime",
        "ledger_path,skill_id,payload", "foundation_learning"),
    "language_provider_intent_draft": (_language_provider_intent_draft, "language_provider",
        "request_id,text[,context,temperature,max_tokens,prompt_version]", "language"),
    "language_understand": (_language_understand, "language_understanding",
        "request_id,text[,context,temperature,max_tokens,prompt_version]", "language"),
    "nlp_system_process": (_nlp_system_process, "integrated_nlp_system",
        "conversation_id,text[,request_id,expected_version,conversation_db_path,cognitive_state_path,scope]", "language"),
    "nlp_candidate_record": (_nlp_candidate_record, "nlp_memory_bridge",
        "cognitive_state_path,conversation_id,turn_id,interpretation_id,raw_text,semantic_frame,provider,model,prompt_version[,scope]", "memory"),
    "nlp_memory_retrieve": (_nlp_memory_retrieve, "nlp_memory_bridge",
        "cognitive_state_path,query[,target_scope,limit]", "memory"),
    "nlp_task_pipeline": (_nlp_task_pipeline, "nlp_task_pipeline",
        "conversation_id,task_id,run_id,user_text,problem,run_history_path[,semantic_candidate,cognitive_state_path,scope,candidate_limit,experience_limit]", "planning"),
    "nlp_task_model_candidate": (_nlp_task_model_candidate, "task_model",
        "conversation_id,turn_id,interpretation_id[,conversation_db_path]", "language"),
    "nlp_task_candidate_csp_proposal": (_nlp_task_candidate_csp_proposal, "task_candidate_compiler",
        "conversation_id,turn_id,interpretation_id,problem_id,trusted_domains[,conversation_db_path,max_assignments]", "planning"),
    "nlp_task_candidate_csp_proposal_v2": (_nlp_task_candidate_csp_proposal_v2, "task_candidate_compiler",
        "conversation_id,turn_id,interpretation_id,problem_id,trusted_domain_contract[,conversation_db_path,max_assignments]", "planning"),
    "nlp_capability_binding_candidate": (_nlp_capability_binding_candidate, "capability_binding",
        "task_candidate,capability_id,arguments", "planning"),
    "nlp_expert_route_proposal": (_nlp_expert_route_proposal, "expert_routing",
        "task_candidate", "expert_orchestration"),
    "nlp_task_expert_route_proposal": (_nlp_task_expert_route_proposal, "task_expert_routing",
        "conversation_id,turn_id,interpretation_id[,conversation_db_path]", "expert_orchestration"),
    "nlp_expert_orchestration_plan": (_nlp_expert_orchestration_plan, "expert_orchestration",
        "task_candidate,routing_proposal,work_items", "expert_orchestration"),
    "nlp_expert_result_reconciliation": (_nlp_expert_result_reconciliation, "expert_orchestration",
        "orchestration_plan,results", "expert_orchestration"),
    "foundation_skill_synthesize_candidate": (_foundation_skill_synthesize, "foundation_skill_synthesizer",
        "ledger_path,source_examples,skill_id,task_family,description,dataset_id,dataset_version,code_version,dependency_version,validator_version,generator_id", "foundation_learning"),
    "foundation_skill_screen_validation": (_foundation_skill_screen_validation, "foundation_skill_synthesizer",
        "skill,validation_records,validation_run_id", "foundation_learning"),
    "foundation_oracle_run": (_foundation_oracle, "foundation_oracles",
        "kind,case[,max_vm_steps,max_rows]", "foundation_learning"),
}


def _acs02_report(params):
    """Run the ACS 0.2 protocol and return the gates, verdicts and the reason for the label.

    The capability deliberately returns the whole report rather than a score: the report is the
    only form in which a blocked experiment cannot be mistaken for a passing one.
    """
    from .acs.protocol import Preregistration
    from .acs.runner import run

    registration = Preregistration(
        experiment=params.get("experiment", "acs02_capability"),
        delta=float(params["delta"]),
        delta_rationale=params.get("delta_rationale", "supplied by the caller"),
        seeds=tuple(int(s) for s in params["seeds"]),
        budget=int(params.get("budget", 6)),
        correction=params.get("correction", "holm"),
    )
    report = run(registration)
    return {"overall": report["overall"],
            "h_gate": {mode: gate["status"] for mode, gate in report["L0_h_gate"].items()},
            "router_exact_match": (report["L1_router"] or {}).get("exact_match_rate"),
            "signals": {name: verdict["status"]
                        for name, verdict in (report["L2_signals"] or {}).items()},
            "power": (report["L3_effect"] or {}).get("power"),
            "blocked_reason": report.get("blocked_reason")}


def _acs03_report(params):
    """Mechanism identification: which quantity each scorer reads, and whether the deployed
    scorers are distinct functions. Returns the state, never a score."""
    from .acs.runner import run_acs03

    report = run_acs03(feasible_n=int(params.get("feasible_n", 100)))
    return {"state": report["overall"],
            "mechanism": report.get("mechanism_verdict"),
            "orthogonality": (report.get("orth") or {}).get("orthogonality_established"),
            "affine_fraction": (report.get("audit") or {}).get("affine_fraction"),
            "live": (report.get("live_replication") or {}).get("conclusion"),
            "design": (report.get("design") or {}).get("verdict")}


def _acs04_report(params):
    """Process separation: what each scorer reads at run time, and whether giving the two
    processes different action sets produces an interaction. Returns the state and the two
    decisive numbers, never a score."""
    from .acs.runner import run_acs04

    report = run_acs04(seeds=tuple(int(s) for s in params.get("seeds", (11, 23, 37))))
    trace = report["runtime_trace"]
    return {"state": report["overall"],
            "confluence": trace["confluence"],
            "projection_range": [trace["projection_of_M_on_I"]["min"],
                                 trace["projection_of_M_on_I"]["max"]],
            "split_payoff": report["split_payoff"],
            "interaction_gamma": report["cross"]["interaction_gamma"],
            "architecture": report["architecture"]["verdict"]}


def _alpha83_report(params):
    """Autonomous discovery with the payoff question kept separate from the mechanism question."""
    from .acs import gates83, machine

    gates = gates83.run_gates()
    verdict = machine.decide_alpha83(gates=gates)
    by_name = {g["name"]: g for g in gates}
    return {"state": verdict["state"],
            "gates": {name: gate["passed"] for name, gate in by_name.items()},
            "structure": by_name["G2_autonomous_generation"]["structure"],
            "heldout_gain": by_name["G3_heldout_prediction"]["mean_difference"],
            "transfer": {k: v for k, v in
                         by_name["G4_cross_generator_invariance"]["per_seed"][0]
                         ["status_by_mechanism"].items()},
            "payoff_unconfirmed": not by_name["G6_selection_payoff"]["passed"],
            "scope": verdict.get("scope")}


def _acs06_report(params):
    """Identity attribution and error detection. Never returns a payoff number."""
    from .acs import adversarial, identity_gates, machine

    gates = identity_gates.run_gates()
    verdict = machine.decide_acs06(gates=gates)
    return {"state": verdict["state"],
            "gates": {g["name"]: g["passed"] for g in gates},
            "adversarial": sum(1 for s in adversarial.run_all() if s["detected"]),
            "contamination_gain_bits": gates[3].get("contamination_gain_bits"),
            "scope": verdict.get("scope", verdict.get("reason"))}


def _acs05_report(params):
    """Raw-data entry and the four gates. Returns the state and each gate, never a score."""
    from .acs.runner import run_acs05

    report = run_acs05(seeds=tuple(int(s) for s in params.get("seeds", (11, 23, 37))))
    return {"state": report["overall"],
            "gates": {g["name"]: g["passed"] for g in report["gates"]},
            "separation_bits": report["gates"][0].get("separation_bits"),
            "holdout_gain_bits": report["gates"][1].get("holdout_gain_bits"),
            "gamma": report["comparison"]["interaction_gamma"],
            "lcb": report["gates"][-1].get("gamma", {}).get("lcb"),
            "calibration_passed": report["calibration"]["passed"]}


def _frame_alignment(*args, **kwargs):
    from .lexical_classes import _match_pattern as f
    return f(*args, **kwargs)


def _select_frame_key(*args, **kwargs):
    from .frame_selection import select_frame_key as f
    return f(*args, **kwargs)


def _frame_shift_transfer(*args, **kwargs):
    from .lexical_classes import evaluate_joint_transfer as f
    return f(*args, **kwargs)


def _induce_joint_fill_classes(*args, **kwargs):
    from .lexical_classes import induce_joint_fill_classes as f
    return f(*args, **kwargs)


def _evaluate_joint_transfer(*args, **kwargs):
    from .lexical_classes import evaluate_joint_transfer as f
    return f(*args, **kwargs)


def _induce_fill_classes(*args, **kwargs):
    from .lexical_classes import induce_fill_classes as f
    return f(*args, **kwargs)


def _evaluate_novel_word_transfer(*args, **kwargs):
    from .lexical_classes import evaluate_novel_word_transfer as f
    return f(*args, **kwargs)


def _transfer_ledger(*args, **kwargs):
    from .transfer import transfer_ledger as f
    return f(*args, **kwargs)


def _induce_recursive_grammar(*args, **kwargs):
    from .recursive_patterns import induce_recursive_grammar as f
    return f(*args, **kwargs)


def _evaluate_recursive(*args, **kwargs):
    from .recursive_patterns import evaluate_recursive as f
    return f(*args, **kwargs)


def handlers() -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    return {name: item[0] for name, item in CAPABILITIES.items()}


def describe_capabilities() -> list[dict[str, str]]:
    return [{"task_type": name, "module": module, "input_contract": contract, "family": family}
            for name, (_, module, contract, family) in sorted(CAPABILITIES.items())]
