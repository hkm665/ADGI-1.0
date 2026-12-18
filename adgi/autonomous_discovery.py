"""Closed-loop, evidence-aware bounded discovery missions.

The engine repeatedly discovers candidate representations from training data,
proposes a finite-domain probe that best separates surviving hypotheses, and
assimilates only explicitly supplied external observations. Holdout IDs remain
immutable and are never promoted into training data by this module.

This is an experimental workflow over a finite declared grammar, not open-ended
scientific discovery or autonomous physical experimentation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

from .adaptive_representation import (
    _grammar, _name, _value, discover_adaptive_representation,
)
from .cognition import CognitiveStateStore
from .relation_reasoning import _frac, RelationReasoningError
from .experiment_protocol import build_split_manifest, freeze_experiment, unseal_sealed_test


class DiscoveryMissionError(ValueError):
    pass


def _normalize_probe_states(variables: list[str], states: Any) -> list[dict[str, Fraction]]:
    if not isinstance(states, list) or not states:
        raise DiscoveryMissionError("probe_states must be a non-empty list")
    normalized = []
    seen = set()
    for index, state in enumerate(states):
        if not isinstance(state, dict) or set(state) != set(variables):
            raise DiscoveryMissionError(f"probe_states[{index}] must contain exactly {variables}")
        key = tuple((name, _frac(state[name])) for name in variables)
        if key in seen:
            continue
        seen.add(key)
        normalized.append({name: _frac(state[name]) for name in variables})
    if not normalized:
        raise DiscoveryMissionError("no unique probe states remain")
    return normalized


def _feature_values(variables: list[str], state: dict[str, Fraction], allow_ratio: bool) -> dict[str, Fraction] | None:
    expanded = dict(state)
    for feature in _grammar(variables, allow_ratio):
        value = _value(feature, state)
        if value is not None:
            expanded[_name(feature)] = value
    return expanded


def _predict_survivor(candidate: dict[str, Any], expanded: dict[str, Fraction]) -> Fraction | None:
    coefficients = candidate.get("coefficients", {})
    try:
        total = _frac(coefficients.get("1", 0))
        for name, coefficient in coefficients.items():
            if name == "1":
                continue
            if name not in expanded:
                return None
            total += _frac(coefficient) * expanded[name]
        return total
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _deterministic_information_gain(predictions: dict[str, Fraction]) -> dict[str, Any]:
    """Entropy reduction for a uniform prior and deterministic exact observations."""
    import math
    count = len(predictions)
    if count < 2:
        return {"bits": 0.0, "outcome_partition": [], "prior": "uniform_over_distinct_candidate_hypotheses",
                "observation_model": "deterministic_exact_no_measurement_noise",
                "prior_entropy_bits": 0.0, "expected_posterior_entropy_bits": 0.0}
    groups: dict[str, list[str]] = {}
    for model_id, prediction in predictions.items():
        groups.setdefault(str(prediction), []).append(model_id)
    prior_entropy = math.log2(count)
    expected_posterior_entropy = sum(
        (len(members) / count) * math.log2(len(members))
        for members in groups.values()
    )
    gain = max(0.0, prior_entropy - expected_posterior_entropy)
    partition = [{"predicted_outcome": outcome, "hypothesis_ids": members,
                  "prior_probability": len(members) / count}
                 for outcome, members in sorted(groups.items())]
    return {"bits": gain, "outcome_partition": partition,
            "prior": "uniform_over_distinct_candidate_hypotheses",
            "observation_model": "deterministic_exact_no_measurement_noise",
            "prior_entropy_bits": prior_entropy,
            "expected_posterior_entropy_bits": expected_posterior_entropy}


def _design_probe(variables: list[str], hypotheses: list[dict[str, Any]], probe_states: list[dict[str, Fraction]],
                  allow_ratio: bool, training_states: list[dict[str, Fraction]] | None = None) -> dict[str, Any]:
    if len(hypotheses) < 2:
        return {"status": "no_competing_hypotheses", "proposal": None,
                "reason": "At least two TRAIN-consistent hypotheses are required for disagreement-based probe design."}
    scored = []
    observed_state_keys = {
        tuple((name, row[name] if isinstance(row[name], Fraction) else _frac(row[name]))
              for name in variables)
        for row in (training_states or [])
    }
    skipped_observed_probe_count = 0
    for index, state in enumerate(probe_states):
        state_key = tuple(
            (name, state[name] if isinstance(state[name], Fraction) else _frac(state[name]))
            for name in variables
        )
        if state_key in observed_state_keys:
            skipped_observed_probe_count += 1
            continue
        expanded = _feature_values(variables, state, allow_ratio)
        if expanded is None:
            continue
        predictions = {}
        valid = True
        for candidate_index, candidate in enumerate(hypotheses, start=1):
            prediction = _predict_survivor(candidate, expanded)
            if prediction is None:
                valid = False
                break
            model_id = f"hypothesis_{candidate_index}:{'+'.join(candidate.get('generated_features', []))}"
            predictions[model_id] = prediction
        if not valid or len(predictions) != len(hypotheses):
            continue
        values = list(predictions.values())
        spread = max(values) - min(values)
        if spread > 0:
            range_flags = {}
            for variable in variables:
                observed_values = [row[variable] for row in (training_states or []) if variable in row]
                if observed_values:
                    low, high = min(observed_values), max(observed_values)
                    range_flags[variable] = {"training_min": str(low), "training_max": str(high),
                                             "outside_training_range": state[variable] < low or state[variable] > high}
                else:
                    range_flags[variable] = {"training_min": None, "training_max": None,
                                             "outside_training_range": None}
            information = _deterministic_information_gain(predictions)
            scored.append({"probe_index": index, "state": {k: str(v) for k, v in state.items()},
                           "prediction_spread": str(spread),
                           "expected_information_gain_bits": information["bits"],
                           "information_gain_assumptions": {
                               "prior": information["prior"],
                               "observation_model": information["observation_model"],
                               "prior_entropy_bits": information["prior_entropy_bits"],
                               "expected_posterior_entropy_bits": information["expected_posterior_entropy_bits"]},
                           "outcome_partition": information["outcome_partition"],
                           "range_diagnostics": range_flags,
                           "is_extrapolation": any(v["outside_training_range"] is True for v in range_flags.values()),
                           "predictions": {k: str(v) for k, v in predictions.items()}})
    if not scored:
        reason = (
            "All supplied probe states have already been observed in training; repeating them would add no new experimental discrimination."
            if skipped_observed_probe_count == len(probe_states)
            else "Surviving hypotheses agree on all unobserved supplied admissible probe states, or no valid unobserved state remains."
        )
        return {"status": "no_discriminating_probe", "proposal": None,
                "reason": reason, "skipped_observed_probe_count": skipped_observed_probe_count}
    scored.sort(key=lambda item: (-item["expected_information_gain_bits"],
                                      -_frac(item["prediction_spread"]), item["probe_index"]))
    return {"status": "probe_proposed", "proposal": scored[0],
            "ranked_alternatives": scored,
            "skipped_observed_probe_count": skipped_observed_probe_count,
            "selection_rule": "maximum expected entropy reduction under a uniform prior over candidate hypotheses and deterministic exact observations; prediction spread is a tie-breaker; holdout results do not affect probe selection",
            "epistemic_status": "design_proposal_not_observation"}


def _validate_feedback(batch: Any, variables: list[str], existing_ids: set[str]) -> list[dict[str, Any]]:
    if not isinstance(batch, list) or not batch:
        raise DiscoveryMissionError("each feedback batch must be a non-empty observation list")
    result = []
    batch_ids = set()
    for index, item in enumerate(batch):
        if not isinstance(item, dict):
            raise DiscoveryMissionError(f"feedback[{index}] must be an object")
        oid, state, source = item.get("id"), item.get("state"), item.get("source")
        if not isinstance(oid, str) or not oid.strip() or oid in existing_ids or oid in batch_ids:
            raise DiscoveryMissionError(f"feedback[{index}] id must be unique and non-empty")
        if not isinstance(state, dict) or set(state) != set(variables):
            raise DiscoveryMissionError(f"feedback[{index}].state must contain exactly {variables}")
        if not isinstance(source, str) or not source.strip():
            raise DiscoveryMissionError(f"feedback[{index}].source must be a non-empty provenance label")
        result.append({"id": oid, "state": {v: str(_frac(state[v])) for v in variables},
                       "value": str(_frac(item.get("value"))), "source": source.strip()})
        batch_ids.add(oid)
    return result


def _candidate_signature(candidate: dict[str, Any]) -> str:
    """Stable identity for a discovered representation, independent of list order."""
    payload = {
        "generated_features": sorted(candidate.get("generated_features", [])),
        "coefficients": sorted((str(key), str(value))
                               for key, value in candidate.get("coefficients", {}).items()),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _repeatedly_ineffective_strategy(prior: dict[str, Any], trigger: str, action: str) -> bool:
    report = prior.get(trigger, {})
    return any(
        item.get("action") == action
        and item.get("historical_signal") == "repeated_negative_signal_candidate_for_replacement"
        for item in report.get("action_signals", [])
    )


def _run_discovery_mission_two_way(mission: dict[str, Any], *, state_path: str | Path) -> dict[str, Any]:
    if not isinstance(mission, dict) or mission.get("schema_version") != 1:
        raise DiscoveryMissionError("mission must be an object with schema_version=1")
    dataset = mission.get("dataset")
    if not isinstance(dataset, dict):
        raise DiscoveryMissionError("mission.dataset must be an object")
    variables = dataset.get("variables")
    if not isinstance(variables, list) or not variables or len(set(variables)) != len(variables):
        raise DiscoveryMissionError("dataset.variables must be unique non-empty variable names")
    if not all(isinstance(v, str) and v.strip() for v in variables):
        raise DiscoveryMissionError("dataset.variables must be unique non-empty variable names")
    observations = dataset.get("observations")
    if not isinstance(observations, list):
        raise DiscoveryMissionError("dataset.observations must be a list")
    holdout_ids = dataset.get("holdout_ids")
    if not isinstance(holdout_ids, list) or not holdout_ids or len(set(holdout_ids)) != len(holdout_ids):
        raise DiscoveryMissionError("dataset.holdout_ids must be non-empty and unique")
    immutable_holdout = tuple(holdout_ids)
    probe_states = _normalize_probe_states(variables, mission.get("probe_states"))
    feedback_batches = mission.get("feedback_batches", [])
    if not isinstance(feedback_batches, list):
        raise DiscoveryMissionError("feedback_batches must be a list")
    if len(feedback_batches) > 20:
        raise DiscoveryMissionError("feedback_batches is limited to 20 rounds")
    max_features = mission.get("max_features", 2)
    max_candidates = mission.get("max_candidates", 300)
    adaptive_strategy = mission.get("adaptive_strategy", True)
    max_features_ceiling = mission.get("max_features_ceiling", 3)
    max_candidates_ceiling = mission.get("max_candidates_ceiling", 3000)
    if type(adaptive_strategy) is not bool:
        raise DiscoveryMissionError("adaptive_strategy must be boolean")
    if type(max_features) is not int or not 1 <= max_features <= 3:
        raise DiscoveryMissionError("max_features must be 1..3")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 3000:
        raise DiscoveryMissionError("max_candidates must be 1..3000")
    if type(max_features_ceiling) is not int or not max_features <= max_features_ceiling <= 3:
        raise DiscoveryMissionError("max_features_ceiling must be between max_features and 3")
    if type(max_candidates_ceiling) is not int or not max_candidates <= max_candidates_ceiling <= 3000:
        raise DiscoveryMissionError("max_candidates_ceiling must be between max_candidates and 3000")
    allow_ratio = mission.get("allow_ratio", True)
    if type(allow_ratio) is not bool:
        raise DiscoveryMissionError("allow_ratio must be boolean")
    knowledge_query = mission.get("knowledge_query")
    if knowledge_query is not None and (
        not isinstance(knowledge_query, str) or not knowledge_query.strip()
    ):
        raise DiscoveryMissionError("knowledge_query must be a non-empty string when supplied")
    knowledge_target_scope = mission.get("knowledge_target_scope")
    if knowledge_target_scope is not None and (
        not isinstance(knowledge_target_scope, dict)
        or not knowledge_target_scope
        or any(not isinstance(key, str) or not key.strip()
               or not isinstance(value, str) or not value.strip()
               for key, value in knowledge_target_scope.items())
    ):
        raise DiscoveryMissionError("knowledge_target_scope must map non-empty string dimensions to non-empty string values")
    mission_scope = mission.get("scope")
    if mission_scope is not None and (
        not isinstance(mission_scope, dict)
        or not mission_scope
        or any(not isinstance(key, str) or not key.strip()
               or not isinstance(value, str) or not value.strip()
               for key, value in mission_scope.items())
    ):
        raise DiscoveryMissionError("scope must map non-empty string dimensions to non-empty string values")

    working = json.loads(json.dumps(dataset, ensure_ascii=False))
    existing_ids = {str(item.get("id")) for item in observations if isinstance(item, dict)}
    # Validate every supplied batch before the first persistent cognitive-state write.
    validated_feedback_batches = []
    validation_ids = set(existing_ids)
    for batch in feedback_batches:
        validated_batch = _validate_feedback(batch, variables, validation_ids)
        validated_feedback_batches.append(validated_batch)
        validation_ids.update(item["id"] for item in validated_batch)
    store = CognitiveStateStore(state_path, defer_writes=True)
    mission_prefix = f"mission:{mission.get('mission_id', 'unnamed')}:"
    prior_mission_records = any(
        item_id.startswith(mission_prefix)
        for item_id in list(store.data["evidence"]) + list(store.data["claims"])
    )
    if prior_mission_records:
        raise DiscoveryMissionError(
            "mission_id already exists in cognitive state; use a new mission_id or an explicit resume workflow"
        )
    strategy_triggers = (
        "search_incomplete",
        "complete_search_without_training_candidates",
        "feedback_added_but_no_candidate_change",
        "probe_not_discriminating",
    )
    prior_strategy_experience = {
        trigger: store.find_strategy_experiences(
            trigger, {"max_features": max_features, "max_candidates": max_candidates,
                     "allow_ratio": allow_ratio}
        )
        for trigger in strategy_triggers
    }
    prior_knowledge = (
        store.find_reusable_knowledge(knowledge_query, target_scope=knowledge_target_scope)
        if knowledge_query is not None
        else {
            "query": None,
            "matching_method": "not_requested",
            "returned_count": 0,
            "total_matching_count": 0,
            "excluded_claim_counts": {},
            "results": [],
            "transfer_boundary": "no prior-knowledge query was supplied",
        }
    )
    rounds = []
    total_feedback = 0
    strategy_history = []

    # One initial analysis plus one re-analysis after each supplied feedback batch.
    for round_index in range(len(feedback_batches) + 1):
        round_strategy = {
            "max_features": max_features,
            "max_candidates": max_candidates,
            "allow_ratio": allow_ratio,
            "adaptive_strategy_enabled": adaptive_strategy,
        }
        discovery = discover_adaptive_representation(
            working, max_features=max_features, max_candidates=max_candidates,
            allow_ratio=allow_ratio)
        survivors = discovery.get("survivors", [])
        training_states = [{v: _frac(item["state"][v]) for v in variables}
                           for item in working["observations"] if item.get("id") not in set(immutable_holdout)]
        # Probe design must not depend on which hypotheses happened to pass
        # the repeatedly inspected holdout. Use the complete TRAIN-consistent
        # candidate set and canonicalize its order before selecting a probe.
        probe_hypotheses = sorted(
            discovery.get("ranked_candidates", []),
            key=lambda item: (
                tuple(item.get("generated_features", [])),
                tuple(sorted(item.get("coefficients", {}).items())),
            ),
        )
        proposal = _design_probe(variables, probe_hypotheses, probe_states, allow_ratio, training_states)
        # Strategy diagnostics use candidates fitted on TRAIN only.
        # Holdout-selected survivors are report-only and must never steer policy.
        training_candidate_signatures = sorted({_candidate_signature(item) for item in discovery.get("ranked_candidates", [])})
        training_candidate_fingerprint = hashlib.sha256("\\n".join(training_candidate_signatures).encode("utf-8")).hexdigest()
        previous_candidate_fingerprint = rounds[-1].get("training_candidate_fingerprint") if rounds else None
        previous_candidate_count = rounds[-1].get("training_candidate_count") if rounds else None
        candidate_set_changed = training_candidate_fingerprint != previous_candidate_fingerprint if rounds else None
        research_diagnosis = {"classification": "initial_search", "candidate_set_changed": None}
        if rounds:
            if discovery.get("search_complete") is not True:
                classification = "search_incomplete"
            elif not training_candidate_signatures:
                classification = "training_candidate_space_exhausted"
            elif not candidate_set_changed:
                classification = "feedback_added_but_no_candidate_change" if rounds[-1].get("assimilated_observation_ids") else "candidate_set_unchanged"
            elif len(training_candidate_signatures) < previous_candidate_count:
                classification = "training_candidate_set_shrank"
            elif len(training_candidate_signatures) > previous_candidate_count:
                classification = "training_candidate_set_expanded"
            else:
                classification = "training_candidate_set_changed"
            research_diagnosis = {
                "classification": classification, "candidate_set_changed": candidate_set_changed,
                "candidate_set_basis": "TRAIN_FITTED_CANDIDATES_ONLY",
                "previous_candidate_count": previous_candidate_count,
                "current_candidate_count": len(training_candidate_signatures),
                "previous_candidate_fingerprint": previous_candidate_fingerprint,
                "current_candidate_fingerprint": training_candidate_fingerprint,
                "feedback_observation_ids": list(rounds[-1].get("assimilated_observation_ids", [])),
            }
        if proposal.get("status") == "no_discriminating_probe" and len(probe_hypotheses) >= 2:
            research_diagnosis["probe_diagnosis"] = "probe_not_discriminating"
        else:
            research_diagnosis["probe_diagnosis"] = proposal.get("status")
        round_record: dict[str, Any] = {
            "round": round_index + 1,
            "research_diagnosis": research_diagnosis,
            "strategy_used": round_strategy,
            "training_observation_ids": discovery["training_observation_ids"],
            "holdout_observation_ids": discovery["holdout_observation_ids"],
            "survivor_count": len(survivors),
            "training_candidate_count": len(training_candidate_signatures),
            "training_candidate_fingerprint": training_candidate_fingerprint,
            "candidate_diagnostic_basis": "TRAIN_FITTED_CANDIDATES_ONLY",
            "discovery_status": discovery["status"],
            "search_complete": discovery.get("search_complete", False),
            "survivors": survivors,
            "probe_hypothesis_count": len(probe_hypotheses),
            "probe_selection_basis": "TRAIN_CONSISTENT_CANDIDATES_ONLY",
            "probe_design": proposal,
            "feedback_status": "awaiting_external_observation" if proposal.get("proposal") else "not_applicable",
        }
        evidence_id = f"mission:{mission.get('mission_id', 'unnamed')}:{round_index + 1}:analysis"
        claim_id = f"mission:{mission.get('mission_id', 'unnamed')}:{round_index + 1}:hypotheses"
        if evidence_id not in store.data["evidence"]:
            store.add_evidence(evidence_id, json.dumps({"discovery": discovery, "probe_design": proposal},
                                                        ensure_ascii=False, sort_keys=True),
                               source="ADGI bounded discovery mission",
                               independence_group=f"mission:{mission.get('mission_id', 'unnamed')}")
        if claim_id not in store.data["claims"]:
            store.add_claim(claim_id,
                            f"Round {round_index + 1} generated {len(survivors)} candidate representations that passed the fixed holdout set.",
                            evidence_ids=[evidence_id], scope=mission_scope)
        claim_status = (
            "conditional" if discovery.get("search_complete") is True and survivors
            else "unknown"
        )
        claim_reason = (
            "survival is conditional on the complete declared finite grammar, supplied observations, and fixed holdout set; no external truth is established"
            if claim_status == "conditional"
            else "candidate search is incomplete or no surviving hypothesis was established; absence of a survivor is not a negative finding"
        )
        store.set_claim_status(claim_id, claim_status, claim_reason)
        round_record["claim_status"] = claim_status

        # Learn from bounded-search failure before the next feedback/research round.
        # An incomplete search gets more candidate budget; a complete search with
        # no survivors gets a richer grammar. Neither path touches holdout values.
        if round_index < len(feedback_batches):
            strategy_change = {"trigger": None, "action": "keep_strategy"}
            if adaptive_strategy and discovery.get("search_complete") is not True:
                if max_candidates < max_candidates_ceiling:
                    previous_budget = max_candidates
                    max_candidates = min(max_candidates_ceiling, max(max_candidates + 1, max_candidates * 2))
                    strategy_change = {
                        "trigger": "search_incomplete",
                        "action": "increase_candidate_budget",
                        "previous_max_candidates": previous_budget,
                        "next_max_candidates": max_candidates,
                    }
                else:
                    strategy_change = {
                        "trigger": "search_incomplete",
                        "action": "budget_ceiling_reached",
                        "max_candidates": max_candidates,
                    }
            elif adaptive_strategy and not discovery.get("ranked_candidates"):
                if max_features < max_features_ceiling:
                    previous_features = max_features
                    max_features += 1
                    strategy_change = {
                        "trigger": "complete_search_without_training_candidates",
                        "action": "expand_representation_grammar",
                        "previous_max_features": previous_features,
                        "next_max_features": max_features,
                    }
                else:
                    strategy_change = {
                        "trigger": "complete_search_without_training_candidates",
                        "action": "grammar_ceiling_reached",
                        "max_features": max_features,
                    }
            elif adaptive_strategy and research_diagnosis["classification"] == "feedback_added_but_no_candidate_change":
                if max_features < max_features_ceiling:
                    previous_features = max_features
                    max_features += 1
                    strategy_change = {
                        "trigger": "feedback_added_but_no_candidate_change",
                        "action": "expand_representation_grammar",
                        "previous_max_features": previous_features,
                        "next_max_features": max_features,
                    }
                else:
                    strategy_change = {
                        "trigger": "feedback_added_but_no_candidate_change",
                        "action": "grammar_ceiling_reached",
                        "max_features": max_features,
                    }
            elif adaptive_strategy and research_diagnosis.get("probe_diagnosis") == "probe_not_discriminating":
                if max_features < max_features_ceiling:
                    previous_features = max_features
                    max_features += 1
                    strategy_change = {
                        "trigger": "probe_not_discriminating",
                        "action": "expand_representation_grammar",
                        "previous_max_features": previous_features,
                        "next_max_features": max_features,
                    }
                else:
                    strategy_change = {
                        "trigger": "probe_not_discriminating",
                        "action": "probe_discrimination_ceiling_reached",
                        "max_features": max_features,
                    }
            # Repeated failure across independent missions changes the next
            # experiment policy: combine the default escalation with the other
            # bounded search dimension instead of repeating a known weak move.
            trigger = strategy_change.get("trigger")
            default_action = strategy_change.get("action")
            selection_basis = "default_policy"
            if adaptive_strategy and trigger == "search_incomplete" and default_action == "increase_candidate_budget":
                if _repeatedly_ineffective_strategy(
                    prior_strategy_experience, trigger, "increase_candidate_budget"
                ) and max_features < max_features_ceiling:
                    previous_features = max_features
                    max_features += 1
                    strategy_change.update({
                        "action": "increase_candidate_budget_and_grammar",
                        "previous_max_features": previous_features,
                        "next_max_features": max_features,
                    })
                    selection_basis = "repeated_negative_signal_across_independent_missions"
            elif adaptive_strategy and trigger and default_action == "expand_representation_grammar":
                if _repeatedly_ineffective_strategy(
                    prior_strategy_experience, trigger, "expand_representation_grammar"
                ) and max_candidates < max_candidates_ceiling:
                    previous_budget = max_candidates
                    max_candidates = min(max_candidates_ceiling, max(max_candidates + 1, max_candidates * 2))
                    strategy_change.update({
                        "action": "expand_grammar_and_candidate_budget",
                        "previous_max_candidates": previous_budget,
                        "next_max_candidates": max_candidates,
                    })
                    selection_basis = "repeated_negative_signal_across_independent_missions"
            strategy_change["selection_basis"] = selection_basis
            round_record["next_round_strategy"] = strategy_change
            strategy_history.append({
                "after_round": round_index + 1,
                **strategy_change,
            })
            feedback = validated_feedback_batches[round_index]
            existing_ids.update(item["id"] for item in feedback)
            working["observations"] = list(working["observations"]) + feedback
            # The original holdout set is deliberately unchanged. New external measurements
            # enter training only; they do not become a fresh test set.
            working["holdout_ids"] = list(immutable_holdout)
            total_feedback += len(feedback)
            round_record["feedback_status"] = "external_observations_assimilated_as_training"
            round_record["assimilated_observation_ids"] = [item["id"] for item in feedback]
        rounds.append(round_record)

    final = rounds[-1]
    if final.get("search_complete") is not True:
        status = "search_incomplete"
    elif final["survivor_count"] == 0:
        status = "no_surviving_hypothesis_in_declared_search_space"
    elif final["probe_design"].get("proposal"):
        status = "awaiting_external_observation"
    else:
        status = "hypotheses_survive_no_discriminating_probe"
    report = {
        "schema_version": 1,
        "mission_id": mission.get("mission_id", "unnamed"),
        "status": status,
        "search_complete": final.get("search_complete") is True,
        "round_count": len(rounds),
        "feedback_observation_count": total_feedback,
        "adaptive_strategy": {
            "enabled": adaptive_strategy,
            "policy": {
                "incomplete_search": "double max_candidates up to max_candidates_ceiling",
                "complete_search_without_training_candidates": "increase max_features only when no training-fitted candidate exists; holdout failures never trigger grammar changes",
                "feedback_without_candidate_change": "increase max_features by one to test a richer representation grammar",
                "non_discriminating_probe": "increase max_features by one; report ceiling when no further expansion is permitted",
                "holdout_usage": "never used to choose strategy changes",
            },
            "max_features_ceiling": max_features_ceiling,
            "max_candidates_ceiling": max_candidates_ceiling,
            "history": strategy_history,
        },
        "prior_knowledge": prior_knowledge,
        "prior_strategy_experience": prior_strategy_experience,
        "strategy_learning_policy": {
            "negative_signal_threshold": "at least two independent missions with more ineffective than effective outcomes",
            "negative_signal_response": "combine the default escalation with the other bounded search dimension when ceiling permits",
            "effectiveness_basis": ["search completeness improvement", "probe discrimination improvement"],
            "candidate_set_change_alone": "inconclusive, not effective",
            "candidate_diagnostics": "TRAIN_FITTED_CANDIDATES_ONLY",
            "legacy_strategy_assessments": "excluded from policy learning because prior versions could depend on holdout-derived survivors",
            "holdout_influence": False,
            "automatic_truth_claim": False,
        },
        "prior_knowledge_used_for_candidate_generation": False,
        "knowledge_target_scope": knowledge_target_scope,
        "mission_scope": mission_scope,
        "holdout_ids_immutable": list(immutable_holdout),
        "holdout_integrity": "original validation IDs were never changed or promoted into training; validation screens candidate survival but does not influence candidate generation, probe design, or adaptive strategy; all supplied feedback is added to training only; this legacy two-way run has no SEALED_TEST",
        "rounds": rounds,
        "final_cognitive_state": store.summary(),
        "autonomy_boundary": {
            "autonomous": ["bounded representation candidate generation", "candidate evaluation on fixed holdout", "finite-domain disagreement-based probe selection", "model reassessment after supplied feedback"],
            "external_required": ["physical or real-world experiment execution", "measurement acquisition", "source authentication", "confirmation that probe states are admissible in reality"],
            "not_claimed": ["open-ended representation invention", "causal discovery", "global truth proof", "autonomous access to the physical world"]
        }
    }
    # Evaluate the effect of each prior strategy change using the next round's
    # TRAIN-derived candidate-set diagnosis. Holdout metrics never enter this ledger.
    mission_id = str(mission.get("mission_id", "unnamed"))
    for index in range(1, len(rounds)):
        previous = rounds[index - 1]
        current = rounds[index]
        strategy = previous.get("next_round_strategy", {})
        trigger = strategy.get("trigger")
        action = strategy.get("action")
        if not trigger or not action or action == "keep_strategy":
            continue
        diagnosis = current.get("research_diagnosis", {})
        changed = diagnosis.get("candidate_set_changed")
        before_complete = previous.get("search_complete") is True
        after_complete = current.get("search_complete") is True
        before_probe = previous.get("probe_design", {}).get("status")
        after_probe = current.get("probe_design", {}).get("status")
        completion_improved = not before_complete and after_complete
        probe_improved = before_probe != "probe_proposed" and after_probe == "probe_proposed"
        if after_complete and (completion_improved or probe_improved):
            outcome = "effective"
            effectiveness_basis = "search_completion_improved" if completion_improved else "probe_discrimination_improved"
        elif before_complete and after_complete and changed is False and not probe_improved:
            outcome = "ineffective"
            effectiveness_basis = "complete_search_without_training_candidate_or_probe_progress"
        else:
            # Candidate-set change is exploration, not proof of measurable benefit.
            outcome = "inconclusive"
            effectiveness_basis = "training_candidate_set_changed_without_measurable_search_or_probe_gain"
        assessment = {
            "assessment_version": 2,
            "candidate_diagnostic_basis": "TRAIN_FITTED_CANDIDATES_ONLY",
            "before_search_complete": before_complete,
            "after_search_complete": after_complete,
            "search_completion_improved": completion_improved,
            "training_candidate_set_changed": changed,
            "before_training_candidate_count": diagnosis.get("previous_candidate_count"),
            "after_training_candidate_count": diagnosis.get("current_candidate_count"),
            "before_probe_status": before_probe,
            "after_probe_status": after_probe,
            "probe_discrimination_improved": probe_improved,
            "effectiveness_basis": effectiveness_basis,
            "holdout_used_for_assessment": False,
            "holdout_fields_read_for_policy": False,
        }
        store.record_strategy_experience(
            mission_id=mission_id, trigger=trigger, action=action,
            trial_id=f"round:{index + 1}:{trigger}:{action}",
            context={"max_features": previous["strategy_used"]["max_features"],
                     "max_candidates": previous["strategy_used"]["max_candidates"],
                     "allow_ratio": previous["strategy_used"]["allow_ratio"]},
            outcome=outcome, assessment=assessment,
            before_fingerprint=diagnosis.get("previous_candidate_fingerprint"),
            after_fingerprint=diagnosis.get("current_candidate_fingerprint"),
        )
    report["final_cognitive_state"] = store.summary()
    report["strategy_experience_count"] = len(store.data.get("strategy_experiences", []))
    store.commit()
    return report



def run_discovery_mission_with_sealed_protocol(
        mission: dict[str, Any], *, state_path: str | Path) -> dict[str, Any]:
    """Run the feedback loop on TRAIN/VALIDATION, then unseal SEALED_TEST once.

    Validation may screen candidates. SEALED_TEST is excluded from all mission
    rounds and is evaluated only against the final frozen candidate manifest.
    """
    if not isinstance(mission, dict) or mission.get("schema_version") != 1:
        raise DiscoveryMissionError("mission must be an object with schema_version=1")
    dataset = mission.get("dataset")
    if not isinstance(dataset, dict):
        raise DiscoveryMissionError("three-way mission dataset must be an object")
    variables = dataset.get("variables")
    observations = dataset.get("observations")
    if not isinstance(variables, list) or not variables or not all(
        isinstance(value, str) and value.strip() for value in variables
    ) or len(set(variables)) != len(variables):
        raise DiscoveryMissionError("dataset.variables must be unique non-empty variable names")
    if not isinstance(observations, list):
        raise DiscoveryMissionError("dataset.observations must be a list")
    partitions = (
        dataset.get("train_ids"), dataset.get("validation_ids"), dataset.get("sealed_test_ids")
    )
    if any(not isinstance(ids, list) or not ids
           or any(not isinstance(value, str) or not value.strip() for value in ids)
           or len(ids) != len(set(ids)) for ids in partitions):
        raise DiscoveryMissionError("TRAIN, VALIDATION, and SEALED_TEST IDs must be non-empty unique string lists")
    train_ids, validation_ids, sealed_ids = partitions
    by_id = {}
    for index, row in enumerate(observations):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise DiscoveryMissionError(f"dataset.observations[{index}] requires a non-empty ID")
        if row["id"] in by_id:
            raise DiscoveryMissionError(f"duplicate observation ID: {row['id']}")
        by_id[row["id"]] = row
    all_ids = set().union(*(set(ids) for ids in partitions))
    if all_ids != set(by_id):
        missing = sorted(set(by_id) - all_ids)
        unknown = sorted(all_ids - set(by_id))
        raise DiscoveryMissionError(f"three-way split must cover observations exactly; unassigned={missing}, unknown={unknown}")
    if dataset.get("holdout_ids") not in (None, validation_ids):
        raise DiscoveryMissionError("three-way mission holdout_ids, when supplied, must equal validation_ids")
    train = [by_id[value] for value in train_ids]
    validation = [by_id[value] for value in validation_ids]
    sealed = [by_id[value] for value in sealed_ids]

    # Validate sealed rows before the mission starts, without using their values
    # for candidate generation, probe design, or strategy selection.
    for index, row in enumerate(sealed):
        state = row.get("state")
        if not isinstance(state, dict) or set(state) != set(variables):
            raise DiscoveryMissionError(f"SEALED_TEST[{index}].state must contain exactly the declared variables")
        if not isinstance(row.get("source"), str) or not row["source"].strip():
            raise DiscoveryMissionError(f"SEALED_TEST[{index}] requires a non-empty source")
        try:
            _frac(row.get("value"))
            for variable in variables:
                _frac(state[variable])
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            raise DiscoveryMissionError(f"SEALED_TEST[{index}] contains an invalid exact value") from exc
    original_split_manifest = build_split_manifest(train, validation, sealed)

    for required in ("freeze_path", "unseal_path", "code_commit"):
        if not isinstance(mission.get(required), str) or not mission[required].strip():
            raise DiscoveryMissionError(f"three-way mission requires {required}")
    code_commit = mission["code_commit"]
    if len(code_commit) != 40 or any(char not in "0123456789abcdefABCDEF" for char in code_commit):
        raise DiscoveryMissionError("code_commit must be a full 40-character Git SHA")
    if Path(mission["freeze_path"]).exists() or Path(mission["unseal_path"]).exists():
        raise DiscoveryMissionError("freeze_path and unseal_path must be new paths for this mission")

    feedback_batches = mission.get("feedback_batches", [])
    if not isinstance(feedback_batches, list):
        raise DiscoveryMissionError("feedback_batches must be a list")
    # Reserve IDs from all three partitions, including SEALED_TEST, before feedback preflight.
    reserved_ids = set(by_id)
    validated_feedback_batches = []
    for batch in feedback_batches:
        validated = _validate_feedback(batch, variables, reserved_ids)
        validated_feedback_batches.append(validated)
        reserved_ids.update(item["id"] for item in validated)

    mission_for_search = json.loads(json.dumps(mission, ensure_ascii=False))
    mission_for_search["dataset"] = {
        "variables": list(variables),
        "observations": train + validation,
        "holdout_ids": list(validation_ids),
    }
    state_target = Path(state_path).resolve()
    freeze_target = Path(mission["freeze_path"]).resolve()
    unseal_target = Path(mission["unseal_path"]).resolve()
    if len({state_target, freeze_target, unseal_target}) != 3:
        raise DiscoveryMissionError("state_path, freeze_path, and unseal_path must be distinct")
    state_target.parent.mkdir(parents=True, exist_ok=True)
    original_state_digest = hashlib.sha256(state_target.read_bytes()).hexdigest() if state_target.exists() else None
    staging = tempfile.TemporaryDirectory(prefix=".adgi-mission-", dir=str(state_target.parent))
    staged_state = Path(staging.name) / state_target.name
    try:
        if state_target.exists():
            shutil.copy2(state_target, staged_state)
        base_report = _run_discovery_mission_two_way(mission_for_search, state_path=staged_state)
    
        training_for_freeze = train + [
            item for batch in validated_feedback_batches for item in batch
        ]
        final_survivors = base_report["rounds"][-1].get("survivors", [])
        candidate_manifest = []
        candidate_by_id = {}
        for candidate in final_survivors:
            candidate_id = hashlib.sha256(_candidate_signature(candidate).encode("utf-8")).hexdigest()
            frozen = {
                "candidate_id": candidate_id,
                "generated_features": list(candidate.get("generated_features", [])),
                "coefficients": dict(candidate.get("coefficients", {})),
            }
            candidate_manifest.append(frozen)
            candidate_by_id[candidate_id] = candidate
        configuration = {
            "algorithm": "run_discovery_mission_with_sealed_protocol.v1",
            "mission_id": mission.get("mission_id", "unnamed"),
            "max_features": mission.get("max_features", 2),
            "max_candidates": mission.get("max_candidates", 300),
            "max_features_ceiling": mission.get("max_features_ceiling", 3),
            "max_candidates_ceiling": mission.get("max_candidates_ceiling", 3000),
            "allow_ratio": mission.get("allow_ratio", True),
            "adaptive_strategy": mission.get("adaptive_strategy", True),
            "train_ids": [row["id"] for row in training_for_freeze],
            "validation_ids": list(validation_ids),
            "sealed_test_ids": list(sealed_ids),
            "feedback_observation_ids": [item["id"] for batch in validated_feedback_batches for item in batch],
            "prior_strategy_experience_sha256": hashlib.sha256(json.dumps(
                base_report.get("prior_strategy_experience", {}), ensure_ascii=False,
                sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest(),
            "strategy_execution_sha256": hashlib.sha256(json.dumps({
                "history": base_report.get("adaptive_strategy", {}).get("history", []),
                "round_strategy": [item.get("strategy_used") for item in base_report.get("rounds", [])],
            }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
        }
        split_manifest = build_split_manifest(training_for_freeze, validation, sealed)
        freeze = freeze_experiment(
            split_manifest, candidate_manifest, configuration, code_commit, mission["freeze_path"],
            selection_observation_ids=configuration["train_ids"] + list(validation_ids),
        )
        candidate_manifest_complete = base_report.get("search_complete") is True
        if not candidate_manifest_complete or not candidate_manifest:
            sealed_status = (
                "NOT_OPENED_INCOMPLETE_CANDIDATE_MANIFEST"
                if not candidate_manifest_complete else "NOT_OPENED_NO_VALIDATION_SURVIVORS"
            )
            unseal_record = None
            sealed_results = []
            protocol_status = (
                "sealed_test_blocked_incomplete_candidate_manifest"
                if not candidate_manifest_complete else "no_validation_survivor"
            )
        else:
            released, unseal_record = unseal_sealed_test(
                mission["freeze_path"], training_for_freeze, validation, sealed,
                mission["unseal_path"], candidate_manifest=candidate_manifest,
                configuration=configuration, code_commit=code_commit,
            )
            sealed_results = []
            for frozen in candidate_manifest:
                candidate = candidate_by_id[frozen["candidate_id"]]
                predictions = []
                for observation in released:
                    state = {name: _frac(value) for name, value in observation["state"].items()}
                    expanded = dict(state)
                    for feature in _grammar(variables, mission.get("allow_ratio", True)):
                        value = _value(feature, state)
                        if value is not None:
                            expanded[_name(feature)] = value
                    predicted = _predict_survivor(candidate, expanded)
                    observed = _frac(observation["value"])
                    predictions.append({
                        "observation_id": observation["id"],
                        "predicted": str(predicted) if predicted is not None else None,
                        "observed": str(observed),
                        "match": predicted is not None and predicted == observed,
                    })
                sealed_results.append({
                    "candidate_id": frozen["candidate_id"],
                    "predictions": predictions,
                    "sealed_test_pass": all(row["match"] for row in predictions),
                })
            pass_count = sum(item["sealed_test_pass"] for item in sealed_results)
            protocol_status = (
                "sealed_test_all_frozen_candidates_passed" if pass_count == len(sealed_results)
                else "sealed_test_no_frozen_candidate_passed" if pass_count == 0
                else "sealed_test_mixed_results"
            )
            sealed_status = "EVALUATED_NOT_USED_FOR_SELECTION"
    
        final_report = {
            **base_report,
            "holdout_integrity": (
                "VALIDATION was used only to screen candidates; it did not generate candidates, "
                "design probes, or select adaptive strategy. SEALED_TEST was excluded from every "
                "mission round and evaluated only after the final candidate manifest was frozen."
            ),
            "three_way_experiment_protocol": {
                "status": protocol_status,
                "split_manifest_sha256": split_manifest["manifest_sha256"],
                "original_split_manifest_sha256": original_split_manifest["manifest_sha256"],
                "candidate_manifest": candidate_manifest,
                "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
                "candidate_manifest_complete": candidate_manifest_complete,
                "freeze_record": freeze,
                "unseal_record": unseal_record,
                "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
                "candidate_selection_scope": "TRAIN_PLUS_VALIDATION_ONLY",
            },
            "sealed_test_evaluation": {
                "status": sealed_status,
                "role": "SEALED_TEST",
                "candidate_results": sealed_results,
                "candidate_count": len(candidate_manifest),
                "pass_count": sum(item["sealed_test_pass"] for item in sealed_results),
                "used_for_candidate_generation": False,
                "used_for_candidate_selection": False,
                "used_to_reorder_candidates": False,
                "candidate_order_preserved": True,
            },
            "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
            "claim_scope": (
                "Final candidates were generated from TRAIN, screened by VALIDATION, then evaluated "
                "against the frozen SEALED_TEST set. SEALED_TEST results are report-only and do not "
                "establish global truth, causality, or independent blinding."
            ),
        }
        current_state_digest = hashlib.sha256(state_target.read_bytes()).hexdigest() if state_target.exists() else None
        if current_state_digest != original_state_digest:
            raise DiscoveryMissionError("cognitive state changed concurrently; refusing to overwrite it")
        if not staged_state.exists():
            raise DiscoveryMissionError("staged cognitive state was not committed by the mission")
        os.replace(staged_state, state_target)
        return final_report
    finally:
        staging.cleanup()


def run_discovery_mission(mission: dict[str, Any], *, state_path: str | Path) -> dict[str, Any]:
    dataset = mission.get("dataset") if isinstance(mission, dict) else None
    if isinstance(dataset, dict):
        split_keys = ("train_ids", "validation_ids", "sealed_test_ids")
        if any(dataset.get(key) is not None for key in split_keys):
            if any(dataset.get(key) is None for key in split_keys):
                raise DiscoveryMissionError("three-way mission requires train_ids, validation_ids, and sealed_test_ids")
            return run_discovery_mission_with_sealed_protocol(mission, state_path=state_path)
    return _run_discovery_mission_two_way(mission, state_path=state_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="ADGI closed-loop bounded discovery mission")
    parser.add_argument("mission", help="mission JSON file")
    parser.add_argument("--state", default="artifacts/mission_cognitive_state.json")
    parser.add_argument("--output", default="artifacts/discovery_mission_report.json")
    args = parser.parse_args()
    mission = json.loads(Path(args.mission).read_text(encoding="utf-8"))
    result = run_discovery_mission(mission, state_path=args.state)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "round_count": result["round_count"],
                      "feedback_observation_count": result["feedback_observation_count"],
                      "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
