"""Resumable, evidence-gated controller for bounded discovery missions.

Unlike a scripted feedback_batches list, this controller stops at every proposed
experiment and requires an explicitly supplied external observation before it
can update its model. It is not an autonomous physical-world agent.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from .autonomous_discovery import run_discovery_mission, DiscoveryMissionError, _predict_survivor
from .adaptive_representation import _grammar, _name, _value
from .experiment_protocol import build_split_manifest, freeze_experiment, unseal_sealed_test
from .relation_reasoning import _frac


class ControllerError(ValueError):
    """Invalid controller state, action, or observation."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _write_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _rows_fingerprint(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256(_canonical(sorted(rows, key=lambda row: str(row.get("id", "")))).encode("utf-8")).hexdigest()


def _is_three_way_mission(mission: dict[str, Any]) -> bool:
    dataset = mission.get("dataset", {})
    keys = ("train_ids", "validation_ids", "sealed_test_ids")
    present = [key in dataset for key in keys]
    if any(present) and not all(present):
        raise ControllerError("three-way controller requires TRAIN, VALIDATION, and SEALED_TEST IDs together")
    return all(present)


def _validate_three_way_dataset(dataset: dict[str, Any]):
    variables, observations = dataset.get("variables"), dataset.get("observations")
    if not isinstance(variables, list) or not variables or not all(isinstance(v, str) and v.strip() for v in variables) or len(set(variables)) != len(variables):
        raise ControllerError("dataset.variables must be unique non-empty names")
    if not isinstance(observations, list):
        raise ControllerError("dataset.observations must be a list")
    partitions = [dataset.get("train_ids"), dataset.get("validation_ids"), dataset.get("sealed_test_ids")]
    if any(not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x.strip() for x in ids) or len(ids) != len(set(ids)) for ids in partitions):
        raise ControllerError("TRAIN, VALIDATION, and SEALED_TEST IDs must be non-empty unique string lists")
    by_id = {}
    for i, row in enumerate(observations):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ControllerError(f"dataset.observations[{i}] requires a non-empty ID")
        if row["id"] in by_id:
            raise ControllerError(f"duplicate observation ID: {row['id']}")
        by_id[row["id"]] = row
    ids = [set(part) for part in partitions]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2] or set.union(*ids) != set(by_id):
        raise ControllerError("three-way partitions must be disjoint and cover every observation exactly")
    if dataset.get("holdout_ids") not in (None, partitions[1]):
        raise ControllerError("holdout_ids, when supplied, must equal validation_ids")
    train, validation, sealed = ([by_id[x] for x in part] for part in partitions)
    try:
        build_split_manifest(train, validation, sealed)
        for row in train + validation + sealed:
            if not isinstance(row.get("source"), str) or not row["source"].strip() or not isinstance(row.get("state"), dict) or set(row["state"]) != set(variables):
                raise ControllerError("every observation requires source and an exact declared state")
            _frac(row.get("value"))
            for variable in variables: _frac(row["state"][variable])
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        if isinstance(exc, ControllerError): raise
        raise ControllerError(f"invalid three-way experiment dataset: {exc}") from exc
    return train, validation, sealed


def _holdout_fingerprint(dataset: dict[str, Any]) -> str:
    ids = dataset.get("validation_ids", dataset.get("holdout_ids", []))
    selected = set(ids)
    rows = [row for row in dataset["observations"] if row.get("id") in selected]
    return hashlib.sha256(_canonical({"ids": ids, "rows": rows}).encode("utf-8")).hexdigest()


def _analysis_mission(mission: dict[str, Any], round_number: int) -> dict[str, Any]:
    one_round = json.loads(json.dumps(mission, ensure_ascii=False))
    one_round["feedback_batches"] = []
    dataset = one_round["dataset"]
    if _is_three_way_mission(one_round):
        by_id = {row["id"]: row for row in dataset["observations"]}
        allowed = list(dataset["train_ids"]) + list(dataset["validation_ids"])
        one_round["dataset"] = {"variables": list(dataset["variables"]),
                                "observations": [by_id[oid] for oid in allowed],
                                "holdout_ids": list(dataset["validation_ids"])}
    return one_round



def _signature(report: dict[str, Any]) -> list[str]:
    survivors = report.get("rounds", [{}])[-1].get("survivors", [])
    return sorted(_canonical({k: item.get(k) for k in ("generated_features", "coefficients")})
                  for item in survivors)


def _deterministic_belief_update(proposal: dict[str, Any], observed_value: str) -> dict[str, Any]:
    """Update a uniform candidate prior using exact, noiseless observations."""
    predictions = proposal.get("predictions")
    if not isinstance(predictions, dict) or len(predictions) < 2:
        return {"status": "not_applicable", "reason": "proposal lacks at least two explicit candidate predictions",
                "prior": {}, "posterior": {}}
    try:
        observed = Fraction(str(observed_value))
        normalized = {str(key): Fraction(str(value)) for key, value in predictions.items()}
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ControllerError(f"proposal predictions are invalid exact numeric values: {exc}") from exc
    prior_weight = Fraction(1, len(normalized))
    prior = {key: str(prior_weight) for key in normalized}
    survivors = {key: value for key, value in normalized.items() if value == observed}
    if not survivors:
        return {"status": "model_misspecification_detected",
                "reason": "external observation matches none of the candidate predictions under deterministic exact observation",
                "observed_value": str(observed), "prior": prior, "posterior": {},
                "rejected_hypotheses": sorted(normalized)}
    posterior_weight = Fraction(1, len(survivors))
    return {"status": "updated", "observation_model": "deterministic_exact_no_measurement_noise",
            "prior": prior, "posterior": {key: str(posterior_weight) for key in survivors},
            "surviving_hypotheses": sorted(survivors),
            "rejected_hypotheses": sorted(set(normalized) - set(survivors)),
            "observed_value": str(observed)}



def _gaussian_belief_update(
    proposal: dict[str, Any], observed_value: str, sigma: float,
    prior_weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bayesian model averaging for a known Gaussian measurement-noise scale."""
    predictions = proposal.get("predictions")
    if not isinstance(predictions, dict) or len(predictions) < 2:
        return {"status": "not_applicable", "reason": "proposal lacks at least two explicit candidate predictions",
                "prior": {}, "posterior": {}}
    try:
        y = float(observed_value)
        scale = float(sigma)
        means = {str(key): float(value) for key, value in predictions.items()}
    except (TypeError, ValueError, OverflowError) as exc:
        raise ControllerError(f"Gaussian belief update requires finite numeric values: {exc}") from exc
    if not math.isfinite(y) or not math.isfinite(scale) or scale <= 0:
        raise ControllerError("measurement noise sigma and observed value must be finite; sigma must be > 0")
    if any(not math.isfinite(value) for value in means.values()):
        raise ControllerError("candidate predictions must all be finite")
    keys = sorted(means)
    if prior_weights is None:
        raw_prior = {key: 1.0 for key in keys}
    else:
        if not isinstance(prior_weights, dict) or set(prior_weights) != set(keys):
            raise ControllerError("prior_weights must contain exactly the current candidate IDs")
        try:
            raw_prior = {key: float(Fraction(str(prior_weights[key]))) for key in keys}
        except (TypeError, ValueError, OverflowError) as exc:
            raise ControllerError(f"prior weights must be finite non-negative numbers: {exc}") from exc
        if any(not math.isfinite(value) or value < 0 for value in raw_prior.values()):
            raise ControllerError("prior weights must be finite and non-negative")
        if not any(value > 0 for value in raw_prior.values()):
            raise ControllerError("prior weights must contain at least one positive value")
    total = sum(raw_prior.values())
    prior = {key: raw_prior[key] / total for key in keys}
    log_likelihood = {
        key: -0.5 * ((y - means[key]) / scale) ** 2 - math.log(scale) - 0.5 * math.log(2.0 * math.pi)
        for key in keys
    }
    log_joint = {key: (math.log(prior[key]) + log_likelihood[key]) if prior[key] > 0 else float("-inf")
                 for key in keys}
    peak = max(log_joint.values())
    if not math.isfinite(peak):
        raise ControllerError("Bayesian update has no finite posterior support")
    log_normalizer = peak + math.log(sum(math.exp(value - peak) for value in log_joint.values()))
    posterior = {key: math.exp(log_joint[key] - log_normalizer) if math.isfinite(log_joint[key]) else 0.0
                 for key in keys}
    return {
        "status": "updated", "observation_model": "gaussian_known_sigma",
        "sigma": scale, "observed_value": y,
        "prior": prior, "posterior": posterior,
        "log_likelihood": log_likelihood, "log_evidence": log_normalizer,
        "surviving_hypotheses": [key for key in keys if posterior[key] > 0],
        "rejected_hypotheses": [key for key in keys if posterior[key] == 0],
        "numerical_method": "log_likelihood_plus_log_prior_log_sum_exp",
        "assumption": "Gaussian independent measurement error with externally supplied known sigma",
    }


def _model_revision_proposal(proposal: dict[str, Any], observed_value: str,
                             belief_update: dict[str, Any]) -> dict[str, Any]:
    predictions = proposal.get("predictions", {})
    try:
        observed = float(observed_value)
        residuals = {str(key): observed - float(value) for key, value in predictions.items()}
    except (TypeError, ValueError, OverflowError):
        residuals = {}
    return {
        "status": "requires_independent_review",
        "trigger": "observation_inconsistent_with_all_candidates",
        "observed_value": observed_value,
        "candidate_predictions": dict(predictions) if isinstance(predictions, dict) else {},
        "residuals_observed_minus_predicted": residuals,
        "possible_causes": [
            "measurement_noise_underestimated_or_observation_source_unreliable",
            "omitted_variable_or_missing_interaction",
            "incorrect_functional_form_or_hypothesis_grammar_too_narrow",
            "domain_shift_or_unmodelled_regime_change",
            "data_quality_or_state_normalization_error",
        ],
        "diagnostic_actions": [
            "independently repeat the measurement and verify instrument calibration",
            "check state variables, units, transformations, and source provenance",
            "inspect residual patterns for omitted variables and interactions",
            "propose an expanded hypothesis grammar and evaluate candidates on TRAIN then VALIDATION",
        ],
        "belief_update": belief_update,
        "automatic_adoption": False,
        "candidate_added_automatically": False,
        "sealed_test_accessed": False,
        "validation_gate": "new candidates require independent evaluation; SEALED_TEST remains sealed until explicit finalization",
    }


def _select_admissible_probe(report: dict[str, Any], *, allow_extrapolation: bool) -> dict[str, Any] | None:
    design = report.get("rounds", [{}])[-1].get("probe_design", {})
    ranked = design.get("ranked_alternatives", [])
    if not ranked:
        proposal = design.get("proposal")
        if proposal and proposal.get("is_extrapolation", False) and not allow_extrapolation:
            design["proposal"] = None
            design["status"] = "no_admissible_probe"
            design["reason"] = "The only proposed probe extrapolates beyond the observed training range; explicit allow_extrapolation is required."
            return None
        return proposal
    eligible = [item for item in ranked if allow_extrapolation or not item.get("is_extrapolation", False)]
    if not eligible:
        design["proposal"] = None
        design["status"] = "no_admissible_probe"
        design["reason"] = "All discriminating probes extrapolate beyond the observed training range; explicit allow_extrapolation is required."
        return None
    design["proposal"] = eligible[0]
    design["selection_policy"] = ("maximum expected information gain among admissible in-range probes"
                                  if not allow_extrapolation else
                                  "maximum expected information gain; extrapolation explicitly permitted")
    return eligible[0]


def _analyze(mission: dict[str, Any], cognition_path: Path, round_number: int) -> dict[str, Any]:
    # This is deliberately one analysis round. The controller, not a prewritten
    # feedback list, decides whether/when the next round may occur.
    one_round = _analysis_mission(mission, round_number)
    report = run_discovery_mission(one_round, state_path=cognition_path)
    _select_admissible_probe(report, allow_extrapolation=mission.get("allow_extrapolation", False))
    return report


def start_controller(mission: dict[str, Any], *, controller_path: str | Path) -> dict[str, Any]:
    """Start a mission, produce one proposal, and persist an awaiting state."""
    if not isinstance(mission, dict) or mission.get("schema_version") != 1:
        raise ControllerError("mission must have schema_version=1")
    if "feedback_batches" in mission and mission["feedback_batches"]:
        raise ControllerError("controller mode forbids pre-scripted feedback_batches; submit observations with resume")
    dataset = mission.get("dataset")
    if not isinstance(dataset, dict):
        raise ControllerError("mission.dataset is required")
    three_way = _is_three_way_mission(mission)
    if three_way:
        train_rows, validation_rows, sealed_rows = _validate_three_way_dataset(dataset)
        dataset["holdout_ids"] = list(dataset["validation_ids"])
    elif not isinstance(dataset.get("holdout_ids"), list) or not dataset["holdout_ids"]:
        raise ControllerError("legacy mode requires fixed holdout_ids; prefer TRAIN/VALIDATION/SEALED_TEST for a sealed final test")
    max_rounds = mission.get("controller_max_rounds", 10)
    if type(max_rounds) is not int or not 1 <= max_rounds <= 50:
        raise ControllerError("controller_max_rounds must be an integer in 1..50")
    allow_extrapolation = mission.get("allow_extrapolation", False)
    if type(allow_extrapolation) is not bool:
        raise ControllerError("allow_extrapolation must be boolean")
    clean_mission = json.loads(json.dumps(mission, ensure_ascii=False))
    clean_mission.pop("controller_max_rounds", None)
    clean_mission["feedback_batches"] = []
    path = Path(controller_path)
    if path.exists():
        raise ControllerError(f"controller state already exists: {path}; use a new path or explicit reset")
    holdout_hash = _holdout_fingerprint(clean_mission["dataset"])
    cognition_path = path.with_suffix(path.suffix + ".cognition.json")
    report = _analyze(_analysis_mission(clean_mission, 1), cognition_path, 1)
    proposal = report["rounds"][-1].get("probe_design", {}).get("proposal")
    status = ("round_budget_exhausted" if max_rounds == 1 else
              "awaiting_external_observation" if proposal else "no_discriminating_experiment")
    if max_rounds == 1:
        proposal = None
    state = {
        "schema_version": 1,
        "controller_id": clean_mission.get("mission_id", path.stem),
        "status": status,
        "round": 1,
        "max_rounds": max_rounds,
        "mission": clean_mission,
        "holdout_fingerprint": holdout_hash,
        "protocol_mode": "three_way_sealed" if three_way else "legacy_two_way_validation_only",
        "split_integrity": ({"validation_fingerprint": _rows_fingerprint(validation_rows),
                             "sealed_test_fingerprint": _rows_fingerprint(sealed_rows)} if three_way else None),
        "used_probe_states": [],
        "current_proposal": proposal,
        "last_report": report,
        "hypothesis_signature": _signature(report),
        "belief_state": ({"status": "initialized_uniform",
                          "weights": {key: str(Fraction(1, len(proposal["predictions"])))
                                      for key in proposal.get("predictions", {})}}
                         if proposal and len(proposal.get("predictions", {})) >= 2 else
                         {"status": "not_initialized", "weights": {}}),
        "events": [{"event": "controller_started", "at": _now(),
                    "status": status, "proposal": proposal}],
        "assurance": {
            "external_observation_required": True,
            "controller_never_generates_measurements": True,
            "holdout_policy": ("VALIDATION may repeatedly screen hypotheses; SEALED_TEST is excluded from all interactive rounds and released once only after explicit model lock" if three_way else "legacy two-way mode: holdout is repeatedly consulted validation, not a one-shot final test"),
            "sealed_test_policy": ("one-time post-lock evaluation; no sealed values enter model selection" if three_way else "not configured"),
            "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
            "probe_policy": "out-of-training-range probes are excluded unless allow_extrapolation=true",
            "claim_scope": "bounded hypotheses and finite-domain experiment proposals; no open-world or physical autonomy claimed",
        },
    }
    _write_atomic(path, state)
    return _public_state(state)


def _public_state(state: dict[str, Any]) -> dict[str, Any]:
    return {"controller_id": state["controller_id"], "status": state["status"],
            "round": state["round"], "max_rounds": state["max_rounds"],
            "proposal": state.get("current_proposal"),
            "hypothesis_count": len(state.get("hypothesis_signature", [])),
            "events": len(state.get("events", [])),
            "belief_state": state.get("belief_state", {"status": "not_initialized", "weights": {}}),
            "model_revision_proposal": state.get("model_revision_proposal"),
            "assurance": state["assurance"]}


def controller_status(*, controller_path: str | Path) -> dict[str, Any]:
    path = Path(controller_path)
    if not path.exists():
        raise ControllerError(f"controller state not found: {path}")
    return _public_state(json.loads(path.read_text(encoding="utf-8")))


def resume_controller(observation: dict[str, Any], *, controller_path: str | Path) -> dict[str, Any]:
    """Accept one measured result for the exact proposed state, then reassess."""
    path = Path(controller_path)
    if not path.exists():
        raise ControllerError(f"controller state not found: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("status") != "awaiting_external_observation":
        raise ControllerError(f"controller is not awaiting an observation (status={state.get('status')})")
    if not isinstance(observation, dict):
        raise ControllerError("observation must be an object")
    proposal = state.get("current_proposal") or {}
    proposed_state = proposal.get("state")
    supplied_state = observation.get("state")
    if not isinstance(supplied_state, dict) or set(supplied_state) != set(proposed_state or {}):
        raise ControllerError("observation.state must contain exactly the proposed state variables")
    try:
        normalized = {k: str(Fraction(str(v))) for k, v in supplied_state.items()}
        expected = {k: str(Fraction(str(v))) for k, v in proposed_state.items()}
        value = str(Fraction(str(observation.get("value"))))
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise ControllerError(f"observation contains an invalid exact numeric value: {exc}") from exc
    if normalized != expected:
        raise ControllerError("observation.state does not match the currently proposed experiment state")
    oid = observation.get("id")
    source = observation.get("source")
    if not isinstance(oid, str) or not oid.strip():
        raise ControllerError("observation.id must be a non-empty unique string")
    if not isinstance(source, str) or not source.strip():
        raise ControllerError("observation.source must identify the external measurement source")
    dataset = state["mission"]["dataset"]
    sigma = observation.get("noise_sigma", state["mission"].get("measurement_noise_sigma"))
    prior_weights = state.get("belief_state", {}).get("weights") or None
    if sigma is not None:
        belief_update = _gaussian_belief_update(proposal, value, sigma, prior_weights=(
            prior_weights if isinstance(prior_weights, dict) and set(prior_weights) == set(proposal.get("predictions", {})) else None
        ))
    else:
        belief_update = _deterministic_belief_update(proposal, value)
    existing_ids = {str(row.get("id")) for row in dataset["observations"]}
    if oid in existing_ids:
        raise ControllerError(f"duplicate observation id: {oid}")
    if any(event.get("observation_id") == oid for event in state["events"]):
        raise ControllerError(f"duplicate observation id: {oid}")
    row = {"id": oid, "state": normalized, "value": value, "source": source.strip()}
    dataset["observations"].append(row)
    if state.get("protocol_mode") == "three_way_sealed":
        dataset["train_ids"].append(oid)
    state["used_probe_states"].append(expected)
    remaining_probes = []
    for probe in state["mission"].get("probe_states", []):
        try:
            normalized_probe = {k: str(Fraction(str(v))) for k, v in probe.items()}
        except (ValueError, ZeroDivisionError, TypeError):
            continue
        if normalized_probe not in state["used_probe_states"]:
            remaining_probes.append(probe)
    state["mission"]["probe_states"] = remaining_probes

    if _holdout_fingerprint(dataset) != state["holdout_fingerprint"]:
        raise ControllerError("holdout integrity violation: immutable holdout rows or IDs changed")

    if belief_update["status"] == "model_misspecification_detected":
        revision = _model_revision_proposal(proposal, value, belief_update)
        state["belief_state"] = {"status": "model_misspecification_detected",
                                 "weights": {}, "last_update": belief_update}
        state["model_revision_proposal"] = revision
        state["status"] = "model_misspecification_detected"
        state["current_proposal"] = None
        state["events"].append({"event": "model_misspecification_detected", "at": _now(),
                                "observation_id": oid, "belief_update": belief_update,
                                "model_revision_proposal": revision,
                                "holdout_fingerprint_unchanged": True})
        _write_atomic(path, state)
        return _public_state(state)
    if belief_update["status"] == "updated":
        state["belief_state"] = {"status": "updated", "weights": belief_update["posterior"],
                                 "last_update": belief_update}

    if state["round"] >= state["max_rounds"]:
        state["status"] = "round_budget_exhausted"
        state["current_proposal"] = None
        state["events"].append({"event": "observation_assimilated_at_budget_boundary", "at": _now(),
                                "observation_id": oid, "source": source.strip(),
                                "holdout_fingerprint_unchanged": True})
        _write_atomic(path, state)
        return _public_state(state)

    previous_signature = state.get("hypothesis_signature", [])
    state["round"] += 1
    cognition_path = path.with_suffix(path.suffix + ".cognition.json")
    if not state["mission"].get("probe_states"):
        state["status"] = "no_discriminating_experiment"
        state["current_proposal"] = None
        state["events"].append({"event": "probe_space_exhausted", "at": _now(),
                                "observation_id": oid, "holdout_fingerprint_unchanged": True})
        _write_atomic(path, state)
        return _public_state(state)
    report = _analyze(_analysis_mission(state["mission"], state["round"]), cognition_path, state["round"])
    new_signature = _signature(report)
    old_set, new_set = set(previous_signature), set(new_signature)
    proposal = report["rounds"][-1].get("probe_design", {}).get("proposal")
    if state["round"] >= state["max_rounds"]:
        status = "round_budget_exhausted"
        proposal = None
    elif proposal:
        status = "awaiting_external_observation"
    else:
        status = "no_discriminating_experiment"
    state["status"] = status
    state["current_proposal"] = proposal
    state["last_report"] = report
    state["hypothesis_signature"] = new_signature
    state["events"].append({
        "event": "observation_assimilated", "at": _now(), "observation_id": oid,
        "source": source.strip(), "observed_state": normalized, "observed_value": value,
        "hypothesis_change": {"added": len(new_set - old_set), "removed": len(old_set - new_set),
                              "before": len(old_set), "after": len(new_set)},
        "belief_update": belief_update,
        "next_status": status, "next_proposal": proposal,
        "holdout_fingerprint_unchanged": True,
    })
    _write_atomic(path, state)
    return _public_state(state)


def finalize_controller(*, controller_path: str | Path, code_commit: str) -> dict[str, Any]:
    """Freeze the final model set and release SEALED_TEST once after interactive learning."""
    path = Path(controller_path)
    if not path.exists(): raise ControllerError(f"controller state not found: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("protocol_mode") != "three_way_sealed":
        raise ControllerError("final sealed evaluation requires a three-way controller mission")
    if state.get("finalization") is not None:
        raise ControllerError("controller has already been finalized; sealed evaluation is one-time")
    if state.get("status") == "awaiting_external_observation":
        raise ControllerError("cannot lock a model while a proposed experiment is still awaiting observation")
    if state.get("status") not in {"no_discriminating_experiment", "round_budget_exhausted"}:
        raise ControllerError(f"controller cannot be finalized from status={state.get('status')}")
    if not isinstance(code_commit, str) or len(code_commit) != 40 or any(ch not in "0123456789abcdefABCDEF" for ch in code_commit):
        raise ControllerError("code_commit must be a full 40-character Git SHA")
    mission, dataset = state["mission"], state["mission"]["dataset"]
    train, validation, sealed = _validate_three_way_dataset(dataset)
    integrity = state["split_integrity"]
    if _rows_fingerprint(validation) != integrity["validation_fingerprint"]:
        raise ControllerError("VALIDATION integrity violation; refusing final model lock")
    if _rows_fingerprint(sealed) != integrity["sealed_test_fingerprint"]:
        raise ControllerError("SEALED_TEST integrity violation; refusing to unseal")
    report = state["last_report"]
    survivors = report.get("rounds", [{}])[-1].get("survivors", [])
    if report.get("search_complete") is not True or not survivors:
        result = {"status": "sealed_test_blocked_incomplete_or_empty_candidate_manifest",
                  "candidate_manifest_complete": report.get("search_complete") is True,
                  "candidate_count": len(survivors), "sealed_test_opened": False}
        state["finalization"] = result
        state["events"].append({"event": "finalization_blocked", "at": _now(), **result})
        _write_atomic(path, state)
        return {**_public_state(state), "finalization": result}
    candidates_by_id, candidate_manifest = {}, []
    for candidate in survivors:
        signature = _canonical({"generated_features": sorted(candidate.get("generated_features", [])),
                                 "coefficients": sorted((str(k), str(v)) for k, v in candidate.get("coefficients", {}).items())})
        cid = hashlib.sha256(signature.encode("utf-8")).hexdigest()
        candidate_manifest.append({"candidate_id": cid, "generated_features": list(candidate.get("generated_features", [])),
                                   "coefficients": dict(candidate.get("coefficients", {}))})
        candidates_by_id[cid] = candidate
    freeze_path, unseal_path = path.with_name(path.name + ".freeze.json"), path.with_name(path.name + ".unseal.json")
    split_manifest = build_split_manifest(train, validation, sealed)
    configuration = {"algorithm": "interactive_cognitive_controller.three_way.v1",
                     "controller_id": state["controller_id"], "round": state["round"],
                     "code_commit": code_commit, "train_ids": [r["id"] for r in train],
                     "validation_ids": [r["id"] for r in validation],
                     "sealed_test_ids": [r["id"] for r in sealed],
                     "hypothesis_signature": state.get("hypothesis_signature", [])}
    freeze = freeze_experiment(split_manifest, candidate_manifest, configuration, code_commit, freeze_path,
                               selection_observation_ids=configuration["train_ids"] + configuration["validation_ids"])
    released, unseal = unseal_sealed_test(freeze_path, train, validation, sealed, unseal_path,
                                          candidate_manifest=candidate_manifest, configuration=configuration,
                                          code_commit=code_commit)
    results = []
    for frozen in candidate_manifest:
        candidate = candidates_by_id[frozen["candidate_id"]]
        predictions = []
        for observation in released:
            values = {name: _frac(value) for name, value in observation["state"].items()}
            expanded = dict(values)
            for feature in _grammar(dataset["variables"], mission.get("allow_ratio", True)):
                value = _value(feature, values)
                if value is not None: expanded[_name(feature)] = value
            predicted = _predict_survivor(candidate, expanded)
            observed = _frac(observation["value"])
            predictions.append({"observation_id": observation["id"], "predicted": str(predicted) if predicted is not None else None,
                                 "observed": str(observed), "match": predicted is not None and predicted == observed})
        results.append({"candidate_id": frozen["candidate_id"], "predictions": predictions,
                        "sealed_test_pass": all(row["match"] for row in predictions)})
    passed = sum(item["sealed_test_pass"] for item in results)
    result = {"status": "sealed_test_all_frozen_candidates_passed" if passed == len(results) else
              "sealed_test_no_frozen_candidate_passed" if passed == 0 else "sealed_test_mixed_results",
              "candidate_manifest": candidate_manifest, "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
              "candidate_manifest_complete": True, "candidate_count": len(candidate_manifest), "pass_count": passed,
              "sealed_test_opened": True, "sealed_test_role": "FINAL_EVALUATION_ONLY_NOT_FOR_SELECTION",
              "candidate_results": results, "freeze_record": freeze, "unseal_record": unseal,
              "blindness_status": "NOT_INDEPENDENTLY_BLINDED"}
    state["finalization"] = result
    state["status"] = "sealed_test_evaluated"
    state["current_proposal"] = None
    state["events"].append({"event": "sealed_test_evaluated_once", "at": _now(), "candidate_count": len(candidate_manifest),
                            "pass_count": passed, "freeze_sha256": freeze["freeze_sha256"],
                            "unseal_sha256": unseal["unseal_sha256"]})
    _write_atomic(path, state)
    return {**_public_state(state), "finalization": result}

