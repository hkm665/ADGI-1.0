"""Resumable, evidence-gated controller for bounded discovery missions.

Unlike a scripted feedback_batches list, this controller stops at every proposed
experiment and requires an explicitly supplied external observation before it
can update its model. It is not an autonomous physical-world agent.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from .autonomous_discovery import run_discovery_mission, DiscoveryMissionError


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


def _holdout_fingerprint(dataset: dict[str, Any]) -> str:
    ids = set(dataset["holdout_ids"])
    rows = [row for row in dataset["observations"] if row.get("id") in ids]
    return hashlib.sha256(_canonical({"ids": dataset["holdout_ids"], "rows": rows}).encode("utf-8")).hexdigest()


def _signature(report: dict[str, Any]) -> list[str]:
    survivors = report.get("rounds", [{}])[-1].get("survivors", [])
    return sorted(_canonical({k: item.get(k) for k in ("generated_features", "coefficients")})
                  for item in survivors)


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
    design["selection_policy"] = ("maximum prediction spread among admissible in-range probes"
                                  if not allow_extrapolation else
                                  "maximum prediction spread; extrapolation explicitly permitted")
    return eligible[0]


def _analyze(mission: dict[str, Any], cognition_path: Path, round_number: int) -> dict[str, Any]:
    # This is deliberately one analysis round. The controller, not a prewritten
    # feedback list, decides whether/when the next round may occur.
    one_round = json.loads(json.dumps(mission, ensure_ascii=False))
    one_round["feedback_batches"] = []
    one_round["mission_id"] = f"{mission.get('mission_id', 'mission')}:controller-round:{round_number}"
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
    if not isinstance(dataset, dict) or not isinstance(dataset.get("holdout_ids"), list):
        raise ControllerError("mission.dataset with fixed holdout_ids is required")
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
    report = _analyze(clean_mission, cognition_path, 1)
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
        "used_probe_states": [],
        "current_proposal": proposal,
        "last_report": report,
        "hypothesis_signature": _signature(report),
        "events": [{"event": "controller_started", "at": _now(),
                    "status": status, "proposal": proposal}],
        "assurance": {
            "external_observation_required": True,
            "controller_never_generates_measurements": True,
            "holdout_policy": "original holdout IDs and rows are immutable; controller feedback is training-only; this repeatedly consulted holdout is a model-selection validation set, not a one-shot final test",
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
    existing_ids = {str(row.get("id")) for row in dataset["observations"]}
    if oid in existing_ids:
        raise ControllerError(f"duplicate observation id: {oid}")
    if any(event.get("observation_id") == oid for event in state["events"]):
        raise ControllerError(f"duplicate observation id: {oid}")
    row = {"id": oid, "state": normalized, "value": value, "source": source.strip()}
    dataset["observations"].append(row)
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
    report = _analyze(state["mission"], cognition_path, state["round"])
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
        "next_status": status, "next_proposal": proposal,
        "holdout_fingerprint_unchanged": True,
    })
    _write_atomic(path, state)
    return _public_state(state)
