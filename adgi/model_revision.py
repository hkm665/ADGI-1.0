"""Bounded, auditable revision of competing affine hypotheses.

Revision proposes nearby candidate equations from an explicit finite edit set,
then filters them against supplied observations. It is not open-ended theory
formation: every edit, assumption, and limitation is reported.
"""
from __future__ import annotations
import argparse, json
from fractions import Fraction
from pathlib import Path
from typing import Any
from .relation_reasoning import _frac, RelationReasoningError
from .cognition import CognitiveStateStore


def _parse_model(model: dict[str, Any], variables: list[str]) -> dict[str, Any]:
    if not isinstance(model, dict) or not isinstance(model.get("coefficients"), dict):
        raise RelationReasoningError("each model requires a coefficients object")
    if set(model["coefficients"]) - set(variables):
        raise RelationReasoningError("model contains undeclared variables")
    mid = model.get("id")
    if not isinstance(mid, str) or not mid.strip():
        raise RelationReasoningError("model id must be a non-empty string")
    return {"id": mid, "coefficients": {v: _frac(model["coefficients"].get(v, 0)) for v in variables},
            "constant": _frac(model.get("constant", 0))}


def _predict(model: dict[str, Any], state: dict[str, Any]) -> Fraction:
    return model["constant"] + sum(model["coefficients"][v] * state[v] for v in model["coefficients"])


def _key(model: dict[str, Any]) -> tuple:
    return tuple((v, model["coefficients"][v]) for v in sorted(model["coefficients"])) + (("constant", model["constant"]),)


def _render(model: dict[str, Any]) -> dict[str, Any]:
    return {"id": model["id"], "coefficients": {k: str(v) for k, v in model["coefficients"].items()},
            "constant": str(model["constant"])}


def revise_model_set(dataset: dict[str, Any], observations: list[dict[str, Any]],
                     edit_steps: list[Any] | None = None, max_candidates: int = 500) -> dict[str, Any]:
    if not isinstance(dataset, dict):
        raise RelationReasoningError("dataset must be an object")
    variables, raw_models = dataset.get("variables"), dataset.get("models")
    if not isinstance(variables, list) or not variables or len(set(variables)) != len(variables) or not all(isinstance(v, str) and v for v in variables):
        raise RelationReasoningError("variables must be unique non-empty names")
    if not isinstance(raw_models, list) or not raw_models:
        raise RelationReasoningError("at least one seed model is required")
    seeds = [_parse_model(m, variables) for m in raw_models]
    if len({m['id'] for m in seeds}) != len(seeds):
        raise RelationReasoningError("model ids must be unique")
    if not isinstance(observations, list) or not observations:
        raise RelationReasoningError("at least one explicit observation is required")
    parsed_obs = []
    seen_obs = set()
    for i, obs in enumerate(observations):
        if not isinstance(obs, dict): raise RelationReasoningError(f"observations[{i}] must be an object")
        oid, state = obs.get("id", f"obs_{i+1}"), obs.get("state")
        if not isinstance(oid, str) or not oid.strip() or oid in seen_obs: raise RelationReasoningError("observation ids must be unique non-empty strings")
        if not isinstance(state, dict) or set(state) != set(variables): raise RelationReasoningError(f"observation {oid} state must contain exactly the declared variables")
        if not isinstance(obs.get("source"), str) or not obs["source"].strip(): raise RelationReasoningError(f"observation {oid} requires a source")
        parsed_state = {v: _frac(state[v]) for v in variables}
        parsed_obs.append({"id": oid, "state": parsed_state, "value": _frac(obs.get("value")), "source": obs["source"]})
        seen_obs.add(oid)
    steps = [_frac(x) for x in (edit_steps if edit_steps is not None else [-1, 1])]
    if not steps or Fraction(0) in steps or len(set(steps)) != len(steps):
        raise RelationReasoningError("edit_steps must be unique non-zero rational deltas")
    if not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or max_candidates < len(seeds) or max_candidates > 10000:
        raise RelationReasoningError("max_candidates must be an integer between seed count and 10000")

    generated = list(seeds)
    edits = []
    for seed in seeds:
        for parameter in [*(f"coefficient:{v}" for v in variables), "constant"]:
            for delta in steps:
                candidate = {"id": f"{seed['id']}__{parameter.replace(':','_')}__{str(delta).replace('/','_')}",
                             "coefficients": dict(seed["coefficients"]), "constant": seed["constant"]}
                if parameter == "constant": candidate["constant"] += delta
                else: candidate["coefficients"][parameter.split(":", 1)[1]] += delta
                generated.append(candidate)
                edits.append({"from_model": seed["id"], "parameter": parameter, "delta": str(delta), "candidate_id": candidate["id"]})
                if len(generated) >= max_candidates: break
            if len(generated) >= max_candidates: break
        if len(generated) >= max_candidates: break

    consistent, rejected = [], []
    for model in generated:
        mismatches = []
        for obs in parsed_obs:
            predicted = _predict(model, obs["state"])
            if predicted != obs["value"]:
                mismatches.append({"observation_id": obs["id"], "predicted": str(predicted), "observed": str(obs["value"])})
        if mismatches: rejected.append({"model": _render(model), "mismatches": mismatches})
        else: consistent.append(model)

    # Merge only algebraically identical affine functions, not merely models
    # that happen to agree on the supplied finite observations.
    merged: dict[tuple, list[str]] = {}
    for model in consistent: merged.setdefault(_key(model), []).append(model["id"])
    groups = [{"canonical_model": _render(next(m for m in consistent if _key(m) == key)),
               "equivalent_model_ids": sorted(ids)} for key, ids in merged.items()]
    status = "no_consistent_candidate" if not consistent else ("single_equivalence_class" if len(groups) == 1 else "multiple_competing_classes")
    return {"status": status, "seed_model_count": len(seeds), "generated_candidate_count": len(generated),
            "consistent_candidate_count": len(consistent), "rejected_candidate_count": len(rejected),
            "consistent_equivalence_classes": groups, "rejected_candidates": rejected,
            "observations_used": [{"id": o["id"], "state": {k: str(v) for k,v in o["state"].items()},
                                   "value": str(o["value"]), "source": o["source"]} for o in parsed_obs],
            "edit_space": {"parameter_edits": "one coefficient or intercept at a time", "deltas": [str(x) for x in steps],
                           "max_candidates": max_candidates},
            "provenance": {"method": "bounded_single_parameter_affine_revision", "observation_ids": [o["id"] for o in parsed_obs]},
            "assumptions": ["Each hypothesis is a deterministic affine function over the declared variables.",
                            "Candidate revisions change exactly one coefficient or intercept by one declared delta."],
            "limitations": ["This finite edit set can miss the correct model.",
                             "Consistency with supplied observations is not proof of global truth or causality.",
                             "Equivalent classes are merged only when affine coefficients are exactly identical.",
                             "Observations are attributed to supplied sources and are not independently authenticated."]}



def record_revision_in_ledger(result: dict[str, Any], ledger_path: str | Path,
                              parent_claim_ids: list[str] | None = None) -> dict[str, Any]:
    """Record supplied observations and candidate revisions as auditable claims."""
    if not isinstance(result, dict) or "observations_used" not in result or "consistent_equivalence_classes" not in result:
        raise RelationReasoningError("result is not a model-revision result")
    parents = list(parent_claim_ids or [])
    store = CognitiveStateStore(ledger_path)
    evidence_ids = []
    for obs in result["observations_used"]:
        evidence_id = f"alpha18.{obs['id']}"
        if evidence_id not in store.data["evidence"]:
            content = json.dumps(obs, ensure_ascii=False, sort_keys=True)
            store.add_evidence(evidence_id, content, obs["source"], f"observation:{obs['id']}")
        evidence_ids.append(evidence_id)
    recorded = []
    for index, group in enumerate(result["consistent_equivalence_classes"], start=1):
        model = group["canonical_model"]
        claim_id = f"alpha18.model_revision.{index}"
        if claim_id not in store.data["claims"]:
            content = "Candidate revised affine model: " + json.dumps(model, ensure_ascii=False, sort_keys=True)
            store.add_claim(claim_id, content, evidence_ids=evidence_ids, depends_on=parents)
        recorded.append(claim_id)
    return {"claim_ids": recorded, "evidence_ids": evidence_ids, "ledger_summary": store.summary(),
            "status": "candidate_claims_recorded_not_validated"}


def main() -> None:
    p = argparse.ArgumentParser(description="Bounded affine hypothesis revision")
    p.add_argument("dataset"); p.add_argument("observations")
    p.add_argument("--output", default="artifacts/alpha18_model_revision.json")
    p.add_argument("--deltas", nargs="*", default=["-1", "1"])
    p.add_argument("--max-candidates", type=int, default=500)
    p.add_argument("--ledger", help="optional cognitive ledger path for candidate/evidence records")
    p.add_argument("--depends-on", nargs="*", default=[], help="existing claim IDs required by revised candidates")
    args = p.parse_args()
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    observations = json.loads(Path(args.observations).read_text(encoding="utf-8"))
    result = revise_model_set(dataset, observations, args.deltas, args.max_candidates)
    if args.ledger:
        result["ledger_record"] = record_revision_in_ledger(result, args.ledger, args.depends_on)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
