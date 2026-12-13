"""Bounded multi-parameter and piecewise-affine model-structure revision.

This module expands a declared affine hypothesis family in two explicit ways:
(1) jointly edit multiple coefficients/intercept parameters, and
(2) construct one-threshold, two-branch piecewise-affine candidates.
All arithmetic is exact. A finite candidate search is not open-ended theory
formation and finite observations do not establish global truth.
"""
from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from .relation_reasoning import _frac, RelationReasoningError


def _validate_dataset(dataset: dict[str, Any], observations: list[dict[str, Any]]):
    if not isinstance(dataset, dict):
        raise RelationReasoningError("dataset must be an object")
    variables = dataset.get("variables")
    raw_models = dataset.get("models")
    if (not isinstance(variables, list) or not variables
            or any(not isinstance(v, str) or not v for v in variables)
            or len(set(variables)) != len(variables)):
        raise RelationReasoningError("variables must be unique non-empty names")
    if not isinstance(raw_models, list) or not raw_models:
        raise RelationReasoningError("at least one seed affine model is required")
    models = []
    ids = set()
    for i, raw in enumerate(raw_models):
        if not isinstance(raw, dict) or not isinstance(raw.get("coefficients"), dict):
            raise RelationReasoningError(f"models[{i}] requires coefficients")
        mid = raw.get("id")
        if not isinstance(mid, str) or not mid.strip() or mid in ids:
            raise RelationReasoningError("seed model ids must be unique non-empty strings")
        if set(raw["coefficients"]) - set(variables):
            raise RelationReasoningError(f"models[{i}] contains undeclared variables")
        ids.add(mid)
        models.append({"id": mid,
                       "coefficients": {v: _frac(raw["coefficients"].get(v, 0)) for v in variables},
                       "constant": _frac(raw.get("constant", 0))})
    if not isinstance(observations, list) or not observations:
        raise RelationReasoningError("at least one observation is required")
    parsed = []
    obs_ids = set()
    for i, obs in enumerate(observations):
        if not isinstance(obs, dict):
            raise RelationReasoningError(f"observations[{i}] must be an object")
        oid = obs.get("id", f"obs_{i+1}")
        state = obs.get("state")
        if not isinstance(oid, str) or not oid.strip() or oid in obs_ids:
            raise RelationReasoningError("observation ids must be unique non-empty strings")
        if not isinstance(state, dict) or set(state) != set(variables):
            raise RelationReasoningError(f"observation {oid} must contain exactly the declared variables")
        source = obs.get("source")
        if not isinstance(source, str) or not source.strip():
            raise RelationReasoningError(f"observation {oid} requires a source")
        parsed.append({"id": oid, "state": {v: _frac(state[v]) for v in variables},
                       "value": _frac(obs.get("value")), "source": source})
        obs_ids.add(oid)
    return variables, models, parsed


def _affine_key(model: dict[str, Any]) -> tuple:
    return tuple((v, model["coefficients"][v]) for v in sorted(model["coefficients"])) + (("constant", model["constant"]),)


def _affine_value(model: dict[str, Any], state: dict[str, Fraction]) -> Fraction:
    return model["constant"] + sum(model["coefficients"][v] * state[v] for v in model["coefficients"])


def _predict(model: dict[str, Any], state: dict[str, Fraction]) -> Fraction:
    if model["kind"] == "affine":
        return _affine_value(model, state)
    branch = model["lower"] if state[model["split_variable"]] <= model["threshold"] else model["upper"]
    return _affine_value(branch, state)


def _render_affine(model: dict[str, Any]) -> dict[str, Any]:
    return {"id": model["id"], "kind": "affine",
            "coefficients": {k: str(v) for k, v in model["coefficients"].items()},
            "constant": str(model["constant"])}


def _render(model: dict[str, Any]) -> dict[str, Any]:
    if model["kind"] == "affine":
        return _render_affine(model)
    return {"id": model["id"], "kind": "piecewise_affine",
            "split_variable": model["split_variable"], "operator": "<=",
            "threshold": str(model["threshold"]),
            "lower": _render_affine(model["lower"]),
            "upper": _render_affine(model["upper"])}


def revise_model_structure(dataset: dict[str, Any], observations: list[dict[str, Any]],
                           edit_deltas: list[Any] | None = None,
                           max_joint_edits: int = 2,
                           max_candidates: int = 1000,
                           include_piecewise: bool = True,
                           max_piecewise_candidates: int = 250) -> dict[str, Any]:
    variables, seeds, obs = _validate_dataset(dataset, observations)
    if not isinstance(max_joint_edits, int) or isinstance(max_joint_edits, bool) or max_joint_edits < 1 or max_joint_edits > 4:
        raise RelationReasoningError("max_joint_edits must be an integer from 1 to 4")
    if not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or max_candidates < len(seeds) or max_candidates > 10000:
        raise RelationReasoningError("max_candidates must be between seed count and 10000")
    if not isinstance(max_piecewise_candidates, int) or isinstance(max_piecewise_candidates, bool) or max_piecewise_candidates < 0 or max_piecewise_candidates > 5000:
        raise RelationReasoningError("max_piecewise_candidates must be between 0 and 5000")
    if not isinstance(include_piecewise, bool):
        raise RelationReasoningError("include_piecewise must be boolean")
    deltas = [_frac(x) for x in (edit_deltas if edit_deltas is not None else [-1, 1])]
    if not deltas or Fraction(0) in deltas or len(set(deltas)) != len(deltas):
        raise RelationReasoningError("edit_deltas must be unique non-zero rational values")

    affine_candidates = list(seeds)
    edit_log = []
    parameter_names = [f"coefficient:{v}" for v in variables] + ["constant"]
    for seed in seeds:
        for count in range(1, min(max_joint_edits, len(parameter_names)) + 1):
            for selected in itertools.combinations(parameter_names, count):
                for chosen_deltas in itertools.product(deltas, repeat=count):
                    if len(affine_candidates) >= max_candidates:
                        break
                    candidate = {"id": seed["id"] + "__joint__" + "__".join(
                                    p.replace(":", "_") + "_" + str(d).replace("/", "_")
                                    for p, d in zip(selected, chosen_deltas)),
                                 "coefficients": dict(seed["coefficients"]), "constant": seed["constant"]}
                    for parameter, delta in zip(selected, chosen_deltas):
                        if parameter == "constant":
                            candidate["constant"] += delta
                        else:
                            candidate["coefficients"][parameter.split(":", 1)[1]] += delta
                    affine_candidates.append(candidate)
                    edit_log.append({"from_model": seed["id"], "parameters": list(selected),
                                     "deltas": [str(d) for d in chosen_deltas], "candidate_id": candidate["id"]})
                if len(affine_candidates) >= max_candidates:
                    break
            if len(affine_candidates) >= max_candidates:
                break
        if len(affine_candidates) >= max_candidates:
            break

    candidates: list[dict[str, Any]] = [{"kind": "affine", **m} for m in affine_candidates]
    piecewise_generated = 0
    thresholds = []
    if include_piecewise and max_piecewise_candidates:
        for variable in variables:
            values = sorted({o["state"][variable] for o in obs})
            thresholds.extend((variable, (a + b) / 2) for a, b in zip(values, values[1:]))
        # Pair distinct affine functions across each observed split. The bounded
        # pair enumeration deliberately stops at the caller's explicit cap.
        seen_piecewise = set()
        for variable, threshold in thresholds:
            for lower in affine_candidates:
                for upper in affine_candidates:
                    if _affine_key(lower) == _affine_key(upper):
                        continue
                    signature = (variable, threshold, _affine_key(lower), _affine_key(upper))
                    if signature in seen_piecewise:
                        continue
                    seen_piecewise.add(signature)
                    pid = f"piece_{variable}_{str(threshold).replace('/', '_')}_{piecewise_generated+1}"
                    candidates.append({"kind": "piecewise_affine", "id": pid,
                                       "split_variable": variable, "threshold": threshold,
                                       "lower": lower, "upper": upper})
                    piecewise_generated += 1
                    if piecewise_generated >= max_piecewise_candidates:
                        break
                if piecewise_generated >= max_piecewise_candidates:
                    break
            if piecewise_generated >= max_piecewise_candidates:
                break

    consistent, rejected = [], []
    for model in candidates:
        mismatches = []
        for observation in obs:
            predicted = _predict(model, observation["state"])
            if predicted != observation["value"]:
                mismatches.append({"observation_id": observation["id"],
                                   "predicted": str(predicted), "observed": str(observation["value"])})
        if mismatches:
            rejected.append({"model": _render(model), "mismatches": mismatches})
        else:
            # Transparent proxy: count active coefficients plus structural terms.
            if model["kind"] == "affine":
                complexity = sum(bool(v) for v in model["coefficients"].values()) + 1
            else:
                complexity = (sum(bool(v) for v in model["lower"]["coefficients"].values())
                              + sum(bool(v) for v in model["upper"]["coefficients"].values()) + 4)
            consistent.append({"model": _render(model), "complexity_score": complexity})
    consistent.sort(key=lambda item: (item["complexity_score"], item["model"]["id"]))
    status = "no_consistent_candidate" if not consistent else "consistent_candidates_found"
    return {"status": status,
            "generated_candidate_count": len(candidates),
            "affine_candidate_count": len(affine_candidates),
            "piecewise_candidate_count": piecewise_generated,
            "consistent_candidate_count": len(consistent),
            "rejected_candidate_count": len(rejected),
            "consistent_candidates_ranked": consistent,
            "rejected_candidates": rejected,
            "edit_log": edit_log,
            "search_space": {"max_joint_edits": max_joint_edits,
                             "edit_deltas": [str(d) for d in deltas],
                             "piecewise_thresholds": [{"variable": v, "threshold": str(t)} for v, t in thresholds],
                             "max_candidates": max_candidates,
                             "max_piecewise_candidates": max_piecewise_candidates},
            "provenance": {"method": "bounded_joint_affine_and_one_threshold_piecewise_revision",
                           "observation_ids": [o["id"] for o in obs],
                           "observation_sources": sorted({o["source"] for o in obs})},
            "assumptions": ["Each candidate is deterministic over the declared variables.",
                            "Piecewise candidates have exactly one declared-variable threshold and two affine branches.",
                            "All comparisons use exact rational arithmetic."],
            "limitations": ["The candidate family and search caps are finite and may omit the correct structure.",
                            "Complexity score is an explicit heuristic proxy, not a statistically calibrated model-selection criterion.",
                            "Consistency on supplied observations does not prove global truth, causality, or extrapolation validity.",
                            "Observation source labels are supplied by the caller and are not independently authenticated."]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded joint and piecewise-affine model structure revision")
    parser.add_argument("dataset")
    parser.add_argument("observations")
    parser.add_argument("--output", default="artifacts/alpha19_structure_revision.json")
    parser.add_argument("--deltas", nargs="*", default=["-1", "1"])
    parser.add_argument("--max-joint-edits", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=1000)
    parser.add_argument("--no-piecewise", action="store_true")
    parser.add_argument("--max-piecewise-candidates", type=int, default=250)
    args = parser.parse_args()
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    observations = json.loads(Path(args.observations).read_text(encoding="utf-8"))
    result = revise_model_structure(dataset, observations, args.deltas, args.max_joint_edits,
                                    args.max_candidates, not args.no_piecewise,
                                    args.max_piecewise_candidates)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "generated_candidate_count": result["generated_candidate_count"],
                      "consistent_candidate_count": result["consistent_candidate_count"],
                      "output": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
