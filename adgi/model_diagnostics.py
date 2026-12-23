"""Transparent complexity, equivalence and disagreement diagnostics.

This module does not select a true model. Complexity is a declared engineering
preference; equivalence is only over the supplied finite probe states.
"""
from __future__ import annotations
from fractions import Fraction
from typing import Any
from .relation_reasoning import _frac, RelationReasoningError


def _predict(model: dict[str, Any], state: dict[str, Any]) -> Fraction:
    if model.get("kind", "affine") != "affine":
        raise RelationReasoningError("model_diagnostics currently supports affine candidate records only")
    coeffs = model.get("coefficients")
    if not isinstance(coeffs, dict):
        raise RelationReasoningError("candidate coefficients must be an object")
    total = _frac(model.get("constant", 0))
    for name, coeff in coeffs.items():
        if name not in state:
            raise RelationReasoningError(f"probe state missing variable: {name}")
        total += _frac(coeff) * _frac(state[name])
    return total


def _complexity(model: dict[str, Any]) -> dict[str, Any]:
    coeffs = model.get("coefficients", {})
    active = sorted(k for k, v in coeffs.items() if _frac(v) != 0)
    return {"active_term_count": len(active), "constant_term_count": int(_frac(model.get("constant", 0)) != 0),
            "complexity_score": len(active) + int(_frac(model.get("constant", 0)) != 0),
            "active_terms": active,
            "redundant_zero_terms": sorted(k for k, v in coeffs.items() if _frac(v) == 0)}


def analyze_competitors(candidates: list[dict[str, Any]], probe_states: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if not isinstance(candidates, list) or not candidates:
        raise RelationReasoningError("at least one candidate model is required")
    ids = [m.get("id") for m in candidates]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise RelationReasoningError("candidate model IDs must be unique non-empty strings")
    probes = probe_states or []
    if not isinstance(probes, list) or any(not isinstance(s, dict) or not s for s in probes):
        raise RelationReasoningError("probe_states must be a list of non-empty state objects")

    ranked = []
    signatures: dict[tuple[str, ...], list[str]] = {}
    for model in candidates:
        c = _complexity(model)
        predictions = [_predict(model, state) for state in probes]
        signature = tuple(map(str, predictions))
        if probes:
            signatures.setdefault(signature, []).append(model["id"])
        ranked.append({"model_id": model["id"], **c,
                       "probe_predictions": [str(v) for v in predictions]})
    ranked.sort(key=lambda x: (x["complexity_score"], x["model_id"]))

    equivalence_groups = []
    if probes:
        equivalence_groups = [{"model_ids": group, "scope": "supplied_probe_states_only"}
                              for group in signatures.values() if len(group) > 1]
    distinguishing = None
    if len(candidates) > 1 and probes:
        best = None
        for index, state in enumerate(probes):
            values = [_predict(m, state) for m in candidates]
            spread = max(values) - min(values)
            item = {"probe_index": index, "state": state, "prediction_spread": str(spread),
                    "predictions": {m["id"]: str(v) for m, v in zip(candidates, values)}}
            if best is None or spread > best["_spread"]:
                best = {**item, "_spread": spread}
        if best is not None:
            best.pop("_spread")
            distinguishing = best if _frac(best["prediction_spread"]) > 0 else None

    return {"status": "diagnosed", "candidate_count": len(candidates),
            "complexity_policy": "count non-zero variable terms plus a non-zero constant; lower score is a ranking preference, not truth probability",
            "complexity_ranking": ranked,
            "equivalence_groups": equivalence_groups,
            "equivalence_scope": "finite supplied probe states; absence of a group does not prove global non-equivalence",
            "most_distinguishing_probe": distinguishing,
            "probe_count": len(probes),
            "truth_selection": "not_performed",
            "limitations": ["Complexity score is a simple transparent proxy, not a universal measure of model complexity.",
                "Equivalent predictions on supplied probes do not establish mathematical equivalence.",
                "The maximum prediction spread is not information gain or a probability.",
                "Probe states must be independently chosen and physically admissible by the caller."]}
