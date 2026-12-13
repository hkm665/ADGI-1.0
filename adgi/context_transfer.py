"""Bounded, evidence-aware transfer assessment between declared contexts.

This is a conservative compatibility checker, not an open-world transfer learner.
It separates semantic/units compatibility, structural compatibility and parameter
portability, then tests the source model against caller-supplied target observations.
"""
from __future__ import annotations
import argparse
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from .relation_reasoning import RelationReasoningError, _frac
from .representation_reconstruction import _rref


def assess_context_transfer(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise RelationReasoningError("input must be an object")
    source, target = data.get("source_context"), data.get("target_context")
    mapping, model, observations = data.get("variable_mapping"), data.get("source_model"), data.get("target_observations")
    if not all(isinstance(x, dict) for x in (source, target, model)):
        raise RelationReasoningError("source_context, target_context and source_model must be objects")
    sv, tv = source.get("variables"), target.get("variables")
    if not isinstance(sv, dict) or not sv or not isinstance(tv, dict) or not tv:
        raise RelationReasoningError("each context requires a non-empty variables object")
    if not isinstance(mapping, dict) or set(mapping) != set(sv) or set(mapping.values()) != set(tv):
        raise RelationReasoningError("variable_mapping must map every source variable bijectively to target variables")
    issues = []
    for sname, tname in mapping.items():
        a, b = sv[sname], tv[tname]
        if not isinstance(a, dict) or not isinstance(b, dict):
            raise RelationReasoningError("variable descriptors must be objects")
        if not a.get("meaning") or not b.get("meaning"):
            issues.append({"type": "missing_semantics", "source": sname, "target": tname})
        elif a["meaning"] != b["meaning"]:
            issues.append({"type": "semantic_mismatch", "source": sname, "target": tname, "source_meaning": a["meaning"], "target_meaning": b["meaning"]})
        if not a.get("unit") or not b.get("unit"):
            issues.append({"type": "missing_unit", "source": sname, "target": tname})
        elif a["unit"] != b["unit"]:
            issues.append({"type": "unit_mismatch", "source": sname, "target": tname, "source_unit": a["unit"], "target_unit": b["unit"]})
    if issues:
        return {"status": "rejected_incompatible_context", "transfer_allowed": False, "compatibility_issues": issues,
                "parameter_status": "not_assessed", "target_evaluation": [],
                "limitations": ["No automatic semantic inference or unit conversion is attempted.", "Matching labels do not establish matching mechanisms."]}

    coefficients = model.get("coefficients")
    intercept = model.get("intercept", 0)
    if not isinstance(coefficients, dict) or set(coefficients) != set(sv):
        raise RelationReasoningError("source_model.coefficients must define every source variable")
    coeff = {mapping[k]: _frac(v) for k, v in coefficients.items()}
    intercept = _frac(intercept)
    if not isinstance(observations, list) or not observations:
        return {"status": "conditional_insufficient_target_evidence", "transfer_allowed": True,
                "parameter_status": "unverified", "compatibility_issues": [], "target_evaluation": [],
                "source_model_mapped": {"coefficients": {k: str(v) for k, v in coeff.items()}, "intercept": str(intercept)},
                "limitations": ["Structural compatibility is only a declared metadata check.", "No target observations were supplied; parameter portability remains unknown."]}
    checks = []
    for i, obs in enumerate(observations):
        if not isinstance(obs, dict) or not isinstance(obs.get("state"), dict) or set(obs["state"]) != set(tv):
            raise RelationReasoningError(f"target_observations[{i}] must provide exactly the target variables")
        state = {k: _frac(v) for k, v in obs["state"].items()}
        observed = _frac(obs.get("value"))
        predicted = intercept + sum(coeff[k] * state[k] for k in tv)
        checks.append({"id": obs.get("id", f"target_{i+1}"), "predicted": str(predicted), "observed": str(observed), "match": predicted == observed})
    matches = sum(c["match"] for c in checks)
    all_match = matches == len(checks)
    status = "conditional_source_parameters_match_target_sample" if all_match else "conditional_structure_may_transfer_parameters_not_portable"
    return {"status": status, "transfer_allowed": True, "compatibility_issues": [],
            "parameter_status": "matched_on_supplied_sample" if all_match else "rejected_for_direct_portability",
            "target_evaluation": checks, "target_match_count": matches, "target_observation_count": len(checks),
            "source_model_mapped": {"coefficients": {k: str(v) for k, v in coeff.items()}, "intercept": str(intercept)},
            "interpretation": "A mismatch rejects direct parameter reuse; it does not by itself reject the equation form or establish a replacement mechanism.",
            "limitations": ["A finite target sample cannot establish global transfer validity.", "The module does not infer causal mechanisms or discover arbitrary variable mappings.", "Context and semantic descriptors are caller-declared and unauthenticated."]}


def main():
    p = argparse.ArgumentParser(description="Conservative ADGI context-transfer assessment")
    p.add_argument("dataset"); p.add_argument("--output", default="artifacts/alpha22_context_transfer.json")
    args = p.parse_args()
    result = assess_context_transfer(json.loads(Path(args.dataset).read_text(encoding="utf-8")))
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "transfer_allowed", "parameter_status")}, indent=2, ensure_ascii=False))

if __name__ == "__main__": main()
