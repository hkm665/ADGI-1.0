"""Bounded diagnosis of failed context transfer.

Compares a mapped source affine model with a finite target representation grammar.
Outputs are sample-bounded hypotheses, never causal/mechanistic proof.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from fractions import Fraction
from typing import Any

from .context_transfer import assess_context_transfer
from .relation_reasoning import RelationReasoningError, _frac
from .representation_reconstruction import reconstruct_representation


def diagnose_transfer(data: dict[str, Any], max_added_features: int = 2) -> dict[str, Any]:
    transfer = assess_context_transfer(data)
    if not transfer.get("transfer_allowed"):
        return {"diagnosis": "context_incompatible", "transfer_assessment": transfer,
                "candidate_explanations": [], "limitations": ["Semantic/unit incompatibility blocks downstream diagnosis."]}
    target = data.get("target_context", {})
    variables = list(target.get("variables", {}))
    observations = data.get("target_observations")
    if not isinstance(observations, list) or len(observations) < 2:
        return {"diagnosis": "insufficient_evidence", "transfer_assessment": transfer,
                "candidate_explanations": [{"type": "insufficient_target_observations"}],
                "limitations": ["At least two target observations are required for bounded reconstruction."]}
    dataset = {"variables": variables, "observations": []}
    for i, obs in enumerate(observations):
        if not isinstance(obs, dict) or not isinstance(obs.get("state"), dict):
            raise RelationReasoningError(f"target_observations[{i}] is malformed")
        dataset["observations"].append({"id": obs.get("id", f"target_{i+1}"),
            "state": obs["state"], "value": obs.get("value"),
            "source": obs.get("source", "caller_supplied_target_observation")})
    reconstruction = reconstruct_representation(dataset, max_added_features=max_added_features)
    source_mapped = transfer.get("source_model_mapped", {})
    source_coeff = source_mapped.get("coefficients", {})
    source_intercept = source_mapped.get("intercept", "0")
    baseline = next((r for r in reconstruction["ranked_representations"]
                     if r["added_transform_count"] == 0 and r["identifiability"] == "unique"), None)
    expanded = [r for r in reconstruction["ranked_representations"]
                if r["added_transform_count"] > 0 and r["identifiability"] == "unique"
                and any(Fraction(value) != 0 for name, value in r["feature_coefficients"].items()
                        if name != "1" and name not in variables)]
    explanations = []
    if baseline:
        target_coeff = {k: v for k, v in baseline["feature_coefficients"].items() if k != "1"}
        target_intercept = baseline["feature_coefficients"].get("1", "0")
        same = all(Fraction(target_coeff.get(v, "0")) == Fraction(source_coeff.get(v, "0")) for v in variables) and Fraction(target_intercept) == Fraction(source_intercept)
        explanations.append({"type": "same_affine_parameters" if same else "affine_parameter_shift_candidate",
            "source_parameters": {"coefficients": source_coeff, "intercept": source_intercept},
            "target_sample_fit": {"coefficients": target_coeff, "intercept": target_intercept},
            "evidence_scope": "exact_fit_to_supplied_target_observations"})
    if expanded:
        explanations.append({"type": "expanded_structure_candidate",
            "representations": expanded[:10],
            "evidence_scope": "exact_fit_within_declared_finite_feature_grammar"})
    if baseline and expanded:
        diagnosis = "multiple_explanations_compete"
    elif baseline:
        diagnosis = "parameter_change_candidate" if explanations[0]["type"] == "affine_parameter_shift_candidate" else "source_model_consistent_on_sample"
    elif expanded:
        diagnosis = "structure_change_candidate"
    else:
        diagnosis = "unexplained_by_declared_grammar"
        explanations.append({"type": "no_unique_candidate_in_declared_grammar"})
    return {"diagnosis": diagnosis, "transfer_assessment": transfer,
        "target_representation_search": reconstruction, "candidate_explanations": explanations,
        "decision_rule": ["Only uniquely identifiable exact fits are used for attribution.",
            "An expanded representation is a structural candidate, not a discovered mechanism.",
            "A finite sample cannot distinguish all competing explanations."],
        "limitations": ["No causal mechanism or context condition is inferred.",
            "Search is limited to linear, square and pairwise-product features.",
            "Observations and semantic metadata are caller-supplied and unauthenticated.",
            "Finite sample fit does not establish global validity or extrapolation."]}


def main():
    p = argparse.ArgumentParser(description="Bounded diagnosis of context-transfer mismatch")
    p.add_argument("dataset")
    p.add_argument("--max-added-features", type=int, default=2)
    p.add_argument("--output", default="artifacts/alpha23_transfer_diagnosis.json")
    args = p.parse_args()
    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    result = diagnose_transfer(data, args.max_added_features)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"diagnosis": result["diagnosis"], "candidate_explanations": [x["type"] for x in result["candidate_explanations"]]}, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
