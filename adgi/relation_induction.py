"""Bounded discovery of pairwise integer relations from observed states.

This module searches a deliberately finite hypothesis class. It proposes
pairwise sum/difference equalities and ordering predicates, then checks them
against held-out states. Passing observations is evidence of consistency, not
proof of a universal invariant or causal law.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations, product
from pathlib import Path
from typing import Any


class RelationInductionError(ValueError):
    pass


def _states(items: Any, schema: dict[str, Any], where: str) -> list[dict[str, int]]:
    if not isinstance(items, list) or not items:
        raise RelationInductionError(f"{where}: must be a non-empty list")
    result = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != {"before", "after"}:
            raise RelationInductionError(f"{where}[{i}]: requires before and after")
        for side in ("before", "after"):
            state = item[side]
            if not isinstance(state, dict) or set(state) != set(schema):
                raise RelationInductionError(f"{where}[{i}].{side}: state keys must match schema")
            for name, cfg in schema.items():
                value = state[name]
                if type(value) is not int:
                    raise RelationInductionError(f"{where}[{i}].{side}.{name}: expected integer")
                if "min" in cfg and value < cfg["min"] or "max" in cfg and value > cfg["max"]:
                    raise RelationInductionError(f"{where}[{i}].{side}.{name}: outside declared bounds")
            result.append(dict(state))
    return result


def _features(state: dict[str, int], left: str, right: str) -> dict[str, int]:
    return {"sum": state[left] + state[right], "difference": state[left] - state[right]}


def induce_pairwise_relations(dataset: dict[str, Any], coefficient_bound: int = 2) -> dict[str, Any]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("state_schema"), dict):
        raise RelationInductionError("state_schema object is required")
    schema = dataset["state_schema"]
    if len(schema) < 2 or any(not isinstance(c, dict) or c.get("type") != "int" for c in schema.values()):
        raise RelationInductionError("at least two integer state variables are required")
    training = _states(dataset.get("training"), schema, "training")
    validation = _states(dataset.get("validation"), schema, "validation")
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    def assess(kind: str, left: str, right: str, constant: int | None = None):
        if kind == "sum_eq":
            expression = {"eq": [{"add": [{"var": left}, {"var": right}]}, constant]}
            label = f"{left}+{right}={constant}"
            holds = lambda s: s[left] + s[right] == constant
        elif kind == "difference_eq":
            expression = {"eq": [{"sub": [{"var": left}, {"var": right}]}, constant]}
            label = f"{left}-{right}={constant}"
            holds = lambda s: s[left] - s[right] == constant
        elif kind == "le":
            expression = {"le": [{"var": left}, {"var": right}]}
            label = f"{left}<={right}"
            holds = lambda s: s[left] <= s[right]
        else:
            expression = {"ge": [{"var": left}, {"var": right}]}
            label = f"{left}>={right}"
            holds = lambda s: s[left] >= s[right]
        train_ok = all(holds(s) for s in training)
        checks = [{"state_index": i, "state": s, "passed": bool(holds(s))} for i, s in enumerate(validation)]
        item = {"relation": label, "kind": kind, "variables": [left, right],
                "expression": expression, "training_consistent": train_ok,
                "validation": {"passed": all(x["passed"] for x in checks), "checks": checks}}
        if train_ok and item["validation"]["passed"]:
            item["status"] = "validated_on_held_out_states"
            candidates.append(item)
        else:
            item["status"] = "rejected"
            item["rejection_reason"] = "training_inconsistent" if not train_ok else "held_out_counterexample"
            rejected.append(item)

    names = list(schema)
    for left, right in combinations(names, 2):
        for kind in ("sum_eq", "difference_eq"):
            observed = {_features(s, left, right)["sum" if kind == "sum_eq" else "difference"] for s in training}
            if len(observed) == 1:
                assess(kind, left, right, next(iter(observed)))
        # Ordering relations are proposed only when they hold in every training state.
        if all(s[left] <= s[right] for s in training):
            assess("le", left, right)
        if all(s[left] >= s[right] for s in training):
            assess("ge", left, right)

    # Bounded affine invariants extend the hypothesis class beyond pairwise templates.
    composite_candidates: list[dict[str, Any]] = []
    composite_rejected: list[dict[str, Any]] = []
    if type(coefficient_bound) is not int or not 1 <= coefficient_bound <= 3:
        raise RelationInductionError("coefficient_bound must be an integer from 1 to 3")
    if 3 <= len(names) <= 4:
        from math import gcd
        from functools import reduce
        for coeffs in product(range(-coefficient_bound, coefficient_bound + 1), repeat=len(names)):
            nonzero = [c for c in coeffs if c]
            if len(nonzero) < 2 or next(c for c in coeffs if c) < 0:
                continue
            divisor = reduce(gcd, (abs(c) for c in nonzero))
            if divisor != 1:
                continue
            observed = [sum(coeffs[j] * state[name] for j, name in enumerate(names)) for state in training]
            if len(set(observed)) != 1:
                continue
            constant = observed[0]
            label = " ".join(f"{c:+d}*{name}" for c, name in zip(coeffs, names) if c) + f" = {constant}"
            checks = []
            for i, state in enumerate(validation):
                value = sum(coeffs[j] * state[name] for j, name in enumerate(names))
                checks.append({"state_index": i, "state": state, "observed_value": value,
                               "expected_value": constant, "passed": value == constant})
            item = {"relation": label, "kind": "affine_integer_invariant", "variables": names,
                    "coefficients": dict(zip(names, coeffs)), "constant": constant,
                    "training_consistent": True,
                    "validation": {"passed": all(c["passed"] for c in checks), "checks": checks}}
            if item["validation"]["passed"]:
                item["status"] = "validated_on_held_out_states"
                composite_candidates.append(item)
            else:
                item["status"] = "rejected"
                item["rejection_reason"] = "held_out_counterexample"
                composite_rejected.append(item)

    return {
        "status": "candidates_found" if candidates or composite_candidates else "no_supported_relation",
        "hypothesis_class": ["pairwise_sum_equals_constant", "pairwise_difference_equals_constant",
                             "pairwise_less_or_equal", "pairwise_greater_or_equal",
                             "bounded_affine_integer_invariant_for_3_or_4_variables"],
        "training_state_count": len(training), "held_out_state_count": len(validation),
        "candidates": candidates, "rejected_candidates": rejected,
        "composite_candidates": composite_candidates,
        "rejected_composite_candidates": composite_rejected,
        "provenance": {"source": dataset.get("source", "unspecified"),
                       "method": "finite_template_enumeration", "requires_human_review": True},
        "limitations": [
            "Only pairwise integer sum, difference and ordering templates are searched.",
            "A relation that fits finite observations is not thereby a universal law.",
            "Correlated or duplicated observations do not constitute independent evidence.",
            "No causal interpretation is inferred."
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover bounded pairwise integer relations")
    parser.add_argument("dataset", help="JSON observations with state_schema/training/validation")
    parser.add_argument("--output", default="artifacts/induced_relations.json")
    parser.add_argument("--coefficient-bound", type=int, default=2, help="absolute coefficient search bound (1..3)")
    parser.add_argument("--ledger", help="optional cognitive evidence ledger JSON path")
    args = parser.parse_args()
    try:
        dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        result = induce_pairwise_relations(dataset, args.coefficient_bound)
        if args.ledger:
            from .cognition import CognitiveStateStore
            store = CognitiveStateStore(args.ledger)
            import hashlib
            digest = hashlib.sha256(json.dumps(dataset, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            evidence_id = "relation-observations-" + digest
            if evidence_id not in store.data["evidence"]:
                store.add_evidence(evidence_id, json.dumps(dataset, ensure_ascii=False, sort_keys=True),
                                   str(Path(args.dataset)), str(dataset.get("source", "unspecified")))
            ledger_claims = []
            for index, candidate in enumerate(result["candidates"] + result["composite_candidates"]):
                claim_digest = hashlib.sha256(candidate["relation"].encode("utf-8")).hexdigest()[:12]
                claim_id = f"relation-candidate-{index+1}-{claim_digest}"
                if claim_id not in store.data["claims"]:
                    store.add_claim(claim_id, candidate["relation"], [evidence_id])
                ledger_claims.append(claim_id)
            result["cognitive_ledger"] = {"path": args.ledger, "evidence_id": evidence_id,
                                           "candidate_claim_ids": ledger_claims,
                                           "status_policy": "candidate_only_requires_human_review"}
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"关系候选：{len(result['candidates']) + len(result['composite_candidates'])}；拒绝：{len(result['rejected_candidates']) + len(result['rejected_composite_candidates'])}；状态：{result['status']}")
        print(f"输出：{path}")
    except (OSError, json.JSONDecodeError, RelationInductionError) as exc:
        parser.exit(2, f"关系归纳失败：{exc}\n")


if __name__ == "__main__":
    main()
