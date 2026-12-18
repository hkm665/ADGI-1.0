"""Residual-guided bounded representation grammar search.

This module expands the candidate representation grammar with composite
expressions (pairwise sums, differences, ratios and squared sums/differences).
The grammar is explicit and finite. Residual association is used only to
prioritize candidates; fitting and holdout checks decide whether a candidate
survives. No causal or open-ended discovery claim is made.
"""
from __future__ import annotations
import argparse, hashlib, itertools, json, math
from fractions import Fraction
from pathlib import Path
from typing import Any
from .relation_reasoning import RelationReasoningError, _frac
from .representation_reconstruction import _rref
from .experiment_protocol import build_split_manifest, freeze_experiment, unseal_sealed_test


def _grammar(variables: list[str], allow_ratio: bool) -> list[tuple[str, str, str]]:
    out = []
    for a, b in itertools.combinations(variables, 2):
        out.extend([("sum", a, b), ("difference", a, b),
                    ("square_sum", a, b), ("square_difference", a, b)])
        if allow_ratio:
            out.extend([("ratio", a, b), ("ratio", b, a)])
    return out


def _name(f: tuple[str, str, str]) -> str:
    op, a, b = f
    return {"sum": f"({a}+{b})", "difference": f"({a}-{b})",
            "square_sum": f"({a}+{b})^2", "square_difference": f"({a}-{b})^2",
            "ratio": f"({a}/{b})"}[op]


def _value(f: tuple[str, str, str], state: dict[str, Fraction]) -> Fraction | None:
    op, a, b = f
    x, y = state[a], state[b]
    if op == "sum": return x + y
    if op == "difference": return x - y
    if op == "square_sum": return (x + y) ** 2
    if op == "square_difference": return (x - y) ** 2
    if op == "ratio": return None if y == 0 else x / y
    raise RelationReasoningError(f"unsupported generated feature: {op}")


def _parse(data: dict[str, Any]):
    if not isinstance(data, dict): raise RelationReasoningError("input must be an object")
    variables, observations, holdout_ids = data.get("variables"), data.get("observations"), data.get("holdout_ids")
    if not isinstance(variables, list) or not variables or any(not isinstance(v, str) or not v.strip() for v in variables) or len(set(variables)) != len(variables):
        raise RelationReasoningError("variables must be unique non-empty strings")
    if not isinstance(observations, list) or len(observations) < 4: raise RelationReasoningError("at least four observations are required")
    if not isinstance(holdout_ids, list) or not holdout_ids or len(set(holdout_ids)) != len(holdout_ids): raise RelationReasoningError("holdout_ids must be non-empty and unique")
    parsed, seen = [], set()
    for i, o in enumerate(observations):
        if not isinstance(o, dict): raise RelationReasoningError(f"observations[{i}] must be an object")
        oid, state, source = o.get("id", f"obs_{i+1}"), o.get("state"), o.get("source")
        if not isinstance(oid, str) or not oid.strip() or oid in seen: raise RelationReasoningError("observation IDs must be unique non-empty strings")
        if not isinstance(state, dict) or set(state) != set(variables): raise RelationReasoningError(f"observation {oid} state must contain exactly declared variables")
        if not isinstance(source, str) or not source.strip(): raise RelationReasoningError(f"observation {oid} requires source")
        parsed.append({"id": oid, "state": {v: _frac(state[v]) for v in variables}, "value": _frac(o.get("value")), "source": source})
        seen.add(oid)
    if not set(holdout_ids) <= seen: raise RelationReasoningError("holdout_ids contain unknown observations")
    train = [o for o in parsed if o["id"] not in set(holdout_ids)]
    holdout = [o for o in parsed if o["id"] in set(holdout_ids)]
    if len(train) < len(variables) + 2: raise RelationReasoningError("training set is too small for base variables and intercept")
    return variables, train, holdout


def discover_adaptive_representation(data: dict[str, Any], max_features: int = 2,
                                     max_candidates: int = 300, allow_ratio: bool = True) -> dict[str, Any]:
    variables, train, holdout = _parse(data)
    if type(max_features) is not int or not 1 <= max_features <= 3: raise RelationReasoningError("max_features must be 1..3")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 3000: raise RelationReasoningError("max_candidates must be 1..3000")
    grammar = _grammar(variables, allow_ratio)
    # Candidate generation may inspect training rows only. A feature that is
    # undefined on holdout remains a candidate and is rejected during holdout
    # evaluation; using holdout to prune the grammar would leak validation data.
    valid, excluded = [], []
    for f in grammar:
        if any(_value(f, o["state"]) is None for o in train):
            excluded.append({"feature": _name(f), "reason": "undefined_on_training_observations_division_by_zero"})
        else:
            valid.append(f)
    # Residual signal against the base affine representation, computed on train only.
    base_features = [("base", v) for v in variables]
    base_matrix = [[* [o["state"][v] for v in variables], Fraction(1)] for o in train]
    rr, pivots = _rref([row + [o["value"]] for row, o in zip(base_matrix, train)], len(variables)+1)
    if len([p for p in pivots if p < len(variables)+1]) < len(variables)+1:
        raise RelationReasoningError("base affine model is underdetermined on training data")
    base_coef = [Fraction(0)] * (len(variables)+1)
    for ri, p in enumerate(pivots):
        if p < len(base_coef): base_coef[p] = rr[ri][-1]
    residuals = [o["value"] - sum(c*x for c,x in zip(base_coef, [o["state"][v] for v in variables]+[Fraction(1)])) for o in train]
    signals = []
    for f in valid:
        vals = [_value(f, o["state"]) for o in train]
        # Centered residual-feature covariance; a prioritization signal only.
        mean_r = sum(residuals, Fraction(0))/len(residuals); mean_f = sum(vals, Fraction(0))/len(vals)
        signal = sum(((r-mean_r)*(x-mean_f) for r,x in zip(residuals, vals)), Fraction(0))
        signals.append((f, abs(signal), signal))
    signals.sort(key=lambda z: (-z[1], _name(z[0])))
    prioritized = [x[0] for x in signals[:max_candidates]]
    feature_priority_truncated = len(signals) > len(prioritized)
    candidate_space_size = sum(
        math.comb(len(prioritized), count)
        for count in range(1, min(max_features, len(prioritized)) + 1)
    )
    full_candidate_space_size = sum(
        __import__("math").comb(len(signals), count)
        for count in range(1, min(max_features, len(signals)) + 1)
    )
    evaluated, skipped = [], []
    candidate_count = 0
    candidate_limit_reached = False
    for count in range(1, min(max_features, len(prioritized))+1):
        for chosen in itertools.combinations(prioritized, count):
            if candidate_count >= max_candidates:
                candidate_limit_reached = True
                break
            candidate_count += 1
            features = [("base", v) for v in variables] + [("generated", _name(f)) for f in chosen] + [("constant", "1")]
            def row(obs): return [*[obs["state"][v] for v in variables], *[_value(f, obs["state"]) for f in chosen], Fraction(1)]
            matrix = [row(o) for o in train]
            rr, pivots = _rref([r+[o["value"]] for r,o in zip(matrix,train)], len(features))
            if any(all(x == 0 for x in r[:len(features)]) and r[len(features)] != 0 for r in rr):
                skipped.append({"features": [_name(f) for f in chosen], "reason": "training_inconsistent"}); continue
            if len([p for p in pivots if p < len(features)]) < len(features):
                skipped.append({"features": [_name(f) for f in chosen], "reason": "training_fit_underdetermined"}); continue
            coef = [Fraction(0)]*len(features)
            for ri,p in enumerate(pivots):
                if p < len(features): coef[p] = rr[ri][-1]
            checks=[]
            for o in holdout:
                holdout_values = [_value(f, o["state"]) for f in chosen]
                if any(value is None for value in holdout_values):
                    checks.append({"observation_id":o["id"],"predicted":None,"observed":str(o["value"]),"match":False,
                                   "reason":"candidate_feature_undefined_on_holdout"})
                    continue
                pred=sum(c*x for c,x in zip(coef,row(o)))
                checks.append({"observation_id":o["id"],"predicted":str(pred),"observed":str(o["value"]),"match":pred==o["value"]})
            names=[v for v in variables]+[_name(f) for f in chosen]+["1"]
            evaluated.append({"generated_features":[_name(f) for f in chosen],"coefficients":{n:str(c) for n,c in zip(names,coef)},
                "complexity_score":len(variables)+1+2*len(chosen),"holdout_match_count":sum(x["match"] for x in checks),
                "holdout_count":len(checks),"holdout_checks":checks,
                "status":"passed_holdout" if all(x["match"] for x in checks) else "failed_holdout"})
        if candidate_limit_reached:
            break
    # Candidate generation is complete only when both the feature-priority
    # shortlist and every combination within that shortlist were exhausted.
    search_truncated = feature_priority_truncated or candidate_limit_reached
    search_complete = not search_truncated
    evaluated.sort(key=lambda x:(-x["holdout_match_count"],x["complexity_score"],x["generated_features"]))
    survivors=[x for x in evaluated if x["status"]=="passed_holdout"]
    status = (
        "adaptive_representation_survives" if search_complete else "adaptive_representation_survives_in_incomplete_search"
    ) if survivors else (
        "no_adaptive_representation_survives" if search_complete else "no_adaptive_representation_survives_in_incomplete_search"
    )
    return {"status":status,"search_complete":search_complete,"search_truncated":search_truncated,
        "candidate_limit_reached":candidate_limit_reached,
        "feature_priority_truncated":feature_priority_truncated,
        "candidate_count":candidate_count,"candidate_space_size":candidate_space_size,
        "full_candidate_space_size_before_feature_priority_limit":full_candidate_space_size,
        "training_observation_ids":[o["id"] for o in train],"holdout_observation_ids":[o["id"] for o in holdout],
        "grammar":{"operators":["pairwise_sum","pairwise_difference","pairwise_ratio","square_of_pairwise_sum","square_of_pairwise_difference"],"allow_ratio":allow_ratio,"max_generated_features_per_candidate":max_features},
        "candidate_feature_signals":[{"feature":_name(f),"training_residual_covariance":str(s)} for f,_,s in signals[:max_candidates]],
        "excluded_features":excluded,"evaluated_candidate_count":len(evaluated),"skipped_candidate_count":len(skipped),
        "survivors":survivors,"ranked_candidates":evaluated,"skipped_candidates":skipped,
        "selection_policy":"training residual covariance prioritizes finite grammar candidates; exact training fit and untouched holdout determine survival; complexity breaks ranking ties only",
        "holdout_policy":"holdout observations are never used to generate, prioritize, or prune candidate features; undefined predictions count as holdout failures",
        "provenance":{"method":"residual_guided_bounded_composite_representation_grammar","training_sources":sorted({o['source'] for o in train}),"holdout_sources":sorted({o['source'] for o in holdout})},
        "limitations":["The expression grammar is finite and explicitly predefined; this is not open-ended invention of arbitrary representations.","Residual covariance is a proposal/prioritization signal, not causal evidence.","The exact deterministic evaluator does not tolerate measurement noise.","Passing a finite holdout does not prove global truth, causality or extrapolation validity.","Ratio features are excluded if undefined on any supplied observation.","Feature combinations are bounded; the search may miss valid representations."]}



def discover_adaptive_with_sealed_protocol(
        data: dict[str, Any],
        train_ids: list[str],
        validation_ids: list[str],
        sealed_test_ids: list[str],
        freeze_path: str | Path,
        unseal_path: str | Path,
        code_commit: str,
        max_features: int = 2,
        max_candidates: int = 300,
        allow_ratio: bool = True) -> dict[str, Any]:
    """Generate on TRAIN, select on VALIDATION, then evaluate frozen candidates on SEALED_TEST.

    SEALED_TEST is excluded from candidate generation and validation selection.
    The local protocol is tamper-evident bookkeeping, not independent blinding.
    """
    if not isinstance(data, dict) or not isinstance(data.get("observations"), list):
        raise RelationReasoningError("three-way adaptive representation requires observations")
    observations = data["observations"]
    by_id = {}
    for index, row in enumerate(observations):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise RelationReasoningError(f"observations[{index}] requires a non-empty id")
        if row["id"] in by_id:
            raise RelationReasoningError(f"duplicate observation id: {row['id']}")
        by_id[row["id"]] = row
    partitions = (train_ids, validation_ids, sealed_test_ids)
    if any(not isinstance(ids, list) or not ids
           or any(not isinstance(value, str) or not value.strip() for value in ids)
           or len(ids) != len(set(ids)) for ids in partitions):
        raise RelationReasoningError("TRAIN, VALIDATION, and SEALED_TEST IDs must be non-empty unique string lists")
    all_ids = set().union(*(set(ids) for ids in partitions))
    if all_ids != set(by_id):
        missing = sorted(set(by_id) - all_ids)
        unknown = sorted(all_ids - set(by_id))
        raise RelationReasoningError(f"three-way split must cover observations exactly; unassigned={missing}, unknown={unknown}")
    train = [by_id[value] for value in train_ids]
    validation = [by_id[value] for value in validation_ids]
    sealed = [by_id[value] for value in sealed_test_ids]

    # Validate exact values and minimum TRAIN rank before any experiment freeze.
    _parse({
        "variables": data.get("variables"),
        "observations": observations,
        "holdout_ids": list(validation_ids) + list(sealed_test_ids),
    })
    split_manifest = build_split_manifest(train, validation, sealed)
    candidate_data = {
        "variables": list(data["variables"]),
        "observations": train + validation,
        "holdout_ids": list(validation_ids),
    }
    validation_result = discover_adaptive_representation(
        candidate_data, max_features=max_features,
        max_candidates=max_candidates, allow_ratio=allow_ratio,
    )
    candidate_manifest = []
    candidate_by_id = {}
    for candidate in validation_result.get("survivors", []):
        identity = {
            "generated_features": sorted(candidate.get("generated_features", [])),
            "coefficients": sorted((str(key), str(value))
                                   for key, value in candidate.get("coefficients", {}).items()),
        }
        candidate_id = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        frozen_candidate = {
            "candidate_id": candidate_id,
            "generated_features": list(candidate.get("generated_features", [])),
            "coefficients": dict(candidate.get("coefficients", {})),
        }
        candidate_manifest.append(frozen_candidate)
        candidate_by_id[candidate_id] = candidate

    configuration = {
        "algorithm": "discover_adaptive_with_sealed_protocol.v1",
        "max_features": max_features,
        "max_candidates": max_candidates,
        "allow_ratio": allow_ratio,
        "train_ids": list(train_ids),
        "validation_ids": list(validation_ids),
        "sealed_test_ids": list(sealed_test_ids),
    }
    reported_train_ids = set(validation_result.get("training_observation_ids", []))
    reported_validation_ids = set(validation_result.get("holdout_observation_ids", []))
    if reported_train_ids != set(train_ids) or reported_validation_ids != set(validation_ids):
        raise RelationReasoningError("adaptive candidate-generation provenance differs from declared TRAIN/VALIDATION split")
    freeze = freeze_experiment(
        split_manifest, candidate_manifest, configuration, code_commit, freeze_path,
        selection_observation_ids=list(train_ids) + list(validation_ids),
    )
    candidate_manifest_complete = validation_result.get("search_complete") is True
    if not candidate_manifest_complete or not candidate_manifest:
        status = (
            "sealed_test_blocked_incomplete_candidate_manifest"
            if not candidate_manifest_complete
            else "no_validation_survivor"
        )
        return {
            "status": status,
            "candidate_generation": validation_result,
            "candidate_manifest": candidate_manifest,
            "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
            "candidate_manifest_complete": candidate_manifest_complete,
            "freeze_record": freeze,
            "unseal_record": None,
            "sealed_test_evaluation": {
                "status": "NOT_OPENED_INCOMPLETE_CANDIDATE_MANIFEST" if not candidate_manifest_complete
                         else "NOT_OPENED_NO_VALIDATION_SURVIVORS",
                "role": "SEALED_TEST",
                "used_for_candidate_generation": False,
                "used_for_candidate_selection": False,
                "used_to_reorder_candidates": False,
                "candidate_order_preserved": True,
            },
            "validation_role": "VALIDATION_ONLY_NOT_SEALED_TEST",
            "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
        }

    released, unseal_record = unseal_sealed_test(
        freeze_path, train, validation, sealed, unseal_path,
        candidate_manifest=candidate_manifest,
        configuration=configuration,
        code_commit=code_commit,
    )

    def predict_candidate(candidate: dict[str, Any], expanded: dict[str, Fraction]) -> Fraction | None:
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

    sealed_results = []
    for frozen in candidate_manifest:
        candidate = candidate_by_id[frozen["candidate_id"]]
        predictions = []
        for observation in released:
            state = {name: _frac(value) for name, value in observation["state"].items()}
            expanded = dict(state)
            for feature in _grammar(list(data["variables"]), allow_ratio):
                value = _value(feature, state)
                if value is not None:
                    expanded[_name(feature)] = value
            predicted = predict_candidate(candidate, expanded)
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
    if pass_count == len(sealed_results):
        status = "sealed_test_all_frozen_candidates_passed"
    elif pass_count == 0:
        status = "sealed_test_no_frozen_candidate_passed"
    else:
        status = "sealed_test_mixed_results"
    return {
        "status": status,
        "candidate_generation": validation_result,
        "candidate_manifest": candidate_manifest,
        "candidate_manifest_sha256": freeze["candidate_manifest_sha256"],
        "candidate_manifest_complete": True,
        "freeze_record": freeze,
        "unseal_record": unseal_record,
        "sealed_test_evaluation": {
            "status": "EVALUATED_NOT_USED_FOR_SELECTION",
            "role": "SEALED_TEST",
            "candidate_results": sealed_results,
            "candidate_count": len(sealed_results),
            "pass_count": pass_count,
            "all_frozen_candidates_passed": pass_count == len(sealed_results),
            "used_for_candidate_generation": False,
            "used_for_candidate_selection": False,
            "used_to_reorder_candidates": False,
            "candidate_order_preserved": True,
        },
        "validation_role": "VALIDATION_ONLY_NOT_SEALED_TEST",
        "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
        "claim_scope": (
            "SEALED_TEST evaluated the complete frozen set of validation-selected candidates. "
            "Its results are report-only and do not filter, rank, retrain, or select a winner; "
            "local freeze records do not provide independent custody or cryptographic blinding."
        ),
    }


def main():
    p=argparse.ArgumentParser(description="Residual-guided bounded composite representation search")
    p.add_argument("dataset"); p.add_argument("--max-features",type=int,default=2); p.add_argument("--max-candidates",type=int,default=300); p.add_argument("--no-ratio",action="store_true")
    p.add_argument("--output",default="artifacts/alpha38_adaptive_representation.json"); a=p.parse_args()
    data=json.loads(Path(a.dataset).read_text(encoding="utf-8"))
    result=discover_adaptive_representation(data,a.max_features,a.max_candidates,not a.no_ratio)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":result["status"],"evaluated":result["evaluated_candidate_count"],"survivors":len(result["survivors"]),"output":str(out)},ensure_ascii=False,indent=2))

if __name__=="__main__": main()
