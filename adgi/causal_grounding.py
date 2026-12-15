"""Factorial intervention grounding with explicit causal-assumption boundaries.

This module estimates token-presence effects and pairwise interactions from
balanced, declared-randomized factorial trials. It never upgrades a declared
protocol into verified randomization: estimates remain conditional on protocol
integrity, consistency, no interference, and adequate measurement.
"""
from __future__ import annotations

from itertools import combinations, product
from typing import Any


class CausalGroundingError(ValueError):
    """Invalid or non-identifiable intervention dataset."""


def _solve(matrix: list[list[float]], vector: list[float], tol: float = 1e-10) -> list[float]:
    """Solve a square linear system with pivoting; reject rank deficiency."""
    n = len(vector)
    a = [list(map(float, row)) + [float(vector[i])] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) <= tol:
            raise CausalGroundingError("factorial design is rank-deficient; effects are not identifiable")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [x / scale for x in a[col]]
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            if abs(factor) > tol:
                a[row] = [x - factor * y for x, y in zip(a[row], a[col])]
    return [a[i][-1] for i in range(n)]


def _features(tokens: list[str], utterance: str, terms: list[tuple[str, ...]]) -> list[float]:
    present = set(utterance.split())
    return [1.0 if all(t in present for t in term) else 0.0 for term in terms]


def _validate_rows(rows: Any, label: str, tokens: list[str] | None = None) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise CausalGroundingError(f"{label} must be a non-empty list")
    out, ids = [], set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise CausalGroundingError(f"{label}[{i}] must be an object")
        rid = str(row.get("id", f"{label}-{i}"))
        if rid in ids:
            raise CausalGroundingError(f"duplicate trial id: {rid}")
        ids.add(rid)
        utterance = row.get("utterance")
        before, after = row.get("before"), row.get("after")
        if not isinstance(utterance, str):
            raise CausalGroundingError(f"{label}[{i}] requires an utterance string (empty string is the control condition)")
        if not isinstance(before, dict) or not isinstance(after, dict) or set(before) != set(after) or not before:
            raise CausalGroundingError(f"{label}[{i}] requires matching before/after state maps")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in list(before.values()) + list(after.values())):
            raise CausalGroundingError("factorial causal grounding requires numeric state variables")
        row_tokens = utterance.split()
        if len(row_tokens) != len(set(row_tokens)):
            raise CausalGroundingError("repeated token factors in one utterance are not supported")
        if tokens is not None and not set(row_tokens).issubset(tokens):
            raise CausalGroundingError("holdout contains unseen tokens; no effect is inferred for unknown factors")
        out.append({"id": rid, "block": str(row.get("block", "")), "utterance": utterance,
                    "tokens": row_tokens, "before": before, "after": after,
                    "randomized": row.get("randomized") is True})
    return out


def _check_factorial_blocks(rows: list[dict[str, Any]], tokens: list[str], label: str) -> None:
    if not tokens or len(tokens) > 5:
        raise CausalGroundingError("factorial learner supports one to five discovered token factors")
    expected = {tuple(bits) for bits in product((0, 1), repeat=len(tokens))}
    blocks: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not row["block"]:
            raise CausalGroundingError(f"{label} rows require block identifiers")
        if not row["randomized"]:
            raise CausalGroundingError(f"{label} requires every trial to declare randomized assignment")
        blocks.setdefault(row["block"], []).append(row)
    if not blocks:
        raise CausalGroundingError(f"{label} has no factorial blocks")
    for block, trials in blocks.items():
        observed = [tuple(1 if t in r["tokens"] else 0 for t in tokens) for r in trials]
        if len(observed) != len(expected) or set(observed) != expected:
            raise CausalGroundingError(f"{label} block {block!r} is not a complete, non-duplicated factorial")


def _fit(rows: list[dict[str, Any]], tokens: list[str], outcome: str, max_order: int) -> dict[str, Any]:
    terms = [tuple()] + [(t,) for t in tokens]
    for order in range(2, max_order + 1):
        terms.extend(combinations(tokens, order))
    xs = [_features(tokens, r["utterance"], terms) for r in rows]
    ys = [float(r["after"][outcome]) - float(r["before"][outcome]) for r in rows]
    p = len(terms)
    xtx = [[sum(x[i] * x[j] for x in xs) for j in range(p)] for i in range(p)]
    xty = [sum(x[i] * y for x, y in zip(xs, ys)) for i in range(p)]
    beta = _solve(xtx, xty)
    predictions = [sum(a * b for a, b in zip(x, beta)) for x in xs]
    rmse = (sum((y - pred) ** 2 for y, pred in zip(ys, predictions)) / len(ys)) ** 0.5
    effects = []
    for term, coefficient in zip(terms, beta):
        if not term:
            name, kind = "baseline", "intercept"
        else:
            name, kind = " × ".join(term), "main_effect" if len(term) == 1 else "interaction"
        effects.append({"term": name, "kind": kind, "coefficient": round(coefficient, 8)})
    return {"terms": [list(t) for t in terms], "coefficients": beta,
            "effects": effects, "training_rmse": round(rmse, 8),
            "training_trial_count": len(rows)}


def learn_interventional_grounding(dataset: dict[str, Any]) -> dict[str, Any]:
    """Estimate conditional factorial effects and test on unseen experiment blocks."""
    if not isinstance(dataset, dict):
        raise CausalGroundingError("dataset must be an object")
    if dataset.get("assignment_protocol") != "declared_randomized_factorial":
        raise CausalGroundingError("causal estimation requires an explicit declared_randomized_factorial protocol")
    training = _validate_rows(dataset.get("training"), "training")
    holdout_raw = dataset.get("holdout")
    holdout = _validate_rows(holdout_raw, "holdout")
    tokens = sorted({t for r in training for t in r["tokens"]})
    train_blocks = {r["block"] for r in training}
    holdout_blocks = {r["block"] for r in holdout}
    if train_blocks & holdout_blocks:
        raise CausalGroundingError("training and holdout must use disjoint experiment blocks")
    holdout = _validate_rows(holdout_raw, "holdout", tokens)
    _check_factorial_blocks(training, tokens, "training")
    _check_factorial_blocks(holdout, tokens, "holdout")
    outcome_keys = set(training[0]["before"])
    if any(set(r["before"]) != outcome_keys for r in training + holdout):
        raise CausalGroundingError("all trials must measure the same outcome variables")
    max_order = dataset.get("max_interaction_order", 2)
    if not isinstance(max_order, int) or max_order < 1 or max_order > min(3, len(tokens)):
        raise CausalGroundingError("max_interaction_order must be between 1 and min(3, token_count)")
    models = {}
    holdout_report = {}
    for outcome in sorted(outcome_keys):
        model = _fit(training, tokens, outcome, max_order)
        terms = [tuple(x) for x in model["terms"]]
        xs = [_features(tokens, r["utterance"], terms) for r in holdout]
        actual = [float(r["after"][outcome]) - float(r["before"][outcome]) for r in holdout]
        predicted = [sum(a * b for a, b in zip(x, model["coefficients"])) for x in xs]
        rmse = (sum((y - p) ** 2 for y, p in zip(actual, predicted)) / len(actual)) ** 0.5
        holdout_report[outcome] = {"rmse": round(rmse, 8), "trial_count": len(actual),
                                   "cases": [{"id": r["id"], "predicted_delta": round(p, 8),
                                              "observed_delta": round(y, 8),
                                              "absolute_error": round(abs(y - p), 8)}
                                             for r, p, y in zip(holdout, predicted, actual)]}
        models[outcome] = model
    return {
        "status": "conditional_causal_candidate",
        "method": "balanced factorial contrasts via least-squares main and pairwise interaction model",
        "coefficient_interpretation": "With 0/1 factor coding, each main-effect coefficient is the conditional effect of that token when all other factors are absent; each pairwise interaction is the difference-in-differences beyond additive main effects, conditional on higher-order factors being absent.",
        "assignment_protocol": dataset["assignment_protocol"],
        "protocol_evidence": str(dataset.get("protocol_evidence", "not supplied")),
        "tokens_as_factors": tokens,
        "training": {"block_count": len(train_blocks), "trial_count": len(training),
                     "holdout_used_for_fit": False, "models": models},
        "holdout": {"block_count": len(holdout_blocks), "trial_count": len(holdout),
                    "outcomes": holdout_report},
        "causal_assumptions": [
            "Random assignment is declared by the dataset and is not independently audited by this learner.",
            "Treatment consistency: a token-presence pattern represents the same intervention across trials.",
            "Positivity: every factorial treatment combination is represented in every block (checked structurally).",
            "No interference between trials and no carry-over between factorial cells.",
            "Outcome measurement is comparable across blocks; before/after deltas capture the target response.",
            "The fitted interaction order is adequate; omitted higher-order interactions may bias estimates."
        ],
        "interpretation": "Estimates are causal only if the declared randomization and listed assumptions hold. The system estimates effects of token-presence intervention patterns in this experimental protocol; it does not thereby prove ordinary utterances have the same meaning or causal force in natural conversation."
    }


def main() -> None:
    import argparse, json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Learn conditional intervention grounding from balanced factorial trials")
    parser.add_argument("dataset")
    parser.add_argument("--output", default="artifacts/alpha51_interventional_grounding.json")
    args = parser.parse_args()
    result = learn_interventional_grounding(json.loads(Path(args.dataset).read_text(encoding="utf-8")))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "tokens": result["tokens_as_factors"],
                      "holdout_blocks": result["holdout"]["block_count"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
