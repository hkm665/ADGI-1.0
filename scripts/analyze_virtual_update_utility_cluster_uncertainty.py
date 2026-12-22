"""Seed-cluster and calibration-aware uncertainty for virtual AdamW holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def collect_rows(payload: dict, selected: set[int]) -> list[dict]:
    rows = []
    for item in payload["seeds"]:
        seed = int(item["seed"])
        if seed not in selected:
            continue
        if not item["within_run_no_skip_repeat_exact"]:
            raise AssertionError(f"no-skip repeat mismatch: {seed}")
        if not item["candidate_prefix_pairs_match"]:
            raise AssertionError(f"candidate prefix mismatch: {seed}")
        for step in item["baseline_reference"]["steps"]:
            if step["skipped"]:
                raise AssertionError(f"baseline unexpectedly skipped: {seed}")
            error = float(step["virtual_optimizer_step_max_abs_error"])
            if error > 1e-7:
                raise AssertionError(f"virtual/live optimizer mismatch: {seed}: {error}")
            rows.append({
                "seed": seed,
                "update": int(step["update"]),
                "projection": float(step["virtual_first_order_predicted_validation_loss_delta"]),
                "actual": float(step["validation_after"]["loss"]) - float(step["validation_before"]["loss"]),
            })
    if len(rows) != 3 * len(selected):
        raise ValueError("each selected seed must contain exactly three candidate updates")
    return rows


def design(rows: list[dict]) -> np.ndarray:
    return np.asarray([
        [1.0, row["projection"], float(row["update"] == 255), float(row["update"] == 256)]
        for row in rows
    ], dtype=float)


def fit(rows: list[dict]) -> tuple[np.ndarray, dict[str, float]]:
    x = design(rows)
    y = np.asarray([row["actual"] for row in rows], dtype=float)
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != 4:
        raise ValueError("calibration design is rank deficient")
    means = {
        str(update): float(np.mean([r["actual"] for r in rows if r["update"] == update]))
        for update in (254, 255, 256)
    }
    return coef, means


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    residual = predicted - actual
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mean_error": float(np.mean(residual)),
    }


def evaluate(cal_rows: list[dict], hold_rows: list[dict]) -> tuple[dict, dict, dict]:
    coef, means = fit(cal_rows)
    actual = np.asarray([r["actual"] for r in hold_rows], dtype=float)
    model_prediction = design(hold_rows) @ coef
    baseline_prediction = np.asarray([means[str(r["update"])] for r in hold_rows])
    return metrics(actual, model_prediction), metrics(actual, baseline_prediction), {
        "coefficients": [float(x) for x in coef],
        "update_means": means,
    }


def seed_blocks(rows: list[dict]) -> dict[int, list[dict]]:
    result: dict[int, list[dict]] = {}
    for row in rows:
        result.setdefault(int(row["seed"]), []).append(row)
    return result


def resample_blocks(blocks: dict[int, list[dict]], rng: np.random.Generator) -> list[dict]:
    seeds = sorted(blocks)
    sampled = rng.choice(seeds, size=len(seeds), replace=True)
    return [dict(row) for seed in sampled for row in blocks[int(seed)]]


def bootstrap_uncertainty(
    cal_rows: list[dict],
    hold_rows: list[dict],
    *,
    n_resamples: int = 10000,
    random_seed: int = 20261222,
) -> dict:
    """Resample whole seeds in both calibration and holdout sets."""
    if n_resamples < 1000:
        raise ValueError("use at least 1000 bootstrap resamples")
    cal_blocks, hold_blocks = seed_blocks(cal_rows), seed_blocks(hold_rows)
    rng = np.random.default_rng(random_seed)
    mae_gains, rmse_gains = [], []
    invalid_rank_resamples = 0
    for _ in range(n_resamples):
        sampled_cal = resample_blocks(cal_blocks, rng)
        sampled_hold = resample_blocks(hold_blocks, rng)
        try:
            model_metrics, baseline_metrics, _ = evaluate(sampled_cal, sampled_hold)
        except ValueError as exc:
            if "rank deficient" not in str(exc):
                raise
            # A resample containing too few distinct calibration clusters cannot
            # identify the projection coefficient; exclude and report it explicitly.
            invalid_rank_resamples += 1
            continue
        mae_gains.append(baseline_metrics["mae"] - model_metrics["mae"])
        rmse_gains.append(baseline_metrics["rmse"] - model_metrics["rmse"])
    if len(mae_gains) < 0.95 * n_resamples:
        raise ValueError("more than 5% of bootstrap calibration samples were rank deficient")

    def summarize(values: list[float]) -> dict:
        array = np.asarray(values, dtype=float)
        low, median, high = np.quantile(array, [0.025, 0.5, 0.975])
        return {
            "ci95_percentile": [float(low), float(high)],
            "median_gain": float(median),
            "bootstrap_probability_gain_positive": float(np.mean(array > 0)),
        }

    return {
        "method": "paired hierarchical cluster bootstrap; resample calibration and holdout seeds as intact three-update blocks",
        "requested_resamples": n_resamples,
        "valid_resamples": len(mae_gains),
        "invalid_rank_resamples": invalid_rank_resamples,
        "random_seed": random_seed,
        "mae_gain_baseline_minus_model": summarize(mae_gains),
        "rmse_gain_baseline_minus_model": summarize(rmse_gains),
    }


def analyze(payload: dict, calibration_seeds: list[int], holdout_seeds: list[int],
            n_resamples: int = 10000, random_seed: int = 20261222) -> dict:
    cal_set, hold_set = set(calibration_seeds), set(holdout_seeds)
    if not cal_set or not hold_set or cal_set & hold_set:
        raise ValueError("calibration and holdout seeds must be nonempty and disjoint")
    present = {int(x["seed"]) for x in payload["seeds"]}
    if not (cal_set | hold_set) <= present:
        raise ValueError("requested seed missing from artifact")
    cal_rows = collect_rows(payload, cal_set)
    hold_rows = collect_rows(payload, hold_set)
    model_metrics, baseline_metrics, calibrator = evaluate(cal_rows, hold_rows)

    actual = np.asarray([r["actual"] for r in hold_rows])
    model_prediction = design(hold_rows) @ np.asarray(calibrator["coefficients"])
    baseline_prediction = np.asarray([calibrator["update_means"][str(r["update"])] for r in hold_rows])
    model_seed_metrics, baseline_seed_metrics = {}, {}
    for seed, block in seed_blocks(hold_rows).items():
        indices = [i for i, row in enumerate(hold_rows) if int(row["seed"]) == seed]
        model_seed_metrics[str(seed)] = metrics(actual[indices], model_prediction[indices])
        baseline_seed_metrics[str(seed)] = metrics(actual[indices], baseline_prediction[indices])
    mae_wins = sum(model_seed_metrics[s]["mae"] < baseline_seed_metrics[s]["mae"] for s in model_seed_metrics)
    rmse_wins = sum(model_seed_metrics[s]["rmse"] < baseline_seed_metrics[s]["rmse"] for s in model_seed_metrics)
    joint_wins = sum(
        model_seed_metrics[s]["mae"] < baseline_seed_metrics[s]["mae"]
        and model_seed_metrics[s]["rmse"] < baseline_seed_metrics[s]["rmse"]
        for s in model_seed_metrics
    )
    relevant = [x for x in payload["seeds"] if int(x["seed"]) in cal_set | hold_set]
    exact = all(x["within_run_no_skip_repeat_exact"] and x["candidate_prefix_pairs_match"] for x in relevant)
    return {
        "experiment": "virtual AdamW update utility calibration-aware seed-cluster uncertainty",
        "calibration_seeds": sorted(cal_set),
        "holdout_seeds": sorted(hold_set),
        "calibration_rows": len(cal_rows),
        "holdout_rows": len(hold_rows),
        "calibrator": calibrator,
        "holdout_point_estimates": {
            "virtual_projection_calibrator": model_metrics,
            "update_position_mean_baseline": baseline_metrics,
            "mae_gain_baseline_minus_model": baseline_metrics["mae"] - model_metrics["mae"],
            "rmse_gain_baseline_minus_model": baseline_metrics["rmse"] - model_metrics["rmse"],
            "per_seed_model_metrics": model_seed_metrics,
            "per_seed_baseline_metrics": baseline_seed_metrics,
            "seeds_model_better": {"mae": mae_wins, "rmse": rmse_wins, "both": joint_wins, "total": len(model_seed_metrics)},
        },
        "hierarchical_cluster_bootstrap": bootstrap_uncertainty(
            cal_rows, hold_rows, n_resamples=n_resamples, random_seed=random_seed
        ),
        "reproducibility": {
            "all_no_skip_repeats_exact": exact,
            "all_candidate_prefix_pairs_match": exact,
            "max_virtual_optimizer_step_abs_error": max(
                float(step["virtual_optimizer_step_max_abs_error"])
                for item in relevant for step in item["baseline_reference"]["steps"]
            ),
        },
        "claim_boundary": f"Synthetic arithmetic task only. ${cal_set.size} calibration and ${hold_set.size} holdout seed clusters; uncertainty is exploratory and does not authorize automatic skipping or rollback.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--calibration-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--holdout-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261222)
    args = parser.parse_args(argv)
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = analyze(payload, args.calibration_seeds, args.holdout_seeds,
                     args.bootstrap_resamples, args.bootstrap_seed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
