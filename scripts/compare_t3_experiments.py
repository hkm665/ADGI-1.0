#!/usr/bin/env python3
"""Compare A0-A9 T3 score reports under matched seeds and data provenance."""
from __future__ import annotations
import argparse, json, math, re, sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any
from scripts.validate_t3_dataset import DatasetValidationError, _read_json
METRICS = ("exact_semantic_match_accuracy", "expected_action_accuracy")
BUNDLE_SCHEMA = "adgi-t3-experiment-bundle-v1"
SCORE_SCHEMA = "adgi-t3-score-v1"

def _safe_report_path(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise DatasetValidationError("score report path must be a non-empty relative path")
    path = (root / relative).resolve()
    if root not in path.parents:
        raise DatasetValidationError("score report path escapes experiment bundle directory")
    return path

def compare_experiments(bundle_path: str | Path) -> dict[str, Any]:
    bundle_path = Path(bundle_path).resolve()
    bundle = _read_json(bundle_path)
    if not isinstance(bundle, dict) or bundle.get("schema") != BUNDLE_SCHEMA:
        raise DatasetValidationError(f"experiment bundle schema must be {BUNDLE_SCHEMA}")
    arms, baseline = bundle.get("arms"), bundle.get("baseline_arm")
    if not isinstance(arms, dict) or not isinstance(baseline, str) or baseline not in arms:
        raise DatasetValidationError("arms must be an object containing baseline_arm")
    if baseline != "A0":
        raise DatasetValidationError("A0 must be the frozen dense baseline")
    if len(arms) < 2:
        raise DatasetValidationError("at least two experiment arms are required")
    reports_by_arm: dict[str, list[dict[str, Any]]] = {}
    reference = None
    reference_seeds = None
    for arm, paths in sorted(arms.items()):
        if not isinstance(arm, str) or not re.fullmatch(r"A[0-9]", arm):
            raise DatasetValidationError("arm names must use the A0-A9 experiment identifiers")
        if not isinstance(paths, list) or len(paths) < 3:
            raise DatasetValidationError(f"{arm} requires at least three seed score reports")
        reports, seeds = [], []
        for relative in paths:
            report = _read_json(_safe_report_path(bundle_path.parent, relative))
            if not isinstance(report, dict) or report.get("schema") != SCORE_SCHEMA:
                raise DatasetValidationError(f"{arm} contains an unsupported score report")
            metadata = report.get("run_metadata")
            if not isinstance(metadata, dict):
                raise DatasetValidationError(f"{arm} score report lacks run_metadata")
            seed = metadata.get("seed")
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise DatasetValidationError(f"{arm} contains an invalid seed")
            count = report.get("example_count")
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise DatasetValidationError(f"{arm} contains an invalid evaluation denominator")
            for key, pattern in (("checkpoint_sha256", r"[0-9a-f]{64}"),
                                 ("model_config_sha256", r"[0-9a-f]{64}"),
                                 ("tokenizer_sha256", r"[0-9a-f]{64}"),
                                 ("code_revision", r"[0-9a-f]{40}")):
                if not isinstance(metadata.get(key), str) or not re.fullmatch(pattern, metadata[key]):
                    raise DatasetValidationError(f"{arm} has invalid run_metadata.{key}")
            if not isinstance(report.get("prediction_artifact_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", report["prediction_artifact_sha256"]):
                raise DatasetValidationError(f"{arm} has invalid prediction artifact digest")
            if (not isinstance(report.get("dataset_id"), str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", report["dataset_id"])
                or report.get("split") not in {"validation", "public_regression", "sealed_test"}
                or not isinstance(report.get("split_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", report["split_sha256"])):
                raise DatasetValidationError(f"{arm} has invalid dataset/split identity")
            for metric in METRICS:
                value = report.get(metric)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise DatasetValidationError(f"{arm} has invalid metric {metric}")
            seeds.append(seed)
            reports.append(report)
            identity = (report.get("dataset_id"), report.get("split"), report.get("split_sha256"),
                        report.get("schema"), report.get("example_count"),
                        metadata.get("tokenizer_sha256"), metadata.get("code_revision"))
            if reference is None:
                reference = identity
            elif identity != reference:
                raise DatasetValidationError("all experiment reports must share dataset, split digest, evaluator, tokenizer, and code revision")
        if len(set(seeds)) != len(seeds):
            raise DatasetValidationError(f"{arm} contains duplicate seeds")
        reports.sort(key=lambda item: item["run_metadata"]["seed"])
        if reference_seeds is None:
            reference_seeds = set(seeds)
        elif set(seeds) != reference_seeds:
            raise DatasetValidationError("all experiment arms must use the same seed set")
        reports_by_arm[arm] = reports
    baseline_by_seed = {r["run_metadata"]["seed"]: r for r in reports_by_arm[baseline]}
    summary: dict[str, Any] = {}
    baseline_values = {m: [r[m] for r in reports_by_arm[baseline]] for m in METRICS}
    for arm, reports in reports_by_arm.items():
        metrics, deltas = {}, {}
        for metric in METRICS:
            values = [float(r[metric]) for r in reports]
            paired = [value - float(baseline_by_seed[r["run_metadata"]["seed"]][metric])
                      for value, r in zip(values, reports)]
            paired_std = stdev(paired)
            metrics[metric] = {
                "mean": mean(values), "sample_std": stdev(values), "per_seed": values,
                "paired_delta_vs_A0": {
                    "mean": mean(paired), "sample_std": paired_std,
                    "standard_error": paired_std / math.sqrt(len(paired)),
                    "per_seed": [{"seed": r["run_metadata"]["seed"], "delta": delta}
                                 for r, delta in zip(reports, paired)],
                },
            }
            deltas[metric] = mean(values) - mean(baseline_values[metric])
        summary[arm] = {
            "seed_count": len(reports),
            "seeds": sorted(r["run_metadata"]["seed"] for r in reports),
            "metrics": metrics, "delta_vs_baseline": deltas,
            "checkpoint_sha256_by_seed": {str(r["run_metadata"]["seed"]): r["run_metadata"]["checkpoint_sha256"] for r in reports},
            "prediction_artifact_sha256_by_seed": {str(r["run_metadata"]["seed"]): r["prediction_artifact_sha256"] for r in reports},
        }
    return {
        "schema": "adgi-t3-experiment-comparison-v1", "dataset_id": reference[0],
        "split": reference[1], "split_sha256": reference[2], "evaluator_version": reference[3],
        "example_count": reference[4], "baseline_arm": baseline, "arms": summary,
        "promotion_decision": "NOT_AUTOMATIC",
        "note": "Paired deltas align identical seeds against A0. Descriptive statistics are not a significance test; promotion still requires retention, safety, and systems guardrails.",
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    try:
        result = compare_experiments(args.bundle)
    except (DatasetValidationError, OSError) as exc:
        print(json.dumps({"status": "INVALID", "reason": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
