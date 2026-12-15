#!/usr/bin/env python3
"""Compare A0-A9 T3 score reports under matched seeds and data provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from scripts.validate_t3_dataset import DatasetValidationError, _read_json

METRICS = (
    "exact_semantic_match_accuracy",
    "expected_action_accuracy",
)
BUNDLE_SCHEMA = "adgi-t3-experiment-bundle-v1"
SCORE_SCHEMA = "adgi-t3-score-v1"

PROTOCOL_RECORD_FIELDS = {
    "training_protocol": (
        "optimizer", "scheduler", "total_training_tokens", "total_training_steps",
        "effective_batch_size", "gradient_accumulation_steps", "sampler",
        "sampling_order_seed_policy", "replay_schedule",
    ),
    "execution_environment": (
        "accelerator", "runtime_backend", "precision", "autocast",
        "deterministic_kernels", "distributed_settings",
    ),
    "inference_protocol": (
        "prompt_contract_version", "context_fitting_policy", "decoding_algorithm",
        "temperature", "top_p", "top_k", "repetition_controls", "max_new_tokens",
        "stop_eos_rules", "provider_defaults",
    ),
}


def _validate_canonical_protocol_record(
    metadata: dict[str, Any], record_name: str, digest_name: str, arm: str
) -> None:
    record = metadata.get(record_name)
    if not isinstance(record, dict):
        raise DatasetValidationError(
            f"{arm} run_metadata.{record_name} must contain the unhashed canonical record"
        )
    missing = [
        key for key in PROTOCOL_RECORD_FIELDS[record_name]
        if key not in record or record[key] is None
        or (isinstance(record[key], str) and not record[key].strip())
    ]
    if missing:
        raise DatasetValidationError(
            f"{arm} run_metadata.{record_name} is missing required fields: {', '.join(missing)}"
        )

    def non_empty_object(key: str) -> bool:
        return isinstance(record.get(key), dict) and bool(record[key])

    def non_empty_string(key: str) -> bool:
        return isinstance(record.get(key), str) and bool(record[key].strip())

    def positive_integer(key: str) -> bool:
        value = record.get(key)
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    def finite_number(key: str) -> bool:
        value = record.get(key)
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value)
        )

    if record_name == "training_protocol":
        object_fields = ("optimizer", "scheduler", "sampler", "replay_schedule")
        if any(not non_empty_object(key) for key in object_fields):
            raise DatasetValidationError(
                f"{arm} run_metadata.training_protocol object fields must be non-empty"
            )
        if any(not positive_integer(key) for key in (
            "total_training_tokens", "total_training_steps",
            "effective_batch_size", "gradient_accumulation_steps",
        )):
            raise DatasetValidationError(
                f"{arm} run_metadata.training_protocol counts must be positive integers"
            )
        if not non_empty_string("sampling_order_seed_policy"):
            raise DatasetValidationError(
                f"{arm} run_metadata.training_protocol sampling_order_seed_policy must be non-empty"
            )
    elif record_name == "execution_environment":
        if any(not non_empty_object(key) for key in (
            "accelerator", "runtime_backend", "autocast", "distributed_settings",
        )):
            raise DatasetValidationError(
                f"{arm} run_metadata.execution_environment object fields must be non-empty"
            )
        if not non_empty_string("precision"):
            raise DatasetValidationError(
                f"{arm} run_metadata.execution_environment precision must be non-empty"
            )
        if not isinstance(record.get("deterministic_kernels"), (bool, dict)):
            raise DatasetValidationError(
                f"{arm} run_metadata.execution_environment deterministic_kernels must be boolean or object"
            )
    elif record_name == "inference_protocol":
        if any(not non_empty_string(key) for key in (
            "prompt_contract_version", "context_fitting_policy", "decoding_algorithm",
        )):
            raise DatasetValidationError(
                f"{arm} run_metadata.inference_protocol policy identifiers must be non-empty strings"
            )
        if not finite_number("temperature") or record["temperature"] < 0:
            raise DatasetValidationError(
                f"{arm} run_metadata.inference_protocol temperature must be finite and non-negative"
            )
        if not finite_number("top_p") or not 0 < record["top_p"] <= 1:
            raise DatasetValidationError(
                f"{arm} run_metadata.inference_protocol top_p must be in (0, 1]"
            )
        if not isinstance(record.get("top_k"), int) or isinstance(record["top_k"], bool) or record["top_k"] < 0:
            raise DatasetValidationError(
                f"{arm} run_metadata.inference_protocol top_k must be a non-negative integer"
            )
        if not positive_integer("max_new_tokens"):
            raise DatasetValidationError(
                f"{arm} run_metadata.inference_protocol max_new_tokens must be positive"
            )
        if not non_empty_object("repetition_controls") or not non_empty_object("provider_defaults"):
            raise DatasetValidationError(
                f"{arm} run_metadata.inference_protocol control/default objects must be non-empty"
            )
        stop_rules = record.get("stop_eos_rules")
        if not isinstance(stop_rules, list) or not stop_rules:
            raise DatasetValidationError(
                f"{arm} run_metadata.inference_protocol stop_eos_rules must be a non-empty list"
            )
    try:
        canonical = json.dumps(
            record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(
            f"{arm} run_metadata.{record_name} is not canonical-JSON serializable"
        ) from exc
    actual = hashlib.sha256(canonical).hexdigest()
    if metadata.get(digest_name) != actual:
        raise DatasetValidationError(
            f"{arm} run_metadata.{digest_name} does not match canonical {record_name} record"
        )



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
    arms = bundle.get("arms")
    baseline = bundle.get("baseline_arm")
    if not isinstance(arms, dict) or not isinstance(baseline, str) or baseline not in arms:
        raise DatasetValidationError("arms must be an object containing baseline_arm")
    if baseline != "A0":
        raise DatasetValidationError("A0 must be the frozen dense baseline")
    if len(arms) < 2:
        raise DatasetValidationError("at least two experiment arms are required")

    reports_by_arm: dict[str, list[dict[str, Any]]] = {}
    reference = None
    reference_seeds = None
    reference_example_count = None
    for arm, paths in sorted(arms.items()):
        if not isinstance(arm, str) or not re.fullmatch(r"A[0-9]", arm):
            raise DatasetValidationError("arm names must use the A0-A9 experiment identifiers")
        if not isinstance(paths, list) or len(paths) < 3:
            raise DatasetValidationError(f"{arm} requires at least three seed score reports")
        reports = []
        seeds = []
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
            if reference_example_count is None:
                reference_example_count = count
            elif count != reference_example_count:
                raise DatasetValidationError(
                    "all experiment reports must share the exact evaluation denominator"
                )
            for key, pattern in (
                ("checkpoint_sha256", r"[0-9a-f]{64}"),
                ("model_config_sha256", r"[0-9a-f]{64}"),
                ("tokenizer_sha256", r"[0-9a-f]{64}"),
                ("code_revision", r"[0-9a-f]{40}"),
                ("training_protocol_sha256", r"[0-9a-f]{64}"),
                ("execution_environment_sha256", r"[0-9a-f]{64}"),
                ("inference_protocol_sha256", r"[0-9a-f]{64}"),
            ):
                if not isinstance(metadata.get(key), str) or not re.fullmatch(pattern, metadata[key]):
                    raise DatasetValidationError(f"{arm} has invalid run_metadata.{key}")
            _validate_canonical_protocol_record(
                metadata, "training_protocol", "training_protocol_sha256", arm
            )
            _validate_canonical_protocol_record(
                metadata, "execution_environment", "execution_environment_sha256", arm
            )
            _validate_canonical_protocol_record(
                metadata, "inference_protocol", "inference_protocol_sha256", arm
            )
            if not isinstance(report.get("prediction_artifact_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", report["prediction_artifact_sha256"]):
                raise DatasetValidationError(f"{arm} has invalid prediction artifact digest")
            if (
                not isinstance(report.get("dataset_id"), str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", report["dataset_id"])
                or report.get("split") not in {"validation", "public_regression", "sealed_test"}
                or not isinstance(report.get("split_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", report["split_sha256"])
            ):
                raise DatasetValidationError(f"{arm} has invalid dataset/split identity")
            for metric in METRICS:
                value = report.get(metric)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise DatasetValidationError(f"{arm} has invalid metric {metric}")
            seeds.append(seed)
            reports.append(report)
            identity = (
                report.get("dataset_id"), report.get("split"), report.get("split_sha256"),
                report.get("schema"), report.get("example_count"), metadata.get("tokenizer_sha256"),
                metadata.get("code_revision"), metadata.get("training_protocol_sha256"),
                metadata.get("execution_environment_sha256"),
                metadata.get("inference_protocol_sha256"),
            )
            if reference is None:
                reference = identity
            elif identity != reference:
                raise DatasetValidationError(
                    "all experiment reports must share dataset, split digest, evaluator, tokenizer, code revision, training protocol, execution environment, and inference protocol"
                )
        if len(set(seeds)) != len(seeds):
            raise DatasetValidationError(f"{arm} contains duplicate seeds")
        reports.sort(key=lambda item: item["run_metadata"]["seed"])
        if reference_seeds is None:
            reference_seeds = set(seeds)
        elif set(seeds) != reference_seeds:
            raise DatasetValidationError("all experiment arms must use the same seed set")
        reports_by_arm[arm] = reports

    summary: dict[str, Any] = {}
    baseline_by_seed = {
        report["run_metadata"]["seed"]: report
        for report in reports_by_arm[baseline]
    }
    for arm, reports in reports_by_arm.items():
        metrics = {}
        deltas = {}
        paired_deltas = {}
        for metric in METRICS:
            values_by_seed = {
                report["run_metadata"]["seed"]: float(report[metric])
                for report in reports
            }
            values = [values_by_seed[seed] for seed in sorted(values_by_seed)]
            metrics[metric] = {
                "mean": mean(values),
                "sample_std": stdev(values),
                "per_seed": values,
            }
            seed_deltas = {
                seed: values_by_seed[seed] - float(baseline_by_seed[seed][metric])
                for seed in sorted(values_by_seed)
            }
            paired_values = list(seed_deltas.values())
            paired_sample_std = stdev(paired_values)
            deltas[metric] = mean(values) - mean(
                float(report[metric]) for report in baseline_by_seed.values()
            )
            paired_deltas[metric] = {
                "mean": mean(paired_values),
                "sample_std": paired_sample_std,
                "standard_error": paired_sample_std / math.sqrt(len(paired_values)),
                "per_seed": {str(seed): delta for seed, delta in seed_deltas.items()},
                "positive_seed_count": sum(delta > 0 for delta in paired_values),
                "negative_seed_count": sum(delta < 0 for delta in paired_values),
                "tie_seed_count": sum(delta == 0 for delta in paired_values),
                "interpretation": "descriptive_only_not_a_significance_test",
            }
        summary[arm] = {
            "seed_count": len(reports),
            "seeds": sorted(report["run_metadata"]["seed"] for report in reports),
            "metrics": metrics,
            "delta_vs_baseline": deltas,
            "paired_delta_vs_baseline": paired_deltas,
            "checkpoint_sha256_by_seed": {
                str(report["run_metadata"]["seed"]): report["run_metadata"]["checkpoint_sha256"]
                for report in reports
            },
            "prediction_artifact_sha256_by_seed": {
                str(report["run_metadata"]["seed"]): report["prediction_artifact_sha256"]
                for report in reports
            },
        }

    return {
        "schema": "adgi-t3-experiment-comparison-v1",
        "dataset_id": reference[0],
        "split": reference[1],
        "split_sha256": reference[2],
        "evaluator_version": reference[3],
        "example_count": reference[4],
        "baseline_arm": baseline,
        "arms": summary,
        "promotion_decision": "NOT_AUTOMATIC",
        "note": "This comparison is descriptive; promotion still requires retention, safety, and systems guardrails.",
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
