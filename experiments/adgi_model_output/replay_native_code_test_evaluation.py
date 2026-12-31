"""Independently replay native ADGI test metrics from preserved evidence."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec
from adgi.native_code_checkpoint import load_native_code_checkpoint
from experiments.adgi_model_output.verify_native_code_training_report import verify_training_report
from experiments.adgi_model_output.native_code_evaluation_contract import (
    EVALUATOR_VERSION,
    evaluation_source_identity,
    trainer_source_for_report_schema,
)


def replay_test_evaluation(report_path: str | Path, *, device: str = "cpu") -> dict[str, Any]:
    report_file = Path(report_path)
    verification = verify_training_report(report_file)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    evidence = report["test_evaluation_evidence"]
    if evidence.get("evaluator_version") != EVALUATOR_VERSION:
        raise ValueError("test evaluation evaluator version is unsupported")
    runtime = evidence.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("test evaluation runtime identity is invalid")
    requested_device = torch.device(device)
    if runtime.get("device_type") != requested_device.type:
        raise ValueError("replay device type does not match recorded evaluation runtime")
    if runtime.get("torch_version") != str(torch.__version__):
        raise ValueError("replay PyTorch version does not match recorded evaluation runtime")
    expected_source = evaluation_source_identity(
        trainer_source_for_report_schema(report.get("schema"))
    )
    if evidence.get("evaluator_source") != expected_source:
        raise ValueError("evaluator source identity does not match current source files")
    data_path = report_file.parent / evidence["data"]["file"]
    codebook_path = report_file.parent / evidence["codebook"]["file"]
    codec = FixedWidthNaturalLanguageCodec.from_metadata(
        json.loads(codebook_path.read_text(encoding="utf-8"))
    )
    best_path = report_file.parent / report["artifact_manifest"]["best_checkpoint"]["file"]
    model, checkpoint_info = load_native_code_checkpoint(best_path, codec, device=device)
    release_binding = report.get("codebook_release_binding")
    training_config = report.get("training_config")
    if not isinstance(training_config, dict) or training_config.get("codebook_release_binding") != release_binding:
        raise ValueError("report codebook release binding does not match training configuration")
    if checkpoint_info.get("codebook_release_binding") != release_binding:
        raise ValueError("replayed checkpoint codebook release identity does not match report")
    eval_config = evidence["evaluation_config"]
    batch_size = eval_config["batch_size"]
    max_length = eval_config["max_sequence_length"]

    if report["schema"] == "adgi-native-code-lm-training-report-v1":
        from experiments.adgi_model_output.train_native_code_lm import (
            build_examples,
            evaluate,
        )
        rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows or any(not isinstance(row, dict) or not isinstance(row.get("document_id"), str) or not isinstance(row.get("text"), str) for row in rows):
            raise ValueError("preserved test data contains invalid records")
        examples = build_examples(rows, codec, max_input_length=max_length)
        actual = evaluate(model, examples, batch_size=batch_size, device=torch.device(device))
    elif report["schema"] == "adgi-native-code-lm-stream-report-v1":
        from experiments.adgi_model_output.train_native_code_lm_streaming import _evaluate
        actual = _evaluate(
            model,
            data_path,
            codec,
            max_length=max_length,
            batch_size=batch_size,
            shuffle_buffer=eval_config["shuffle_buffer_size"],
            seed=eval_config["seed"],
            device=torch.device(device),
        )
    else:
        raise ValueError("unsupported native-code training report schema")

    expected = report.get("test")
    if not isinstance(expected, dict):
        raise ValueError("training report test metrics must be an object")
    for field in ("examples", "active_codes"):
        if isinstance(expected.get(field), bool) or not isinstance(expected.get(field), int) or actual[field] != expected[field]:
            raise ValueError(f"replayed test metric mismatch: {field}")
    for field in ("nll_sum", "nll_per_code", "perplexity"):
        value = expected.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"reported test metric is invalid: {field}")
        if not math.isclose(float(actual[field]), float(value), rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"replayed test metric mismatch: {field}")

    # Unicode-specific metrics are part of the fixed-width byte-model acceptance
    # gate. Compare them during replay whenever the report records them; older
    # reports without these fields remain readable under their source identity.
    for field in ("unicode_codepoints",):
        if field in expected:
            value = expected[field]
            if isinstance(value, bool) or not isinstance(value, int) or actual.get(field) != value:
                raise ValueError(f"replayed test metric mismatch: {field}")
    for field in (
        "unicode_nll_per_byte",
        "unicode_byte_accuracy",
        "unicode_codepoint_accuracy",
        "unicode_greedy_valid_rate",
    ):
        if field in expected:
            value = expected[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"reported test metric is invalid: {field}")
            if not math.isclose(float(actual[field]), float(value), rel_tol=1e-5, abs_tol=1e-7):
                raise ValueError(f"replayed test metric mismatch: {field}")
    return {
        "valid": True,
        "mode": "independent-test-evaluation-replay",
        "test_metrics_replay_verified": True,
        "device": str(device),
        "checkpoint_epoch": checkpoint_info.get("best_epoch"),
        "metrics": actual,
        "tolerance": {"rtol": 1e-5, "atol": 1e-7},
        "integrity": verification,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", help="Training report whose test metrics should be replayed")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    result = replay_test_evaluation(args.report, device=args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
