"""Versioned runtime and source identity for native ADGI test-evaluation replay."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

EVALUATOR_VERSION = "native-code-test-evaluator-v2"
EVIDENCE_SCHEMA = "adgi-native-code-test-evidence-v2"
SOURCE_IDENTITY_SCHEMA = "adgi-native-code-evaluator-source-v1"

# These modules participate directly in reconstructing the evaluated model,
# encoding preserved test inputs, or computing test metrics.
_COMMON_EVALUATOR_SOURCES = (
    "experiments/adgi_model_output/native_code_evaluation_contract.py",
    "experiments/adgi_model_output/replay_native_code_test_evaluation.py",
    "experiments/adgi_model_output/iter_native_corpus_examples.py",
    "adgi/natural_language_codec.py",
    "adgi/natural_language_model_interface.py",
    "adgi/streaming_jsonl.py",
    "adgi/native_code_checkpoint.py",
    "adgi/codebook_registry.py",
    "adgi/native_code_transformer.py",
    "adgi/native_code_objective.py",
)
_TRAINER_SOURCES = {
    "regular": "experiments/adgi_model_output/train_native_code_lm.py",
    "streaming": "experiments/adgi_model_output/train_native_code_lm_streaming.py",
}


def evaluation_runtime(device: torch.device | str) -> dict[str, str]:
    resolved = torch.device(device)
    return {
        "device_type": resolved.type,
        "torch_version": str(torch.__version__),
    }


def evaluation_source_identity(trainer_source: str | Path) -> dict[str, object]:
    """Hash the exact evaluator and model/data implementation files on disk.

    This is a content identity check, not a signed build attestation: a party
    able to replace both source and report can recompute the hashes.
    """
    root = Path(__file__).resolve().parents[2]
    trainer_path = Path(trainer_source).resolve()
    try:
        trainer_relative = trainer_path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("evaluator trainer source must be inside the repository") from exc
    if trainer_relative not in _TRAINER_SOURCES.values():
        raise ValueError("unsupported evaluator trainer source")
    paths = sorted(set(_COMMON_EVALUATOR_SOURCES + (trainer_relative,)))
    files: dict[str, str] = {}
    for relative in paths:
        source_path = root / relative
        if not source_path.is_file():
            raise ValueError(f"evaluator source file is missing: {relative}")
        files[relative] = hashlib.sha256(source_path.read_bytes()).hexdigest()
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema": SOURCE_IDENTITY_SCHEMA,
        "algorithm": "sha256",
        "files": files,
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }


def evaluation_config(report_schema: str, training_config: dict, model_config: dict) -> dict[str, object]:
    """Return the exact deterministic test-evaluation settings for a report."""
    if report_schema not in {
        "adgi-native-code-lm-training-report-v1",
        "adgi-native-code-lm-stream-report-v1",
    }:
        raise ValueError("unsupported native-code training report schema")
    batch_size = training_config.get("batch_size")
    max_length = model_config.get("max_sequence_length")
    seed = training_config.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("evaluation seed must be an integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("evaluation batch_size must be a positive integer")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("evaluation max_sequence_length must be a positive integer")
    return {
        "schema": "adgi-native-code-evaluation-config-v1",
        "batch_size": batch_size,
        "max_sequence_length": max_length,
        "seed": seed,
        "record_order": "source",
        "drop_last": False,
        "shuffle_buffer_size": 0,
    }


def trainer_source_for_report_schema(schema: str) -> str:
    if schema == "adgi-native-code-lm-training-report-v1":
        return _TRAINER_SOURCES["regular"]
    if schema == "adgi-native-code-lm-stream-report-v1":
        return _TRAINER_SOURCES["streaming"]
    raise ValueError("unsupported native-code training report schema")
