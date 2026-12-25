"""Independently verify native-code training report checkpoint artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from experiments.adgi_model_output.verify_native_corpus_shards import verify_source_to_shards

from experiments.adgi_model_output.native_code_evaluation_contract import (
    EVALUATOR_VERSION,
    EVIDENCE_SCHEMA,
    evaluation_config,
    evaluation_source_identity,
    trainer_source_for_report_schema,
)


def verify_training_report(
    report_path: str | Path,
    *,
    source_corpus_path: str | Path | None = None,
    shard_dir: str | Path | None = None,
) -> dict[str, Any]:
    report_file = Path(report_path)
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise ValueError("training report must contain a JSON object")
    manifest = report.get("artifact_manifest")
    if not isinstance(manifest, Mapping):
        raise ValueError("training report artifact_manifest must be an object")
    history = report.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("training report history must be a non-empty list")
    best_history_epoch = None
    best_history_nll = None
    for index, entry in enumerate(history, start=1):
        if not isinstance(entry, Mapping):
            raise ValueError("training report history entries must be objects")
        epoch_value = entry.get("epoch")
        if isinstance(epoch_value, bool) or not isinstance(epoch_value, int) or epoch_value != index:
            raise ValueError("training report history epochs must be consecutive positive integers")
        validation_nll = entry.get("validation_nll_per_code")
        if (
            isinstance(validation_nll, bool)
            or not isinstance(validation_nll, (int, float))
            or not torch.isfinite(torch.tensor(float(validation_nll))).item()
            or validation_nll < 0
        ):
            raise ValueError("training report history validation NLL is invalid")
        if best_history_nll is None or validation_nll < best_history_nll:
            best_history_nll = float(validation_nll)
            best_history_epoch = index
    if report.get("schema") == "adgi-native-code-lm-training-report-v1":
        expected_best_epoch = report.get("best_epoch")
    elif report.get("schema") == "adgi-native-code-lm-stream-report-v1":
        best_info = report.get("best_checkpoint")
        expected_best_epoch = best_info.get("best_epoch") if isinstance(best_info, Mapping) else None
    else:
        raise ValueError("unsupported native-code training report schema")
    if (
        isinstance(expected_best_epoch, bool)
        or not isinstance(expected_best_epoch, int)
        or expected_best_epoch < 1
        or expected_best_epoch > len(history)
    ):
        raise ValueError("training report best epoch is invalid")
    if expected_best_epoch != best_history_epoch:
        raise ValueError("report best epoch does not match minimum validation NLL in history")

    verified: dict[str, Any] = {}
    best_checkpoint_payload: Mapping[str, Any] | None = None
    last_checkpoint_payload: Mapping[str, Any] | None = None
    for key in ("last_checkpoint", "best_checkpoint"):
        entry = manifest.get(key)
        if not isinstance(entry, Mapping):
            raise ValueError(f"training report artifact_manifest is missing {key}")
        filename = entry.get("file")
        if not isinstance(filename, str) or not filename or Path(filename).name != filename:
            raise ValueError(f"training report {key} filename must be a plain filename")
        artifact_path = report_file.parent / filename
        if not artifact_path.is_file():
            raise ValueError(f"training report artifact is missing: {filename}")
        digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        if entry.get("sha256") != digest:
            raise ValueError(f"training report artifact SHA-256 mismatch: {filename}")
        checkpoint = torch.load(artifact_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"checkpoint artifact must contain a mapping: {filename}")
        epoch_field = "epoch" if key == "last_checkpoint" else "best_epoch"
        epoch = checkpoint.get(epoch_field)
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError(f"checkpoint artifact epoch is invalid: {filename}")
        manifest_epoch = entry.get("epoch")
        if isinstance(manifest_epoch, bool) or not isinstance(manifest_epoch, int) or manifest_epoch != epoch:
            raise ValueError(f"training report artifact epoch mismatch: {filename}")
        if key == "last_checkpoint" and epoch != len(history):
            raise ValueError("last checkpoint epoch does not match report history length")
        if key == "best_checkpoint" and epoch != expected_best_epoch:
            raise ValueError("best checkpoint epoch does not match report best epoch")
        if key == "last_checkpoint":
            checkpoint_best_nll = checkpoint.get("best_validation_nll")
            if (
                isinstance(checkpoint_best_nll, bool)
                or not isinstance(checkpoint_best_nll, (int, float))
                or not torch.isfinite(torch.tensor(float(checkpoint_best_nll))).item()
                or not torch.isclose(
                    torch.tensor(float(checkpoint_best_nll), dtype=torch.float64),
                    torch.tensor(float(best_history_nll), dtype=torch.float64),
                    rtol=1e-7,
                    atol=1e-9,
                ).item()
            ):
                raise ValueError("last checkpoint best validation loss does not match report history")
            checkpoint_history = checkpoint.get("history")
            if not isinstance(checkpoint_history, list) or len(checkpoint_history) != len(history):
                raise ValueError("last checkpoint history does not match report history")
            for report_entry, checkpoint_entry in zip(history, checkpoint_history):
                if not isinstance(checkpoint_entry, Mapping):
                    raise ValueError("last checkpoint history entries must be objects")
                report_nll = report_entry["validation_nll_per_code"]
                checkpoint_nll = checkpoint_entry.get("validation_nll_per_code")
                checkpoint_epoch = checkpoint_entry.get("epoch")
                if (
                    isinstance(checkpoint_epoch, bool)
                    or not isinstance(checkpoint_epoch, int)
                    or checkpoint_epoch != report_entry["epoch"]
                    or isinstance(checkpoint_nll, bool)
                    or not isinstance(checkpoint_nll, (int, float))
                    or not torch.isfinite(torch.tensor(float(checkpoint_nll))).item()
                    or not torch.isclose(
                        torch.tensor(float(checkpoint_nll), dtype=torch.float64),
                        torch.tensor(float(report_nll), dtype=torch.float64),
                        rtol=1e-7,
                        atol=1e-9,
                    ).item()
                ):
                    raise ValueError("last checkpoint history does not match report history")
        else:
            best_validation = checkpoint.get("best_validation")
            checkpoint_best_nll = (
                best_validation.get("nll_per_code")
                if isinstance(best_validation, Mapping)
                else None
            )
            if (
                isinstance(checkpoint_best_nll, bool)
                or not isinstance(checkpoint_best_nll, (int, float))
                or not torch.isfinite(torch.tensor(float(checkpoint_best_nll))).item()
                or not torch.isclose(
                    torch.tensor(float(checkpoint_best_nll), dtype=torch.float64),
                    torch.tensor(float(best_history_nll), dtype=torch.float64),
                    rtol=1e-7,
                    atol=1e-9,
                ).item()
            ):
                raise ValueError("best checkpoint validation loss does not match report history")
        if key == "best_checkpoint":
            best_checkpoint_payload = checkpoint
        elif key == "last_checkpoint":
            last_checkpoint_payload = checkpoint
        verified[key] = {"file": filename, "sha256": digest, "epoch": epoch}

    report_model_config = report.get("model_config")
    report_training_config = report.get("training_config")
    if not isinstance(report_model_config, Mapping) or not isinstance(report_training_config, Mapping):
        raise ValueError("training report model_config and training_config must be objects")
    checkpoint_model_config = best_checkpoint_payload.get("model_config") if isinstance(best_checkpoint_payload, Mapping) else None
    if not isinstance(checkpoint_model_config, Mapping) or dict(checkpoint_model_config) != dict(report_model_config):
        raise ValueError("report model_config does not match best checkpoint model_config")
    report_release_binding = report.get("codebook_release_binding")
    if report_training_config.get("codebook_release_binding") != report_release_binding:
        raise ValueError("report codebook release binding does not match training_config")
    if best_checkpoint_payload.get("codebook_release_binding") != report_release_binding:
        raise ValueError("report codebook release binding does not match best checkpoint")
    if last_checkpoint_payload.get("codebook_release_binding") != report_release_binding:
        raise ValueError("report codebook release binding does not match last checkpoint")
    if report_release_binding is not None:
        last_training_config = last_checkpoint_payload.get("training_config")
        if not isinstance(last_training_config, Mapping) or last_training_config.get("codebook_release_binding") != report_release_binding:
            raise ValueError("last checkpoint codebook release binding does not match report")

    if report["schema"] == "adgi-native-code-lm-training-report-v1":
        report_best_validation = report.get("best_validation")
    else:
        report_best_info = report.get("best_checkpoint")
        report_best_validation = (
            report_best_info.get("best_validation")
            if isinstance(report_best_info, Mapping)
            else None
        )
    checkpoint_best_validation = (
        best_checkpoint_payload.get("best_validation")
        if isinstance(best_checkpoint_payload, Mapping)
        else None
    )
    if not isinstance(report_best_validation, Mapping) or not isinstance(checkpoint_best_validation, Mapping):
        raise ValueError("training report best validation metrics must be objects")
    for metric, checkpoint_value in checkpoint_best_validation.items():
        report_value = report_best_validation.get(metric)
        if isinstance(checkpoint_value, bool) or isinstance(report_value, bool):
            matches = type(report_value) is type(checkpoint_value) and report_value == checkpoint_value
        elif isinstance(checkpoint_value, (int, float)):
            matches = (
                isinstance(report_value, (int, float))
                and torch.isfinite(torch.tensor(float(checkpoint_value))).item()
                and torch.isfinite(torch.tensor(float(report_value))).item()
                and torch.isclose(
                    torch.tensor(float(checkpoint_value), dtype=torch.float64),
                    torch.tensor(float(report_value), dtype=torch.float64),
                    rtol=1e-7,
                    atol=1e-9,
                ).item()
            )
        else:
            matches = report_value == checkpoint_value
        if not matches:
            raise ValueError(f"report best_validation does not match best checkpoint: {metric}")

    test_metrics = report.get("test")
    if not isinstance(test_metrics, Mapping):
        raise ValueError("training report test metrics must be an object")
    evaluated = report.get("test_evaluated_checkpoint")
    best_artifact = verified["best_checkpoint"]
    if not isinstance(evaluated, Mapping):
        raise ValueError("training report is missing test_evaluated_checkpoint")
    if (
        evaluated.get("file") != best_artifact["file"]
        or evaluated.get("sha256") != best_artifact["sha256"]
        or isinstance(evaluated.get("epoch"), bool)
        or not isinstance(evaluated.get("epoch"), int)
        or evaluated.get("epoch") != best_artifact["epoch"]
    ):
        raise ValueError("test metrics are not bound to the verified best checkpoint")
    evidence = report.get("test_evaluation_evidence")
    if not isinstance(evidence, Mapping) or evidence.get("schema") != EVIDENCE_SCHEMA:
        raise ValueError("training report is missing versioned test evaluation evidence")
    if evidence.get("status") != "inputs-preserved-replay-pending" or evidence.get("split") != "test":
        raise ValueError("test evaluation evidence status or split is invalid")
    if evidence.get("evaluator_version") != EVALUATOR_VERSION:
        raise ValueError("test evaluation evaluator version is unsupported")
    expected_source = evaluation_source_identity(
        trainer_source_for_report_schema(report.get("schema"))
    )
    if evidence.get("evaluator_source") != expected_source:
        raise ValueError("test evaluation evaluator source identity mismatch")
    runtime = evidence.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("test evaluation runtime identity must be an object")
    if runtime.get("device_type") not in ("cpu", "cuda", "mps", "xpu"):
        raise ValueError("test evaluation runtime device_type is invalid")
    if not isinstance(runtime.get("torch_version"), str) or not runtime["torch_version"]:
        raise ValueError("test evaluation runtime torch_version is invalid")
    def verify_evidence_file(key: str) -> tuple[Path, Mapping[str, Any]]:
        item = evidence.get(key)
        if not isinstance(item, Mapping):
            raise ValueError(f"test evaluation evidence {key} must be an object")
        filename = item.get("file")
        if not isinstance(filename, str) or not filename or Path(filename).name != filename:
            raise ValueError(f"test evaluation evidence {key} filename must be a plain filename")
        path = report_file.parent / filename
        if not path.is_file():
            raise ValueError(f"test evaluation evidence file is missing: {filename}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if item.get("sha256") != digest:
            raise ValueError(f"test evaluation evidence SHA-256 mismatch: {filename}")
        return path, item
    data_path, data_info = verify_evidence_file("data")
    codebook_path, _ = verify_evidence_file("codebook")
    if report["schema"] == "adgi-native-code-lm-stream-report-v1":
        source_manifest_path, source_manifest_info = verify_evidence_file("source_manifest")
        if (
            source_manifest_info.get("sha256") != evidence.get("source_shard_manifest_sha256")
            or source_manifest_info.get("sha256") != report.get("shard_manifest_sha256")
        ):
            raise ValueError("preserved source manifest does not match the reported shard manifest SHA-256")
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if not isinstance(source_manifest, Mapping) or source_manifest.get("schema") not in (
            "adgi-native-corpus-shards-v1",
            "adgi-native-corpus-shards-v2",
            "adgi-native-corpus-shards-v3",
            "adgi-native-corpus-shards-v4",
            "adgi-native-corpus-shards-v5",
        ):
            raise ValueError("preserved source shard manifest is invalid")
        if source_manifest.get("schema") in ("adgi-native-corpus-shards-v4", "adgi-native-corpus-shards-v5"):
            source_digest = source_manifest.get("source_corpus_sha256")
            source_bytes = source_manifest.get("source_corpus_bytes")
            if not isinstance(source_digest, str) or len(source_digest) != 64 or any(ch not in "0123456789abcdef" for ch in source_digest):
                raise ValueError("preserved source manifest corpus SHA-256 is invalid")
            if isinstance(source_bytes, bool) or not isinstance(source_bytes, int) or source_bytes < 1:
                raise ValueError("preserved source manifest corpus byte length is invalid")
            if (
                source_manifest.get("generation_id") != evidence.get("source_generation_id")
                or source_digest != evidence.get("source_corpus_sha256")
                or source_bytes != evidence.get("source_corpus_bytes")
            ):
                raise ValueError("preserved source manifest original corpus identity does not match report evidence")
        manifest_shards = source_manifest.get("shard_sha256")
        if not isinstance(manifest_shards, Mapping):
            raise ValueError("preserved source shard manifest is missing shard hashes")
        if (
            manifest_shards.get("test") != data_info.get("sha256")
            or manifest_shards.get("test") != evidence.get("source_test_shard_sha256")
            or manifest_shards.get("test") != report.get("shard_sha256", {}).get("test")
        ):
            raise ValueError("preserved test data does not match the preserved source manifest")
    declared_evaluation_config = evidence.get("evaluation_config")
    expected_evaluation_config = evaluation_config(
        report["schema"], dict(report_training_config), dict(report_model_config)
    )
    if not isinstance(declared_evaluation_config, Mapping) or dict(declared_evaluation_config) != expected_evaluation_config:
        raise ValueError("test evaluation configuration does not match the deterministic evaluation contract")
    evidence_batch_size = evidence.get("batch_size")
    configured_batch_size = report_training_config.get("batch_size")
    evidence_max_length = evidence.get("max_sequence_length")
    configured_max_length = report_model_config.get("max_sequence_length")
    for field, value in (("batch_size", evidence_batch_size), ("training_config.batch_size", configured_batch_size),
                         ("max_sequence_length", evidence_max_length), ("model_config.max_sequence_length", configured_max_length)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"test evaluation {field} must be a positive integer")
    if evidence_batch_size != configured_batch_size:
        raise ValueError("test evaluation batch_size does not match training_config")
    if evidence_max_length != configured_max_length:
        raise ValueError("test evaluation max_sequence_length does not match model_config")
    records = []
    with data_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, Mapping) or not isinstance(row.get("document_id"), str) or not isinstance(row.get("text"), str):
                raise ValueError(f"test evidence JSONL record {line_number} is invalid")
            records.append({"document_id": row["document_id"], "text": row["text"]})
    declared_records = data_info.get("records")
    if isinstance(declared_records, bool) or not isinstance(declared_records, int) or declared_records != len(records) or data_info.get("bytes") != data_path.stat().st_size:
        raise ValueError("test evaluation evidence data accounting mismatch")
    codebook_metadata = json.loads(codebook_path.read_text(encoding="utf-8"))
    if not isinstance(codebook_metadata, Mapping):
        raise ValueError("test evaluation codebook metadata must be an object")
    from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec
    codec = FixedWidthNaturalLanguageCodec.from_metadata(dict(codebook_metadata))
    if codec.codebook_sha256 != report.get("codebook_sha256"):
        raise ValueError("test evaluation evidence codebook does not match report")
    if report_release_binding is not None:
        from adgi.codebook_registry import verify_checkpoint_release_binding
        if not verify_checkpoint_release_binding(codec, report_release_binding):
            raise ValueError("training report codebook release identity is invalid")
    if report["schema"] == "adgi-native-code-lm-training-report-v1":
        if evidence.get("source_corpus_sha256") != report.get("corpus_sha256"):
            raise ValueError("test evaluation evidence source corpus identity mismatch")
        canonical = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != evidence.get("test_split_sha256"):
            raise ValueError("test evaluation evidence source corpus digest mismatch")
    else:
        source_test_shard_sha256 = evidence.get("source_test_shard_sha256")
        if (
            evidence.get("source_shard_manifest_sha256") != report.get("shard_manifest_sha256")
            or source_test_shard_sha256 != report.get("shard_sha256", {}).get("test")
        ):
            raise ValueError("streaming test evaluation evidence source shard identity mismatch")
    if (source_corpus_path is None) != (shard_dir is None):
        raise ValueError("source corpus and shard directory must be supplied together")
    source_to_shard_result = None
    if source_corpus_path is not None:
        if report["schema"] != "adgi-native-code-lm-stream-report-v1":
            raise ValueError("source-to-shard replay is only supported for streaming training reports")
        source_to_shard_result = verify_source_to_shards(
            source_corpus_path,
            shard_dir,
            generation_id=evidence.get("source_generation_id"),
        )
        if (
            source_to_shard_result["source_corpus_sha256"] != evidence.get("source_corpus_sha256")
            or source_to_shard_result["generation_id"] != evidence.get("source_generation_id")
            or source_to_shard_result["shard_sha256"].get("test") != evidence.get("source_test_shard_sha256")
            or source_to_shard_result["shard_sha256"].get("test") != report.get("shard_sha256", {}).get("test")
        ):
            raise ValueError("source-to-shard replay does not match the training report evidence")
        source_manifest_path = Path(shard_dir) / "generations" / source_to_shard_result["generation_id"] / "manifest.json"
        if hashlib.sha256(source_manifest_path.read_bytes()).hexdigest() != evidence.get("source_shard_manifest_sha256"):
            raise ValueError("source-to-shard replay manifest does not match the training report evidence")
    return {
        "valid": True,
        "source_to_shard_replay_verified": source_to_shard_result is not None,
        "source_to_shard_replay": source_to_shard_result,
        "verification_scope": (
            "artifact-integrity-input-preservation-and-source-to-shard-replay"
            if source_to_shard_result is not None
            else "artifact-integrity-and-input-preservation"
        ),
        "test_metrics_replay_verified": False,
        "artifacts": verified,
        "test_evaluated_checkpoint": dict(evaluated),
        "test_evaluation_evidence": {
            "data_sha256": data_info["sha256"],
            "records": len(records),
            "status": evidence["status"],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", help="Path to training_report.json or stream_training_report.json")
    parser.add_argument("--source-corpus", help="Original JSONL corpus for independent source-to-shard replay")
    parser.add_argument("--shard-dir", help="Prepared immutable shard-generation root")
    args = parser.parse_args(argv)
    result = verify_training_report(
        args.report,
        source_corpus_path=args.source_corpus,
        shard_dir=args.shard_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
