"""Derive sparse-LCSI evaluation checkpoints from a trained dense-LCSI CMR checkpoint.

The Transformer trunk and selected physical-layer readers are copied exactly.
Readers on omitted layers are the only model parameters removed. Optimizer state
is deliberately reset because the target parameter topology has changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch

from adgi.long_context_causal import (
    LongContextCausalTrainer,
    load_long_context_causal_checkpoint,
    save_long_context_causal_checkpoint,
)
from adgi.native_transformer import NativeTransformerConfig, build_model

_READER_KEY = re.compile(r"^model\.layers\.(\d+)\.cognitive_state_")
_READER_KEY = re.compile(r"^model\\.layers\\.(\\d+)\\.cognitive_state_")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _build_trainer(config: NativeTransformerConfig, identity: dict[str, Any], device):
    model = build_model(config).to(device)
    return LongContextCausalTrainer(
        model,
        chunk_size=identity["chunk_size"],
        memory_slots=identity["memory_slots"],
        chunk_latent_count=identity["chunk_latent_count"],
        activation_checkpointing=identity["activation_checkpointing"],
        gradient_horizon_chunks=identity["gradient_horizon_chunks"],
        memory_backend=identity["memory_backend"],
        causal_retrieval_slots=identity["causal_retrieval_slots"],
        causal_temporal_decay=identity["causal_temporal_decay"],
        memory_aux_loss_coefficient=identity["memory_aux_loss_coefficient"],
    ).to(device)


def derive_sparse_lcsi_checkpoint(
    source_checkpoint: str | Path,
    source_report: str | Path,
    output_checkpoint: str | Path,
    output_report: str | Path,
    *,
    layer_indices: tuple[int, ...] | list[int],
    device: str = "cpu",
) -> dict[str, Any]:
    """Create one sparse variant without reinitializing any retained parameter."""
    source_checkpoint = Path(source_checkpoint)
    source_report = Path(source_report)
    output_checkpoint = Path(output_checkpoint)
    output_report = Path(output_report)
    resolved_sources = {source_checkpoint.resolve(), source_report.resolve()}
    resolved_outputs = {output_checkpoint.resolve(), output_report.resolve()}
    if len(resolved_outputs) != 2 or resolved_sources.intersection(resolved_outputs):
        raise ValueError("output paths must be distinct and must not overwrite either source input")
    if not source_checkpoint.is_file() or not source_report.is_file():
        raise FileNotFoundError("source checkpoint and its matching training report are required")
    report = json.loads(source_report.read_text(encoding="utf-8"))
    if report.get("schema") != "adgi-multidocument-cmr-pretrain-v1":
        raise ValueError("unsupported source CMR report schema")
    if report.get("status") != "MEASURED":
        raise ValueError("source CMR report is not a measured run")
    source_config_data = report.get("model_config")
    if not isinstance(source_config_data, dict):
        raise ValueError("source report is missing model_config")
    source_config = NativeTransformerConfig(**source_config_data)
    source_config.validate()
    if not source_config.enable_lcsi or source_config.lcsi_layer_indices is not None:
        raise ValueError("source checkpoint must be a dense all-layer LCSI model")
    indices = tuple(layer_indices)
    if not indices or any(isinstance(i, bool) or not isinstance(i, int) for i in indices):
        raise ValueError("layer_indices must be a non-empty sequence of integer physical layers")
    if tuple(sorted(set(indices))) != indices:
        raise ValueError("layer_indices must be strictly increasing and unique")
    if indices[0] < 0 or indices[-1] >= source_config.n_layers:
        raise ValueError("layer_indices are outside the source model's physical layer range")

    payload = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("identity"), dict):
        raise ValueError("source checkpoint is missing its identity")
    identity = payload["identity"]
    if report.get("data_manifest_sha256") != identity.get("data_manifest_sha256"):
        raise ValueError("source report and checkpoint data-manifest identity do not match")
    if report.get("tokenizer_sha256") != identity.get("tokenizer_fingerprint"):
        raise ValueError("source report and checkpoint tokenizer identity do not match")
    metadata = payload.get("metadata", {}).get("tokenizer")
    if not isinstance(metadata, dict):
        raise ValueError("source checkpoint is missing tokenizer/provenance metadata")
        raise RuntimeError("unreachable empty checkpoint digest")
    source_digest = _sha256_file(source_checkpoint)

    optimizer_config = report.get("optimizer_config")
    precision_config = report.get("precision_config")
    if not isinstance(optimizer_config, dict) or optimizer_config.get("name") != "AdamW":
        raise ValueError("source report must contain the supported AdamW optimizer contract")
    if not isinstance(precision_config, dict):
        raise ValueError("source report is missing precision_config")
    if report.get("corpus_rights_approval") != metadata.get("corpus_rights_approval"):
        raise ValueError("source report and checkpoint rights provenance do not match")

    source_trainer = _build_trainer(source_config, identity, device)
    source_optimizer = torch.optim.AdamW(
        source_trainer.parameters(),
        lr=float(optimizer_config["learning_rate"]),
        weight_decay=float(optimizer_config["weight_decay"]),
    )
    # This strict restore validates the full dense checkpoint before any pruning.
    load_long_context_causal_checkpoint(
        str(source_checkpoint),
        source_trainer,
        optimizer=source_optimizer,
        tokenizer_fingerprint=identity["tokenizer_fingerprint"],
        data_manifest_sha256=identity["data_manifest_sha256"],
        map_location=device,
        optimizer_config=optimizer_config,
        tokenizer_metadata=metadata,
        precision_config=precision_config,
    )
    source_state = source_trainer.state_dict()

    target_config_data = source_config.to_dict()
    target_config_data["lcsi_layer_indices"] = list(indices)
    target_config = NativeTransformerConfig(**target_config_data)
    target_config.validate()
    target_trainer = _build_trainer(target_config, identity, device)
    target_state = target_trainer.state_dict()

    missing_from_target = sorted(set(source_state) - set(target_state))
    unexpected_missing = []
    removed_by_layer: dict[int, list[str]] = {}
    for key in missing_from_target:
        match = _READER_KEY.match(key)
        if match is None:
            unexpected_missing.append(key)
            continue
        layer = int(match.group(1))
        if layer in indices:
            unexpected_missing.append(key)
            continue
        removed_by_layer.setdefault(layer, []).append(key)
    if unexpected_missing:
        raise ValueError(
            "sparse conversion would remove non-reader or selected-layer parameters: "
            + ", ".join(unexpected_missing[:12])
        )
    if not removed_by_layer:
        raise ValueError("sparse conversion removed no per-layer reader parameters")

    absent_from_source = sorted(set(target_state) - set(source_state))
    if absent_from_source:
        raise ValueError("sparse target unexpectedly requires new parameters: " + ", ".join(absent_from_source[:12]))
    for key, target_value in target_state.items():
        source_value = source_state[key]
        if source_value.shape != target_value.shape or source_value.dtype != target_value.dtype:
            raise ValueError(f"retained parameter shape/dtype changed during sparse conversion: {key}")
    target_trainer.load_state_dict(
        {key: source_state[key] for key in target_state},
        strict=True,
    )

    # New topology means optimizer slots are intentionally not copied.
    target_optimizer = torch.optim.AdamW(
        target_trainer.parameters(),
        lr=float(optimizer_config["learning_rate"]),
        weight_decay=float(optimizer_config["weight_decay"]),
    )
    removed_reader_tensor_count = sum(len(keys) for keys in removed_by_layer.values())
    removed_reader_parameter_count = sum(
        source_state[key].numel() for keys in removed_by_layer.values() for key in keys
    )
    source_parameter_count = sum(parameter.numel() for parameter in source_trainer.parameters())
    retained_parameter_count = sum(parameter.numel() for parameter in target_trainer.parameters())
    if source_parameter_count - retained_parameter_count != removed_reader_parameter_count:
        raise RuntimeError("sparse conversion parameter-count delta does not match removed reader tensors")

    variant_metadata = {
        **metadata,
        "lcsi_sparse_variant": {
            "schema": "adgi-lcsi-sparse-variant-v1",
            "source_checkpoint_sha256": source_digest,
            "source_global_step": int(payload["global_step"]),
            "source_model_config_sha256": identity["model_config_sha256"],
            "selected_physical_layer_indices": list(indices),
            "removed_reader_tensor_count": removed_reader_tensor_count,
            "removed_reader_parameter_count": removed_reader_parameter_count,
            "optimizer_state_reset": True,
        },
    }
    save_long_context_causal_checkpoint(
        str(output_checkpoint),
        target_trainer,
        optimizer=target_optimizer,
        tokenizer_fingerprint=identity["tokenizer_fingerprint"],
        data_manifest_sha256=identity["data_manifest_sha256"],
        global_step=0,
        tokenizer_metadata=variant_metadata,
        optimizer_config=optimizer_config,
        precision_config=precision_config,
    )
    result = {
        "schema": "adgi-lcsi-sparse-variant-report-v1",
        "status": "DERIVED_NOT_TRAINED",
        "source_checkpoint": str(source_checkpoint),
        "source_checkpoint_sha256": source_digest,
        "source_global_step": int(payload["global_step"]),
        "source_model_config_sha256": identity["model_config_sha256"],
        "target_model_config": target_config.to_dict(),
        "selected_physical_layer_indices": list(indices),
        "removed_reader_parameters_by_layer": {
            str(layer): sorted(keys) for layer, keys in sorted(removed_by_layer.items())
        },
        "removed_reader_tensor_count": removed_reader_tensor_count,
        "removed_reader_parameter_count": removed_reader_parameter_count,
        "source_trainable_parameter_count": source_parameter_count,
        "retained_parameter_count": retained_parameter_count,
        "optimizer_state_reset": True,
        "optimizer_state_reset_reason": "parameter topology changed; this is a derived evaluation variant, not an optimizer-resume checkpoint",
        "checkpoint": str(output_checkpoint),
    }
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--source-report", required=True)
    parser.add_argument("--layers", required=True, help="comma-separated zero-based physical layer indices")
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--output-report", required=True)
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        indices = tuple(int(value.strip()) for value in args.layers.split(",") if value.strip())
    except ValueError as exc:
        raise SystemExit(f"invalid --layers: {exc}") from exc
    result = derive_sparse_lcsi_checkpoint(
        args.source_checkpoint,
        args.source_report,
        args.output_checkpoint,
        args.output_report,
        layer_indices=indices,
        device=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
