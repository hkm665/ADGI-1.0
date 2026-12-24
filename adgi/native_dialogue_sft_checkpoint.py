"""Safe base-checkpoint initialization for dialogue SFT."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .native_checkpoint import CHECKPOINT_SCHEMA
from .native_tokenizer import ByteBPETokenizer
from .native_training import load_native_checkpoint
from .native_transformer import NativeTransformerConfig, build_model


def load_dialogue_sft_base_checkpoint(
    path: str | Path, *, device: str = "cpu",
) -> dict[str, Any]:
    """Load a frozen, fingerprinted base checkpoint without restoring its optimizer."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"base checkpoint does not exist: {source}")

    # Restricted deserialization is used for both inspection and final loading.
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or invalid ADGI base checkpoint schema")

    config_data = payload.get("model_config")
    metadata = payload.get("tokenizer_metadata")
    manifest = payload.get("base_fingerprint_manifest")
    if not isinstance(config_data, dict):
        raise ValueError("base checkpoint is missing model_config")
    if not isinstance(metadata, dict):
        raise ValueError("base checkpoint is missing tokenizer metadata")
    if not isinstance(manifest, dict):
        raise ValueError("base checkpoint is missing the frozen base fingerprint manifest")

    config = NativeTransformerConfig(**config_data)
    config.validate()
    tokenizer = ByteBPETokenizer.from_metadata(metadata)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("base checkpoint tokenizer vocabulary does not match model_config")

    model = build_model(config)
    restored = load_native_checkpoint(
        source,
        model,
        map_location=device,
        expected_base_fingerprint_manifest=manifest,
        expected_tokenizer_metadata=metadata,
    )
    if restored.get("base_fingerprint_manifest") != manifest:
        raise ValueError("loaded base checkpoint fingerprint changed during restoration")
    return {
        "model": model,
        "config": config,
        "tokenizer": tokenizer,
        "tokenizer_metadata": metadata,
        "base_fingerprint_manifest": manifest,
        "parent_checkpoint_sha256": restored["checkpoint_file_sha256"],
        "initialization": "base_checkpoint",
    }


def build_dialogue_sft_checkpoint_metadata(
    base_metadata: dict[str, Any], *, train_jsonl_sha256: str,
    validation_jsonl_sha256: str, train_tree_ids_sha256: str,
    validation_tree_ids_sha256: str,
) -> dict[str, Any]:
    """Retain the frozen tokenizer identity while attaching new SFT lineage."""
    metadata = dict(base_metadata)
    metadata["corpus"] = {
        "kind": "dialogue_sft",
        "train_jsonl_sha256": train_jsonl_sha256,
        "validation_jsonl_sha256": validation_jsonl_sha256,
        "train_tree_ids_sha256": train_tree_ids_sha256,
        "validation_tree_ids_sha256": validation_tree_ids_sha256,
    }
    metadata["adgi_training_identity"] = {
        "objective": "multi-turn-natural-language-dialogue-sft",
        "train_jsonl_sha256": train_jsonl_sha256,
        "validation_jsonl_sha256": validation_jsonl_sha256,
    }
    return metadata
