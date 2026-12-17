"""Stable architecture/tokenizer fingerprints for ADGI training lineage.

These fingerprints identify compatibility-critical artifacts. They deliberately
exclude corpus/batch lineage so later training batches can use new data without
pretending the architecture or tokenizer changed.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

FINGERPRINT_SCHEMA = "adgi-base-fingerprint-v1"
ARCHITECTURE_SCHEMA = "adgi-native-transformer-architecture-v1"


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    """Return a deterministic SHA-256 for JSON-compatible metadata."""
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _tokenizer_metadata(tokenizer: Any = None, *, metadata: Mapping | None = None) -> dict:
    if metadata is not None:
        if not isinstance(metadata, Mapping):
            raise TypeError("tokenizer metadata must be a mapping")
        # Corpus/batch lineage and the derived training identity are deliberately
        # excluded: the base fingerprint identifies architecture + tokenizer only.
        clean = dict(metadata)
        clean.pop("corpus", None)
        clean.pop("adgi_training_identity", None)
        return clean
    if hasattr(tokenizer, "to_metadata"):
        metadata = tokenizer.to_metadata()
        if not isinstance(metadata, Mapping):
            raise TypeError("tokenizer.to_metadata() must return a mapping")
        return dict(metadata)
    # ByteTokenizer is intentionally represented by its complete fixed
    # byte-level contract, not just vocab_size.
    if tokenizer.__class__.__name__ == "ByteTokenizer":
        return {
            "tokenizer": "adgi-utf8-byte-tokenizer-v1",
            "vocab_size": int(tokenizer.vocab_size),
            "special_tokens": {
                "pad": int(tokenizer.PAD), "bos": int(tokenizer.BOS),
                "eos": int(tokenizer.EOS), "unk": int(tokenizer.UNK),
            },
            "encoding": "utf-8 bytes mapped to token_id=byte+4",
        }
    raise TypeError("tokenizer must expose to_metadata() or be ADGI ByteTokenizer")


def _architecture_payload(config: Any, model: Any | None) -> dict:
    if hasattr(config, "to_dict"):
        config_data = config.to_dict()
    elif hasattr(config, "__dataclass_fields__"):
        from dataclasses import asdict
        config_data = asdict(config)
    elif isinstance(config, Mapping):
        config_data = dict(config)
    else:
        raise TypeError("config must be a mapping or expose to_dict()")
    # Activation checkpointing is an execution policy, not an architecture
    # dimension; keep it out of the immutable base-model fingerprint.
    config_data.pop("activation_checkpointing", None)
    # Preserve the legacy base fingerprint for models with no reserved rows;
    # non-empty reserved-row policies are architecture-critical and stay bound.
    if not config_data.get("reserved_token_ids"):
        config_data.pop("reserved_token_ids", None)
    payload = {
        "schema": ARCHITECTURE_SCHEMA,
        "config": config_data,
    }
    if model is not None:
        named_parameters = model.named_parameters()
        payload["parameter_schema"] = [
            {"name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype)}
            for name, parameter in sorted(named_parameters, key=lambda item: item[0])
        ]
    return payload


def build_base_fingerprint_manifest(
    config: Any, tokenizer: Any = None, model: Any | None = None, *,
    tokenizer_metadata: Mapping | None = None,
) -> dict:
    """Build an immutable identity manifest for the architecture and tokenizer.

    Training corpus, replay contents, MRKE round and run IDs are intentionally
    not inputs: they belong to separate lineage identities.
    """
    architecture = _architecture_payload(config, model)
    tokenizer_data = _tokenizer_metadata(tokenizer, metadata=tokenizer_metadata)
    architecture_fingerprint = canonical_sha256(architecture)
    tokenizer_fingerprint = canonical_sha256(tokenizer_data)
    identity = {
        "schema": FINGERPRINT_SCHEMA,
        "architecture_fingerprint": architecture_fingerprint,
        "tokenizer_fingerprint": tokenizer_fingerprint,
    }
    return {
        **identity,
        "base_fingerprint": canonical_sha256(identity),
        "architecture": architecture,
        "tokenizer": tokenizer_data,
    }


def validate_base_fingerprint_manifest(
    manifest: Mapping, config: Any, tokenizer: Any = None, model: Any | None = None, *,
    tokenizer_metadata: Mapping | None = None,
) -> None:
    """Fail closed if a supplied manifest differs from current model/tokenizer."""
    if not isinstance(manifest, Mapping) or manifest.get("schema") != FINGERPRINT_SCHEMA:
        raise ValueError("unsupported or missing ADGI base fingerprint manifest")
    expected = build_base_fingerprint_manifest(
        config, tokenizer, model, tokenizer_metadata=tokenizer_metadata,
    )
    for field in (
        "architecture_fingerprint", "tokenizer_fingerprint", "base_fingerprint",
    ):
        if manifest.get(field) != expected[field]:
            raise ValueError(f"ADGI base fingerprint mismatch: {field}")
    if manifest.get("architecture") != expected["architecture"]:
        raise ValueError("ADGI base fingerprint architecture payload mismatch")
    if manifest.get("tokenizer") != expected["tokenizer"]:
        raise ValueError("ADGI base fingerprint tokenizer payload mismatch")
