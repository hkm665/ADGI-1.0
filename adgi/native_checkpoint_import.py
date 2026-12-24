"""Fail-closed, byte-preserving import of legacy native checkpoints into CheckpointStore.

This operation archives an existing checkpoint without training or rewriting it.
It deliberately reports missing resume-critical state instead of manufacturing it.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from .checkpoint_store import CheckpointStore
from .native_checkpoint_store import _stable_checkpoint_state_digest
from .native_training import CHECKPOINT_SCHEMA


def import_native_checkpoint_file_to_store(
    store: CheckpointStore,
    session_id: str,
    owner: str,
    checkpoint_path: str | os.PathLike[str],
    *,
    lease_seconds: float = 300.0,
    idempotency_key: str = "legacy-checkpoint-import-v1",
) -> dict[str, Any]:
    """Commit original checkpoint bytes as generation one (or CAS successor).

    The payload is never reserialized. A successful import proves integrity and
    schema readability, not that every historical training-state component is
    present or that the checkpoint is resumable under a particular run identity.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to import native checkpoints")
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        file_digest = hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            file_digest.update(chunk)
        after_hash = os.fstat(stream.fileno())
        stable = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, key) != getattr(after_hash, key) for key in stable):
            raise ValueError("checkpoint changed while computing its source digest")
        source_sha256 = file_digest.hexdigest()
        stream.seek(0)
        payload = torch.load(stream, map_location="cpu", weights_only=True)
        after_load = os.fstat(stream.fileno())
        if any(getattr(before, key) != getattr(after_load, key) for key in stable):
            raise ValueError("checkpoint changed while validating its source payload")
        stream.seek(0)
        raw_bytes = stream.read()

    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or invalid ADGI native checkpoint schema")
    config = payload.get("model_config")
    model_state = payload.get("model_state")
    training_state = payload.get("training_state")
    tokenizer = payload.get("tokenizer_metadata")
    if not isinstance(config, dict) or not config:
        raise ValueError("checkpoint model_config is missing or malformed")
    if not isinstance(model_state, dict) or not model_state:
        raise ValueError("checkpoint model_state is missing or malformed")
    if not isinstance(training_state, dict):
        raise ValueError("checkpoint training_state is missing or malformed")
    if not isinstance(tokenizer, dict):
        raise ValueError("checkpoint tokenizer_metadata is missing or malformed")

    capabilities = {
        "optimizer_state": isinstance(payload.get("optimizer_state"), dict),
        "runtime_rng_state": isinstance(payload.get("runtime_state"), dict)
            and payload["runtime_state"].get("schema") == "adgi-runtime-rng-v1",
        "execution_profile": isinstance(payload.get("execution_profile"), dict),
        "data_source_state": isinstance(payload.get("data_source_state"), dict),
        "base_fingerprint_manifest": isinstance(payload.get("base_fingerprint_manifest"), dict),
        "continual_learning_state": isinstance(payload.get("continual_learning_state"), dict),
        "replay_buffer_state": isinstance(payload.get("replay_buffer_state"), dict),
        "sampler_state": isinstance(training_state.get("sampler"), dict),
        "training_progress": (
            isinstance(training_state.get("completed_epochs"), int)
            and not isinstance(training_state.get("completed_epochs"), bool)
            and training_state["completed_epochs"] >= 0
            and isinstance(training_state.get("global_step"), int)
            and not isinstance(training_state.get("global_step"), bool)
            and training_state["global_step"] >= 0
        ),
    }
    missing = sorted(key for key, present in capabilities.items() if not present)
    state_digest = _stable_checkpoint_state_digest(payload)
    metadata = {
        "native_checkpoint_schema": CHECKPOINT_SCHEMA,
        "model_config": config,
        "tokenizer_metadata": tokenizer,
        "checkpoint_state_sha256": state_digest,
        "import": {
            "schema": "adgi-native-checkpoint-import-v1",
            "source_file_sha256": source_sha256,
            "source_size_bytes": len(raw_bytes),
            "byte_preserving": True,
            "resume_field_status": "field_presence_complete" if not missing else "incomplete_fields",
            "missing_resume_fields": missing,
            "capabilities": capabilities,
        },
    }

    lease = store.acquire_lease(session_id, owner, lease_seconds=lease_seconds)
    try:
        committed = store.commit_checkpoint(
            session_id, owner, lease["fencing_token"],
            expected_generation=lease["generation"],
            expected_parent_digest=lease["head_digest"],
            idempotency_key=idempotency_key,
            payload=raw_bytes,
            metadata=metadata,
        )
        return {
            **committed,
            "source_file_sha256": source_sha256,
            "checkpoint_state_sha256": state_digest,
            "byte_preserving": True,
            "resume_field_status": metadata["import"]["resume_field_status"],
            "missing_resume_fields": missing,
            "capabilities": capabilities,
        }
    finally:
        try:
            store.release_lease(session_id, owner, lease["fencing_token"])
        except Exception:
            # Preserve the original import/commit exception; expired fences are
            # already unusable and can be reacquired by the next operator.
            pass
