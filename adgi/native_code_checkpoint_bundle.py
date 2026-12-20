"""Crash-consistent publication of migrated native-code checkpoints.

This module provides the durable bundle layer only. It deliberately does not
perform model construction or optimizer migration; callers pass a fully
migrated checkpoint mapping and its migration manifest.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import uuid
from typing import Mapping

BUNDLE_SCHEMA = "adgi-native-code-checkpoint-bundle-v1"
MIGRATION_SCHEMA = "adgi-native-code-checkpoint-migration-v1"
_POINTER_NAME = "CURRENT"
_LOCK_NAME = ".migration.lock"


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_directory(path: Path) -> bool:
    """Flush directory metadata where the platform exposes directory handles."""
    if os.name == "nt":
        return False
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return True


def _write_fsynced(path: Path, data: bytes, *, exclusive: bool = True) -> None:
    flags = os.O_WRONLY | os.O_CREAT
    flags |= os.O_EXCL if exclusive else os.O_TRUNC
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _strict_json(data: bytes) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=pairs,
        parse_constant=lambda token: (_ for _ in ()).throw(
            ValueError(f"non-finite JSON constant: {token}")
        ),
    )
    if not isinstance(value, dict):
        raise ValueError("manifest must be a JSON object")
    return value


def _current_generation(root: Path) -> str | None:
    pointer = root / _POINTER_NAME
    if not pointer.exists():
        return None
    raw = pointer.read_text(encoding="ascii")
    if not raw.endswith("\n") or raw.count("\n") != 1:
        raise ValueError("CURRENT pointer must contain exactly one newline-terminated generation ID")
    generation = raw[:-1]
    if not generation or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in generation):
        raise ValueError("CURRENT pointer contains an invalid generation ID")
    return generation


def _checkpoint_bytes(payload: Mapping[str, object]) -> bytes:
    import io
    import torch

    buffer = io.BytesIO()
    torch.save(dict(payload), buffer)
    return buffer.getvalue()


def _load_checkpoint(path: Path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)



def _checkpoint_model_digest(state: Mapping[str, object]) -> str:
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        if not torch.is_tensor(value):
            raise ValueError(f"checkpoint model state entry is not a tensor: {name}")
        tensor = value.detach().cpu().contiguous().clone()
        digest.update(name.encode("utf-8") + bytes([0]))
        digest.update(str(tensor.dtype).encode("ascii") + bytes([0]))
        digest.update(_canonical(list(tensor.shape)) + bytes([0]))
        digest.update(bytes(tensor.untyped_storage()))
    return digest.hexdigest()


def _checkpoint_optimizer_digest(optimizer_state: Mapping[str, object], parameter_groups) -> str:
    import torch

    groups = optimizer_state.get("param_groups")
    states = optimizer_state.get("state")
    if not isinstance(groups, list) or not isinstance(states, Mapping) or not isinstance(parameter_groups, list):
        raise ValueError("checkpoint optimizer state or parameter-name groups are malformed")
    if len(groups) != len(parameter_groups):
        raise ValueError("checkpoint optimizer parameter-group count mismatch")
    digest = hashlib.sha256()
    seen_ids = set()
    seen_names = set()
    for group_index, (group, names) in enumerate(zip(groups, parameter_groups)):
        params = group.get("params") if isinstance(group, Mapping) else None
        if not isinstance(params, list) or not isinstance(names, list) or len(params) != len(names):
            raise ValueError("checkpoint optimizer parameter-name layout mismatch")
        digest.update(_canonical({"group_index": group_index, "parameter_count": len(params)}))
        for parameter_id, name in zip(params, names):
            if isinstance(parameter_id, bool) or not isinstance(parameter_id, int) or parameter_id < 0:
                raise ValueError("checkpoint optimizer parameter ID is invalid")
            if parameter_id in seen_ids:
                raise ValueError("checkpoint optimizer parameter appears in multiple groups")
            seen_ids.add(parameter_id)
            if not isinstance(name, str) or not name or name in seen_names:
                raise ValueError("checkpoint optimizer parameter name is invalid or duplicated")
            seen_names.add(name)
            digest.update(name.encode("utf-8") + bytes([0]))
            state = states.get(parameter_id, {})
            if not isinstance(state, Mapping):
                raise ValueError("checkpoint optimizer parameter state is malformed")
            for state_name, value in sorted(state.items()):
                if not isinstance(state_name, str) or not state_name:
                    raise ValueError("checkpoint optimizer state key is invalid")
                digest.update(state_name.encode("utf-8") + bytes([0]))
                if torch.is_tensor(value):
                    tensor = value.detach().cpu().contiguous().clone()
                    digest.update(str(tensor.dtype).encode("ascii") + bytes([0]))
                    digest.update(_canonical(list(tensor.shape)) + bytes([0]))
                    digest.update(bytes(tensor.untyped_storage()))
                else:
                    digest.update(_canonical(value))
                digest.update(bytes([0]))
    if any(
        isinstance(key, bool) or not isinstance(key, int) or key not in seen_ids
        for key in states
    ):
        raise ValueError("checkpoint optimizer contains state for an unknown or invalid parameter ID")
    return digest.hexdigest()

def verify_checkpoint_bundle(root: str | Path, generation_id: str | None = None) -> dict:
    """Verify all bundle file hashes and checkpoint/manifest identity."""
    root = Path(root)
    if generation_id is None:
        generation_id = _current_generation(root)
    if generation_id is None:
        raise FileNotFoundError("no CURRENT checkpoint generation is published")
    if not isinstance(generation_id, str) or not generation_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in generation_id):
        raise ValueError("invalid generation_id")
    directory = root / "generations" / generation_id
    bundle_path = directory / "bundle-manifest.json"
    migration_path = directory / "migration-manifest.json"
    checkpoint_path = directory / "checkpoint.pt"
    bundle = _strict_json(bundle_path.read_bytes())
    migration = _strict_json(migration_path.read_bytes())
    if bundle.get("schema") != BUNDLE_SCHEMA or bundle.get("generation_id") != generation_id:
        raise ValueError("bundle manifest schema or generation identity mismatch")
    if migration.get("schema") != MIGRATION_SCHEMA:
        raise ValueError("unsupported migration manifest schema")
    files = bundle.get("files")
    if not isinstance(files, dict) or set(files) != {"checkpoint.pt", "migration-manifest.json"}:
        raise ValueError("bundle manifest file inventory is invalid")
    for name, path in (("checkpoint.pt", checkpoint_path), ("migration-manifest.json", migration_path)):
        record = files[name]
        data = path.read_bytes()
        if not isinstance(record, dict) or record.get("sha256") != _sha256(data) or record.get("size_bytes") != len(data):
            raise ValueError(f"bundle file integrity check failed: {name}")
    migration_digest = _sha256(_canonical({
        key: value for key, value in migration.items()
        if key != "manifest_payload_sha256"
    }))
    if migration.get("manifest_payload_sha256") != migration_digest:
        raise ValueError("migration manifest payload digest mismatch")
    checkpoint = _load_checkpoint(checkpoint_path)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint payload must be a mapping")
    if checkpoint.get("migration_generation_id") != generation_id:
        raise ValueError("checkpoint generation identity mismatch")
    if checkpoint.get("migration_manifest_sha256") != migration_digest:
        raise ValueError("checkpoint migration manifest binding mismatch")
    expected_model_digest = migration.get("destination_model_state_sha256")
    if expected_model_digest is not None:
        if _checkpoint_model_digest(checkpoint.get("model_state", {})) != expected_model_digest:
            raise ValueError("checkpoint destination model-state digest mismatch")
    expected_optimizer_digest = migration.get("destination_optimizer_state_sha256")
    if expected_optimizer_digest is not None:
        parameter_groups = migration.get("optimizer_parameter_groups")
        optimizer_state = checkpoint.get("optimizer_state", {})
        if _checkpoint_optimizer_digest(optimizer_state, parameter_groups) != expected_optimizer_digest:
            raise ValueError("checkpoint destination optimizer-state digest mismatch")
        expected_options = migration.get("optimizer_group_options")
        actual_groups = optimizer_state.get("param_groups") if isinstance(optimizer_state, Mapping) else None
        if not isinstance(expected_options, list) or not isinstance(actual_groups, list):
            raise ValueError("checkpoint optimizer group options are missing")
        actual_options = [
            {key: value for key, value in group.items() if key != "params"}
            for group in actual_groups
        ]
        if _canonical(actual_options) != _canonical(expected_options):
            raise ValueError("checkpoint optimizer group hyperparameters mismatch")
    child_digest = migration.get("child_codebook_digest")
    if child_digest is not None and checkpoint.get("codebook_sha256") != child_digest:
        raise ValueError("checkpoint child codebook digest mismatch")
    if child_digest is not None:
        binding = checkpoint.get("codebook_release_binding")
        if not isinstance(binding, Mapping) or not isinstance(binding.get("manifest"), Mapping):
            raise ValueError("checkpoint child codebook release binding is missing")
        binding_manifest = binding["manifest"]
        binding_digest = _sha256(_canonical(binding_manifest))
        training_config = checkpoint.get("training_config")
        if (
            not isinstance(training_config, Mapping)
            or training_config.get("codebook_release_binding") != binding
        ):
            raise ValueError("checkpoint training configuration release binding mismatch")
        if (
            binding.get("manifest_sha256") != binding_digest
            or binding.get("codebook_release_id") != migration.get("child_release_id")
            or binding.get("codebook_digest") != child_digest
            or binding_manifest.get("release_id") != migration.get("child_release_id")
            or binding_manifest.get("codebook_digest") != child_digest
            or binding_manifest.get("parent_release_id") != migration.get("parent_release_id")
            or binding_manifest.get("parent_digest") != migration.get("parent_codebook_digest")
            or binding.get("codebook_version") != binding_manifest.get("codebook_version")
            or binding.get("code_width_bits") != checkpoint.get("codebook_metadata", {}).get("code_width_bits")
        ):
            raise ValueError("checkpoint child codebook release binding mismatch")
        metadata = checkpoint.get("codebook_metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError("checkpoint child codebook metadata is malformed")
        from .natural_language_codec import FixedWidthNaturalLanguageCodec
        try:
            verified_codec = FixedWidthNaturalLanguageCodec.from_metadata(metadata)
        except (TypeError, ValueError) as exc:
            raise ValueError("checkpoint child codebook metadata failed codec verification") from exc
        if verified_codec.codebook_sha256 != child_digest:
            raise ValueError("checkpoint child codebook metadata digest mismatch")
        entries = metadata.get("entries")
        if not isinstance(entries, list):
            raise ValueError("checkpoint child codebook metadata is malformed")
        codes = sorted(entry.get("code") for entry in entries if isinstance(entry, Mapping))
        if len(codes) != len(entries):
            raise ValueError("checkpoint child codebook entries are malformed")
        for state_key in ("encoder.code_embedding.dictionary_codes", "objective.dictionary_codes"):
            values = checkpoint.get("model_state", {}).get(state_key)
            if values is None or values.detach().cpu().tolist() != codes:
                raise ValueError(f"checkpoint model dictionary identity mismatch: {state_key}")
        best = checkpoint.get("best_checkpoint")
        if best is not None:
            if (
                not isinstance(best, Mapping)
                or best.get("codebook_sha256") != child_digest
                or best.get("codebook_metadata") != metadata
                or best.get("codebook_release_binding") != binding
            ):
                raise ValueError("embedded best checkpoint codebook identity mismatch")
            best_digest = migration.get("best_checkpoint_model_state_sha256")
            if best_digest is not None and _checkpoint_model_digest(best.get("model_state", {})) != best_digest:
                raise ValueError("embedded best checkpoint model-state digest mismatch")
            history = checkpoint.get("history")
            epoch = checkpoint.get("epoch")
            best_validation_nll = checkpoint.get("best_validation_nll")
            if (
                not isinstance(history, list) or not history
                or isinstance(epoch, bool) or not isinstance(epoch, int)
                or epoch != len(history)
                or best.get("schema") != "adgi-native-code-lm-best-v1"
                or best.get("model_config") != checkpoint.get("model_config")
                or best.get("corpus_sha256") != checkpoint.get("corpus_sha256")
            ):
                raise ValueError("embedded best checkpoint training identity mismatch")
            validation_values = []
            for index, item in enumerate(history, start=1):
                if (
                    not isinstance(item, Mapping)
                    or isinstance(item.get("epoch"), bool)
                    or not isinstance(item.get("epoch"), int)
                    or item.get("epoch") != index
                ):
                    raise ValueError("checkpoint history cannot verify embedded best checkpoint")
                value = item.get("validation_nll_per_code")
                if (
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0
                ):
                    raise ValueError("checkpoint history contains invalid validation metrics")
                validation_values.append(float(value))
            expected_best_epoch = min(
                range(1, len(validation_values) + 1),
                key=lambda index: validation_values[index - 1],
            )
            expected_best_nll = validation_values[expected_best_epoch - 1]
            saved_best_epoch = best.get("best_epoch")
            saved_best_validation = best.get("best_validation")
            saved_best_nll = (
                saved_best_validation.get("nll_per_code")
                if isinstance(saved_best_validation, Mapping) else None
            )
            stale_epochs = checkpoint.get("stale_epochs")
            if (
                isinstance(best_validation_nll, bool)
                or not isinstance(best_validation_nll, (int, float))
                or not math.isfinite(best_validation_nll)
                or not math.isclose(
                    float(best_validation_nll), expected_best_nll,
                    rel_tol=1e-7, abs_tol=1e-9,
                )
                or isinstance(stale_epochs, bool)
                or not isinstance(stale_epochs, int)
                or stale_epochs != epoch - expected_best_epoch
                or isinstance(saved_best_epoch, bool)
                or not isinstance(saved_best_epoch, int)
                or saved_best_epoch != expected_best_epoch
                or isinstance(saved_best_nll, bool)
                or not isinstance(saved_best_nll, (int, float))
                or not math.isfinite(saved_best_nll)
                or not math.isclose(
                    float(saved_best_nll), expected_best_nll,
                    rel_tol=1e-7, abs_tol=1e-9,
                )
            ):
                raise ValueError("embedded best checkpoint epoch or metric mismatch")
            for state_key in ("encoder.code_embedding.dictionary_codes", "objective.dictionary_codes"):
                values = best.get("model_state", {}).get(state_key)
                if values is None or values.detach().cpu().tolist() != codes:
                    raise ValueError(f"embedded best checkpoint dictionary identity mismatch: {state_key}")
    return {
        "generation_id": generation_id,
        "checkpoint_sha256": files["checkpoint.pt"]["sha256"],
        "migration_manifest_sha256": migration_digest,
        "checkpoint": checkpoint,
        "durability": bundle.get("durability"),
    }


def publish_checkpoint_bundle(
    checkpoint: Mapping[str, object],
    migration_manifest: Mapping[str, object],
    destination_root: str | Path,
    *,
    expected_current: str | None = None,
    generation_id: str | None = None,
) -> dict:
    """Publish a complete checkpoint generation and atomically switch CURRENT.

    The caller must pass a fully migrated checkpoint mapping. The source
    checkpoint is not opened or modified by this function.
    """
    import copy

    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a mapping")
    if not isinstance(migration_manifest, Mapping):
        raise TypeError("migration_manifest must be a mapping")
    if migration_manifest.get("schema") != MIGRATION_SCHEMA:
        raise ValueError("unsupported migration manifest schema")
    manifest = copy.deepcopy(dict(migration_manifest))
    supplied_digest = manifest.pop("manifest_payload_sha256", None)
    computed_digest = _sha256(_canonical(manifest))
    if supplied_digest != computed_digest:
        raise ValueError("migration manifest payload digest is missing or invalid")
    # Normalize tuples and other JSON-compatible containers to their
    # serialized representation before staging and read-back comparison.
    manifest = _strict_json(_canonical(manifest))
    manifest["manifest_payload_sha256"] = computed_digest

    root = Path(destination_root)
    root.mkdir(parents=True, exist_ok=True)
    generations = root / "generations"
    generations.mkdir(exist_ok=True)
    lock = root / _LOCK_NAME
    lock_fd = None
    staging = None
    try:
        try:
            lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise RuntimeError("another checkpoint migration publisher holds the lock") from exc
        os.write(lock_fd, f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(lock_fd)

        previous = _current_generation(root)
        if previous != expected_current:
            raise RuntimeError(
                f"CURRENT compare-and-swap failed: expected {expected_current!r}, found {previous!r}"
            )
        generation_id = generation_id or uuid.uuid4().hex
        if not isinstance(generation_id, str) or not generation_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in generation_id):
            raise ValueError("generation_id must be a non-empty path-safe identifier")
        final_directory = generations / generation_id
        if final_directory.exists():
            raise FileExistsError(f"generation already exists: {generation_id}")

        payload = dict(checkpoint)
        payload.pop("migration_generation_id", None)
        payload.pop("migration_manifest_sha256", None)
        payload["migration_generation_id"] = generation_id
        payload["migration_manifest_sha256"] = computed_digest
        checkpoint_data = _checkpoint_bytes(payload)
        migration_data = _canonical(manifest) + b"\n"
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=generations))
        checkpoint_path = staging / "checkpoint.pt"
        migration_path = staging / "migration-manifest.json"
        _write_fsynced(checkpoint_path, checkpoint_data)
        _write_fsynced(migration_path, migration_data)
        durability = {
            "file_fsync": True,
            "directory_fsync_supported": os.name != "nt",
            "staging_directory_fsync_required": os.name != "nt",
        }
        bundle = {
            "schema": BUNDLE_SCHEMA,
            "generation_id": generation_id,
            "files": {
                "checkpoint.pt": {"sha256": _sha256(checkpoint_data), "size_bytes": len(checkpoint_data)},
                "migration-manifest.json": {"sha256": _sha256(migration_data), "size_bytes": len(migration_data)},
            },
            "durability": durability,
        }
        _write_fsynced(staging / "bundle-manifest.json", _canonical(bundle) + b"\n")
        _fsync_directory(staging)

        # Verify the serialized bytes before making the generation visible.
        staged_bundle = _strict_json((staging / "bundle-manifest.json").read_bytes())
        staged_migration = _strict_json(migration_path.read_bytes())
        if staged_bundle.get("generation_id") != generation_id:
            raise ValueError("staged bundle generation mismatch")
        if staged_migration != manifest:
            raise ValueError("staged migration manifest read-back mismatch")
        loaded = _load_checkpoint(checkpoint_path)
        if loaded.get("migration_generation_id") != generation_id:
            raise ValueError("staged checkpoint generation mismatch")
        if loaded.get("migration_manifest_sha256") != computed_digest:
            raise ValueError("staged checkpoint manifest binding mismatch")

        os.replace(staging, final_directory)
        staging = None
        durability["generation_parent_fsync"] = _fsync_directory(generations)

        pointer_tmp = root / f".CURRENT-{uuid.uuid4().hex}.tmp"
        _write_fsynced(pointer_tmp, f"{generation_id}\n".encode("ascii"))
        os.replace(pointer_tmp, root / _POINTER_NAME)
        try:
            durability["pointer_directory_fsync"] = _fsync_directory(root)
        except OSError:
            # CURRENT may already have been replaced. Report an uncertain
            # durability outcome; never pretend the prior pointer is intact.
            raise RuntimeError("CURRENT was replaced but directory fsync failed; durability outcome is uncertain")
        try:
            verified = verify_checkpoint_bundle(root, generation_id)
        except Exception as exc:
            raise RuntimeError(
                "CURRENT was replaced but post-publication verification failed; durability outcome is uncertain"
            ) from exc
        return {
            "status": "published",
            "generation_id": generation_id,
            "previous_generation_id": previous,
            "checkpoint_sha256": verified["checkpoint_sha256"],
            "migration_manifest_sha256": computed_digest,
            "durability": durability,
        }
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if lock_fd is not None:
            os.close(lock_fd)
            try:
                lock.unlink()
            except FileNotFoundError:
                pass


def rollback_checkpoint_bundle(
    destination_root: str | Path,
    target_generation_id: str,
    *,
    expected_current: str,
) -> dict:
    """Atomically point CURRENT at an already verified immutable generation."""
    root = Path(destination_root)
    lock = root / _LOCK_NAME
    lock_fd = None
    try:
        try:
            lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise RuntimeError("another checkpoint migration publisher holds the lock") from exc
        os.write(lock_fd, f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(lock_fd)
        current = _current_generation(root)
        if current != expected_current:
            raise RuntimeError(
                f"CURRENT compare-and-swap failed: expected {expected_current!r}, found {current!r}"
            )
        verify_checkpoint_bundle(root, target_generation_id)
        pointer_tmp = root / f".CURRENT-{uuid.uuid4().hex}.tmp"
        _write_fsynced(pointer_tmp, f"{target_generation_id}\n".encode("ascii"))
        os.replace(pointer_tmp, root / _POINTER_NAME)
        durable = _fsync_directory(root)
        return {
            "status": "rolled_back",
            "generation_id": target_generation_id,
            "previous_generation_id": current,
            "directory_fsync_supported": durable,
        }
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
            try:
                lock.unlink()
            except FileNotFoundError:
                pass
