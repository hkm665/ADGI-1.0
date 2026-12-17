"""Immutable, content-addressed ADGI training version packages.

Artifact hashing, size measurement and JSON validation use one opened file
snapshot per artifact. Package manifests provide integrity, not signatures,
independent custody or promotion authority.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from collections.abc import Mapping
from typing import Any

from .native_fingerprints import canonical_sha256

PACKAGE_SCHEMA = "adgi-training-version-package-v1"
MANIFEST_NAME = "MANIFEST.json"
REQUIRED_ARTIFACTS = {
    "model_checkpoint", "tokenizer_artifact", "base_fingerprint_manifest",
    "source_manifest", "split_manifest", "training_report",
    "evaluation_protocol", "evaluation_report",
}
OPTIONAL_ARTIFACTS = {
    "optimizer_state", "replay_buffer", "ewc_state", "parent_checkpoint",
}


def _require_digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _read_artifact_snapshot(root: Path, relative: Any) -> tuple[bytes, str]:
    """Open beneath root with no-follow semantics and read one stable file snapshot."""
    if not isinstance(relative, str) or not relative:
        raise ValueError("artifact paths must be non-empty relative strings")
    rel = Path(relative)
    if (
        rel.is_absolute() or not rel.parts
        or any(part in {"", ".", ".."} for part in rel.parts)
        or rel.as_posix() != relative
    ):
        raise ValueError(f"unsafe or non-canonical artifact path: {relative!r}")
    if not root.is_dir() or root.is_symlink():
        raise ValueError("package_root must be a real directory")
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise RuntimeError("secure version-package reads require O_NOFOLLOW and O_DIRECTORY support")

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    root_fd = os.open(str(root.resolve(strict=True)), directory_flags)
    current_fd = root_fd
    file_fd = None
    try:
        for part in rel.parts[:-1]:
            next_fd = os.open(part, directory_flags, dir_fd=current_fd)
            if current_fd != root_fd:
                os.close(current_fd)
            current_fd = next_fd
        file_fd = os.open(rel.parts[-1], file_flags, dir_fd=current_fd)
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"artifact must be a regular file: {relative}")
        chunks = []
        while True:
            chunk = os.read(file_fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(file_fd)
        stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        if any(getattr(before, field) != getattr(after, field) for field in stable_fields):
            raise ValueError(f"artifact changed while being read: {relative}")
        data = b"".join(chunks)
        if len(data) != after.st_size:
            raise ValueError(f"artifact size changed while being read: {relative}")
        return data, rel.as_posix()
    except OSError as exc:
        raise ValueError(f"artifact path is unsafe or unavailable: {relative}") from exc
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if current_fd != root_fd:
            os.close(current_fd)
        os.close(root_fd)


def _snapshot_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_compatible(value: Any) -> Any:
    """Normalize Python metadata containers to their serialized JSON shape."""
    if isinstance(value, Mapping):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value


def _validate_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise TypeError("version metadata must be a mapping")
    required = {
        "run_id", "code_commit", "python_version", "torch_version", "seed",
        "base_fingerprint", "tokenizer_fingerprint", "tokenizer_artifact_sha256",
        "training_data_fingerprint", "split_manifest_sha256", "optimizer_policy",
        "training_config", "evaluation_protocol_sha256", "evaluation_report_sha256",
    }
    allowed = required | {
        "parent_checkpoint_sha256", "round_identity", "replay_policy",
        "ewc_policy", "lr_warmup", "created_at", "batch_id",
    }
    missing = required - set(metadata)
    unknown = set(metadata) - allowed
    if missing:
        raise ValueError(f"version metadata is missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"version metadata has unsupported fields: {sorted(unknown)}")
    clean = dict(metadata)
    for key in ("run_id", "python_version", "torch_version"):
        if not isinstance(clean[key], str) or not clean[key].strip():
            raise ValueError(f"{key} must be a non-empty string")
    if not isinstance(clean["code_commit"], str) or not re.fullmatch(r"[0-9a-f]{40}", clean["code_commit"]):
        raise ValueError("code_commit must be a lowercase 40-character Git SHA")
    seed = clean["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    for key in (
        "base_fingerprint", "tokenizer_fingerprint", "tokenizer_artifact_sha256",
        "training_data_fingerprint", "split_manifest_sha256",
        "evaluation_protocol_sha256", "evaluation_report_sha256",
    ):
        _require_digest(clean[key], key)
    if clean["optimizer_policy"] not in {"CONTINUE_OPTIMIZER", "RESET_OPTIMIZER", "FRESH"}:
        raise ValueError("optimizer_policy is unsupported")
    if not isinstance(clean["training_config"], Mapping):
        raise ValueError("training_config must be a mapping")
    if "parent_checkpoint_sha256" in clean:
        _require_digest(clean["parent_checkpoint_sha256"], "parent_checkpoint_sha256")
    for key in ("round_identity", "replay_policy", "ewc_policy", "lr_warmup"):
        if key in clean and not isinstance(clean[key], Mapping):
            raise ValueError(f"{key} must be a mapping")
    for key in ("created_at", "batch_id"):
        if key in clean and (not isinstance(clean[key], str) or not clean[key].strip()):
            raise ValueError(f"{key} must be a non-empty string")
    canonical_sha256(clean)
    return clean


def _artifact_inventory(
    root: Path, artifacts: Mapping[str, str],
) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
    if not isinstance(artifacts, Mapping):
        raise TypeError("artifacts must be a mapping of logical names to relative paths")
    names = set(artifacts)
    missing = REQUIRED_ARTIFACTS - names
    unknown = names - REQUIRED_ARTIFACTS - OPTIONAL_ARTIFACTS
    if missing:
        raise ValueError(f"version package is missing required artifacts: {sorted(missing)}")
    if unknown:
        raise ValueError(f"version package has unsupported artifact names: {sorted(unknown)}")
    inventory: dict[str, dict[str, Any]] = {}
    snapshots: dict[str, bytes] = {}
    seen_paths = set()
    for name in sorted(artifacts):
        data, relative = _read_artifact_snapshot(root, artifacts[name])
        if relative in seen_paths:
            raise ValueError(f"artifact path is assigned more than once: {relative}")
        seen_paths.add(relative)
        inventory[name] = {
            "path": relative, "sha256": _snapshot_digest(data), "size_bytes": len(data),
        }
        snapshots[name] = data
    return inventory, snapshots


def _decode_json_object(data: bytes, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} must be valid UTF-8 JSON") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _validate_cross_artifact_links(
    metadata: Mapping[str, Any],
    inventory: Mapping[str, Mapping[str, Any]],
    snapshots: Mapping[str, bytes],
) -> None:
    if inventory["split_manifest"]["sha256"] != metadata["split_manifest_sha256"]:
        raise ValueError("split manifest file digest does not match version metadata")
    if inventory["evaluation_report"]["sha256"] != metadata["evaluation_report_sha256"]:
        raise ValueError("evaluation report file digest does not match version metadata")

    base_manifest = _decode_json_object(snapshots["base_fingerprint_manifest"], "base fingerprint manifest")
    if base_manifest.get("schema") != "adgi-base-fingerprint-v1":
        raise ValueError("base fingerprint manifest schema is unsupported")
    architecture = base_manifest.get("architecture")
    tokenizer_payload = base_manifest.get("tokenizer")
    if not isinstance(architecture, Mapping) or not isinstance(tokenizer_payload, Mapping):
        raise ValueError("base fingerprint manifest must include architecture and tokenizer payloads")
    architecture_fingerprint = canonical_sha256(architecture)
    tokenizer_fingerprint = canonical_sha256(tokenizer_payload)
    identity = {
        "schema": "adgi-base-fingerprint-v1",
        "architecture_fingerprint": architecture_fingerprint,
        "tokenizer_fingerprint": tokenizer_fingerprint,
    }
    if base_manifest.get("architecture_fingerprint") != architecture_fingerprint:
        raise ValueError("base fingerprint architecture digest does not match its payload")
    if base_manifest.get("tokenizer_fingerprint") != tokenizer_fingerprint:
        raise ValueError("base fingerprint tokenizer digest does not match its payload")
    if base_manifest.get("base_fingerprint") != canonical_sha256(identity):
        raise ValueError("base fingerprint digest does not match its identity fields")
    if (
        base_manifest.get("base_fingerprint") != metadata["base_fingerprint"]
        or base_manifest.get("tokenizer_fingerprint") != metadata["tokenizer_fingerprint"]
    ):
        raise ValueError("base fingerprint manifest does not match version metadata")

    source_manifest = _decode_json_object(snapshots["source_manifest"], "source manifest")
    if source_manifest.get("training_data_fingerprint") != metadata["training_data_fingerprint"]:
        raise ValueError("source manifest does not match training data fingerprint")

    from .native_tokenizer_artifact import load_tokenizer_artifact_bytes
    _, tokenizer_info = load_tokenizer_artifact_bytes(
        snapshots["tokenizer_artifact"],
        expected_sha256=metadata["tokenizer_artifact_sha256"],
    )
    if tokenizer_info["tokenizer_sha256"] != metadata["tokenizer_artifact_sha256"]:
        raise ValueError("tokenizer artifact identity digest does not match version metadata")
    if dict(tokenizer_payload) != dict(tokenizer_info["tokenizer_metadata"]):
        raise ValueError("base fingerprint tokenizer payload does not match the packaged tokenizer artifact")

    # The checkpoint is the actual model payload, not an opaque file. Bind it
    # to the same architecture/parameter schema and tokenizer artifact that the
    # package manifest advertises; otherwise a perfectly hashed but unrelated
    # checkpoint could be published under a forged base fingerprint.
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to validate a native model checkpoint package") from exc
    architecture = base_manifest.get("architecture")
    if not isinstance(architecture, Mapping) or not isinstance(architecture.get("config"), Mapping):
        raise ValueError("base fingerprint manifest must include the model architecture config")
    parameter_schema = architecture.get("parameter_schema")
    if not isinstance(parameter_schema, list) or not parameter_schema:
        raise ValueError("base fingerprint manifest must include a non-empty parameter_schema")
    # Keep every checkpoint storage on Meta. The tied lm_head entry is
    # required to be a true storage alias of token_embedding, so its identity
    # can be checked without materializing either tensor on CPU. Selecting CPU
    # storages by byte length is unsafe: unrelated parameters may have the same
    # size and unexpectedly multiply host-RAM use.
    def _checkpoint_storage_map(storage, _location):
        return torch.UntypedStorage(storage.nbytes(), device="meta")

    try:
        checkpoint = torch.load(
            io.BytesIO(snapshots["model_checkpoint"]),
            map_location=_checkpoint_storage_map,
            weights_only=True,
        )
    except Exception as exc:
        raise ValueError("model checkpoint is not a valid restricted ADGI checkpoint") from exc
    if not isinstance(checkpoint, Mapping) or checkpoint.get("schema") != "adgi-native-transformer-checkpoint-v1":
        raise ValueError("model checkpoint has an unsupported ADGI checkpoint schema")
    checkpoint_config = checkpoint.get("model_config")
    if not isinstance(checkpoint_config, Mapping):
        raise ValueError("model checkpoint must contain a model_config mapping")
    # Execution-only policies are deliberately absent from immutable base
    # architecture identity. Normalize only this field before comparison;
    # exact-resume policy remains enforced by training-state metadata.
    checkpoint_architecture = _json_compatible(dict(checkpoint_config))
    checkpoint_architecture.pop("activation_checkpointing", None)
    # Match the fingerprint builder's legacy-compatible rule: an empty
    # reserved-token policy is omitted, while a non-empty policy is identity-
    # critical and must remain present in both representations.
    if not checkpoint_architecture.get("reserved_token_ids"):
        checkpoint_architecture.pop("reserved_token_ids", None)
    if checkpoint_architecture != dict(architecture["config"]):
        raise ValueError("model checkpoint architecture does not match the base fingerprint manifest")
    model_state = checkpoint.get("model_state")
    if not isinstance(model_state, Mapping):
        raise ValueError("model checkpoint must contain a model_state mapping")
    expected_parameters = {}
    for entry in parameter_schema:
        if not isinstance(entry, Mapping) or set(entry) != {"name", "shape", "dtype"}:
            raise ValueError("base fingerprint parameter_schema entry is malformed")
        name = entry["name"]
        if not isinstance(name, str) or not name or name in expected_parameters:
            raise ValueError("base fingerprint parameter_schema contains an invalid or duplicate name")
        shape = entry["shape"]
        if not isinstance(shape, list) or any(
            isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0
            for dimension in shape
        ):
            raise ValueError(f"base fingerprint parameter shape is invalid for {name}")
        if not isinstance(entry["dtype"], str) or not entry["dtype"]:
            raise ValueError(f"base fingerprint parameter dtype is invalid for {name}")
        expected_parameters[name] = (shape, entry["dtype"])
    expected_names = set(expected_parameters)
    extra_state_names = set(model_state) - expected_names
    if checkpoint["model_config"].get("tie_embeddings") is True and "lm_head.weight" not in model_state:
        raise ValueError("tied-embedding checkpoint is missing the lm_head.weight state alias")
    # Tied embeddings appear twice in state_dict but once in named_parameters.
    # Accept only the exact, config-declared lm_head alias and verify its bytes.
    if extra_state_names:
        tied_alias = (
            checkpoint["model_config"].get("tie_embeddings") is True
            and extra_state_names == {"lm_head.weight"}
            and "token_embedding.weight" in expected_parameters
            and "token_embedding.weight" in model_state
            and isinstance(model_state.get("lm_head.weight"), torch.Tensor)
            # Meta tensors do not implement Tensor.is_set_to(). Compare the
            # underlying serialized storage identity instead; this remains a
            # metadata-only check and does not materialize checkpoint weights.
            and model_state["lm_head.weight"].shape
            == model_state["token_embedding.weight"].shape
            and model_state["lm_head.weight"].dtype
            == model_state["token_embedding.weight"].dtype
            and model_state["lm_head.weight"].stride()
            == model_state["token_embedding.weight"].stride()
            and model_state["lm_head.weight"].storage_offset()
            == model_state["token_embedding.weight"].storage_offset()
            and model_state["lm_head.weight"].untyped_storage()._cdata
            == model_state["token_embedding.weight"].untyped_storage()._cdata
        )
        if not tied_alias:
            raise ValueError("model checkpoint contains state entries outside the base fingerprint parameter schema")
    if not expected_names.issubset(set(model_state)):
        raise ValueError("model checkpoint is missing parameters from the base fingerprint")
    for name, (shape, dtype) in expected_parameters.items():
        tensor = model_state.get(name)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"model checkpoint is missing parameter {name}")
        if list(tensor.shape) != shape or str(tensor.dtype) != dtype:
            raise ValueError(f"model checkpoint parameter schema does not match base fingerprint: {name}")
    checkpoint_tokenizer = checkpoint.get("tokenizer_metadata")
    if not isinstance(checkpoint_tokenizer, Mapping):
        raise ValueError("model checkpoint is missing tokenizer metadata")
    checkpoint_tokenizer = dict(checkpoint_tokenizer)
    checkpoint_tokenizer.pop("corpus", None)
    checkpoint_tokenizer.pop("adgi_training_identity", None)
    if checkpoint_tokenizer != dict(tokenizer_info["tokenizer_metadata"]):
        raise ValueError("model checkpoint tokenizer does not match the packaged tokenizer artifact")

    protocol = _decode_json_object(snapshots["evaluation_protocol"], "evaluation protocol")
    from .forgetting_monitor import validate_forgetting_protocol
    validate_forgetting_protocol(protocol)
    if protocol["protocol_sha256"] != metadata["evaluation_protocol_sha256"]:
        raise ValueError("evaluation protocol identity digest does not match version metadata")

    report = _decode_json_object(snapshots["evaluation_report"], "evaluation report")
    if report.get("protocol_sha256") != metadata["evaluation_protocol_sha256"]:
        raise ValueError("evaluation report does not reference the frozen evaluation protocol")

    has_parent_artifact = "parent_checkpoint" in inventory
    has_parent_digest = "parent_checkpoint_sha256" in metadata
    if has_parent_artifact != has_parent_digest:
        raise ValueError("parent checkpoint artifact and parent_checkpoint_sha256 must be supplied together")
    if has_parent_digest and inventory["parent_checkpoint"]["sha256"] != metadata["parent_checkpoint_sha256"]:
        raise ValueError("parent checkpoint artifact digest does not match version metadata")


def build_version_package(
    package_root: str | os.PathLike[str],
    *,
    metadata: Mapping[str, Any],
    artifacts: Mapping[str, str],
    manifest_name: str = MANIFEST_NAME,
) -> dict[str, Any]:
    """Create an immutable manifest after verifying all required artifact snapshots."""
    root = Path(package_root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("package_root must be a real existing directory")
    if manifest_name != MANIFEST_NAME:
        raise ValueError(f"manifest_name is fixed to {MANIFEST_NAME}")
    clean_metadata = _validate_metadata(metadata)
    inventory, snapshots = _artifact_inventory(root, artifacts)
    _validate_cross_artifact_links(clean_metadata, inventory, snapshots)

    manifest = {
        "schema": PACKAGE_SCHEMA,
        "metadata": clean_metadata,
        "artifacts": inventory,
    }
    manifest["package_sha256"] = canonical_sha256(manifest)
    encoded = json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    destination = root / MANIFEST_NAME
    fd, temporary = tempfile.mkstemp(prefix=MANIFEST_NAME + ".", suffix=".tmp", dir=str(root))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
    except FileExistsError as exc:
        raise FileExistsError(f"version package manifest is immutable: {destination}") from exc
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {
        "manifest_path": str(destination),
        "package_sha256": manifest["package_sha256"],
        "artifact_count": len(inventory),
        "schema": PACKAGE_SCHEMA,
    }


def verify_version_package(
    package_root: str | os.PathLike[str],
    *,
    expected_package_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify manifest hash and every artifact from one no-follow byte snapshot."""
    root = Path(package_root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("package_root must be a real directory")
    manifest_bytes, _ = _read_artifact_snapshot(root, MANIFEST_NAME)
    manifest = _decode_json_object(manifest_bytes, "version package manifest")
    if manifest.get("schema") != PACKAGE_SCHEMA:
        raise ValueError("unsupported version package schema")
    if set(manifest) != {"schema", "metadata", "artifacts", "package_sha256"}:
        raise ValueError("version package manifest fields do not match schema")
    supplied_digest = manifest["package_sha256"]
    payload = dict(manifest)
    payload.pop("package_sha256")
    actual_digest = canonical_sha256(payload)
    if supplied_digest != actual_digest:
        raise ValueError("version package SHA-256 mismatch")
    if expected_package_sha256 is not None and actual_digest != expected_package_sha256:
        raise ValueError("version package does not match expected SHA-256")

    metadata = _validate_metadata(manifest["metadata"])
    inventory = manifest["artifacts"]
    if not isinstance(inventory, Mapping) or REQUIRED_ARTIFACTS - set(inventory):
        raise ValueError("version package artifact inventory is incomplete")
    if set(inventory) - REQUIRED_ARTIFACTS - OPTIONAL_ARTIFACTS:
        raise ValueError("version package contains unsupported artifact names")

    snapshots: dict[str, bytes] = {}
    seen_paths = set()
    for name, entry in inventory.items():
        if not isinstance(entry, Mapping) or set(entry) != {"path", "sha256", "size_bytes"}:
            raise ValueError(f"artifact inventory entry is malformed: {name}")
        _require_digest(entry["sha256"], f"artifacts.{name}.sha256")
        size_value = entry["size_bytes"]
        if isinstance(size_value, bool) or not isinstance(size_value, int) or size_value < 0:
            raise ValueError(f"artifact size is invalid: {name}")
        data, relative = _read_artifact_snapshot(root, entry["path"])
        if relative in seen_paths:
            raise ValueError(f"artifact path is assigned more than once: {relative}")
        seen_paths.add(relative)
        if _snapshot_digest(data) != entry["sha256"] or len(data) != size_value:
            raise ValueError(f"version package artifact integrity mismatch: {name}")
        snapshots[name] = data

    _validate_cross_artifact_links(metadata, inventory, snapshots)
    return dict(manifest)
