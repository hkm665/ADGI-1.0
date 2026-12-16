"""Immutable, content-addressed ADGI training version packages.

A package manifest binds model, tokenizer, data, training and evaluation
artifacts. It verifies integrity; it is not a promotion registry or signature.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from collections.abc import Mapping
from typing import Any

from .native_fingerprints import canonical_sha256
from .forgetting_monitor import validate_forgetting_protocol
from .native_tokenizer_artifact import load_tokenizer_artifact

PACKAGE_SCHEMA = "adgi-training-version-package-v1"
MANIFEST_NAME = "MANIFEST.json"
REQUIRED_ARTIFACTS = {
    "model_checkpoint", "tokenizer_artifact", "base_fingerprint_manifest", "source_manifest",
    "split_manifest", "training_report", "evaluation_protocol", "evaluation_report",
}
OPTIONAL_ARTIFACTS = {
    "optimizer_state", "replay_buffer", "ewc_state", "parent_checkpoint",
}


def _require_digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _safe_artifact_path(root: Path, relative: Any) -> tuple[Path, str]:
    if not isinstance(relative, str) or not relative:
        raise ValueError("artifact paths must be non-empty relative strings")
    rel = Path(relative)
    if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
        raise ValueError(f"unsafe artifact path: {relative!r}")
    current = root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlink artifacts are not permitted: {relative}")
    resolved_root = root.resolve(strict=True)
    resolved = current.resolve(strict=True)
    if resolved_root not in resolved.parents or not resolved.is_file():
        raise ValueError(f"artifact must be a regular file inside package root: {relative}")
    return resolved, rel.as_posix()


def _file_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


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
    # Ensure all metadata is canonical-JSON serializable and contains no NaN/Inf.
    canonical_sha256(clean)
    return clean


def _artifact_inventory(root: Path, artifacts: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    if not isinstance(artifacts, Mapping):
        raise TypeError("artifacts must be a mapping of logical names to relative paths")
    names = set(artifacts)
    missing = REQUIRED_ARTIFACTS - names
    unknown = names - REQUIRED_ARTIFACTS - OPTIONAL_ARTIFACTS
    if missing:
        raise ValueError(f"version package is missing required artifacts: {sorted(missing)}")
    if unknown:
        raise ValueError(f"version package has unsupported artifact names: {sorted(unknown)}")
    inventory = {}
    seen_paths = set()
    for name in sorted(artifacts):
        path, relative = _safe_artifact_path(root, artifacts[name])
        if relative in seen_paths:
            raise ValueError(f"artifact path is assigned more than once: {relative}")
        seen_paths.add(relative)
        digest, size = _file_digest(path)
        inventory[name] = {"path": relative, "sha256": digest, "size_bytes": size}
    return inventory


def build_version_package(
    package_root: str | os.PathLike[str],
    *,
    metadata: Mapping[str, Any],
    artifacts: Mapping[str, str],
    manifest_name: str = MANIFEST_NAME,
) -> dict[str, Any]:
    """Create an immutable manifest after verifying all required artifact files."""
    root = Path(package_root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("package_root must be a real existing directory")
    if manifest_name != MANIFEST_NAME:
        raise ValueError(f"manifest_name is fixed to {MANIFEST_NAME}")
    clean_metadata = _validate_metadata(metadata)
    inventory = _artifact_inventory(root, artifacts)
    if inventory["split_manifest"]["sha256"] != clean_metadata["split_manifest_sha256"]:
        raise ValueError("split manifest file digest does not match version metadata")
    base_manifest_path, _ = _safe_artifact_path(root, artifacts["base_fingerprint_manifest"])
    source_manifest_path, _ = _safe_artifact_path(root, artifacts["source_manifest"])
    try:
        base_manifest_payload = json.loads(base_manifest_path.read_text(encoding="utf-8"))
        source_manifest_payload = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("base fingerprint and source manifests must be UTF-8 JSON") from exc
    if not isinstance(base_manifest_payload, Mapping) or (
        base_manifest_payload.get("base_fingerprint") != clean_metadata["base_fingerprint"]
        or base_manifest_payload.get("tokenizer_fingerprint") != clean_metadata["tokenizer_fingerprint"]
    ):
        raise ValueError("base fingerprint manifest does not match version metadata")
    if not isinstance(source_manifest_payload, Mapping) or (
        source_manifest_payload.get("training_data_fingerprint") != clean_metadata["training_data_fingerprint"]
    ):
        raise ValueError("source manifest does not match training data fingerprint")
    if inventory["evaluation_report"]["sha256"] != clean_metadata["evaluation_report_sha256"]:
        raise ValueError("evaluation report file digest does not match version metadata")
    evaluation_protocol_path, _ = _safe_artifact_path(root, artifacts["evaluation_protocol"])
    try:
        evaluation_protocol_payload = json.loads(evaluation_protocol_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("evaluation protocol must be a UTF-8 JSON protocol") from exc
    if not isinstance(evaluation_protocol_payload, Mapping):
        raise ValueError("evaluation protocol must be a JSON object")
    validate_forgetting_protocol(evaluation_protocol_payload)
    if evaluation_protocol_payload["protocol_sha256"] != clean_metadata["evaluation_protocol_sha256"]:
        raise ValueError("evaluation protocol identity digest does not match version metadata")
    from .forgetting_monitor import validate_forgetting_protocol
    validate_forgetting_protocol(evaluation_protocol_payload)
    evaluation_report_path, _ = _safe_artifact_path(root, artifacts["evaluation_report"])
    try:
        evaluation_report_payload = json.loads(evaluation_report_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("evaluation report must be a UTF-8 JSON report") from exc
    if not isinstance(evaluation_report_payload, Mapping) or evaluation_report_payload.get("protocol_sha256") != clean_metadata["evaluation_protocol_sha256"]:
        raise ValueError("evaluation report does not reference the frozen evaluation protocol")
    if ("parent_checkpoint" in inventory) != ("parent_checkpoint_sha256" in clean_metadata):
        raise ValueError("parent checkpoint artifact and parent_checkpoint_sha256 must be supplied together")
    if clean_metadata.get("parent_checkpoint_sha256") is not None:
        parent = inventory.get("parent_checkpoint")
        if parent is None or parent["sha256"] != clean_metadata["parent_checkpoint_sha256"]:
            raise ValueError("parent checkpoint artifact digest does not match version metadata")
    tokenizer_artifact_path, _ = _safe_artifact_path(root, artifacts["tokenizer_artifact"])
    try:
        _, tokenizer_info = load_tokenizer_artifact(
            tokenizer_artifact_path,
            expected_sha256=clean_metadata["tokenizer_artifact_sha256"],
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError("tokenizer artifact failed strict schema, digest, or implementation validation") from exc
    if tokenizer_info["tokenizer_sha256"] != clean_metadata["tokenizer_artifact_sha256"]:
        raise ValueError("tokenizer artifact identity digest does not match version metadata")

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
        # Atomic hard-link publication refuses to replace an existing manifest.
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
    """Verify manifest schema/hash and re-hash every artifact from disk."""
    root = Path(package_root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("package_root must be a real directory")
    manifest_path = root / MANIFEST_NAME
    if manifest_path.is_symlink():
        raise ValueError("version package manifest must not be a symlink")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("version package manifest is missing or invalid JSON") from exc
    if not isinstance(manifest, Mapping) or manifest.get("schema") != PACKAGE_SCHEMA:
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
    seen_paths = set()
    for name, entry in inventory.items():
        if not isinstance(entry, Mapping) or set(entry) != {"path", "sha256", "size_bytes"}:
            raise ValueError(f"artifact inventory entry is malformed: {name}")
        _require_digest(entry["sha256"], f"artifacts.{name}.sha256")
        size_value = entry["size_bytes"]
        if isinstance(size_value, bool) or not isinstance(size_value, int) or size_value < 0:
            raise ValueError(f"artifact size is invalid: {name}")
        path, relative = _safe_artifact_path(root, entry["path"])
        if relative in seen_paths:
            raise ValueError(f"artifact path is assigned more than once: {relative}")
        seen_paths.add(relative)
        digest, size = _file_digest(path)
        if digest != entry["sha256"] or size != entry["size_bytes"]:
            raise ValueError(f"version package artifact integrity mismatch: {name}")
    if inventory["split_manifest"]["sha256"] != metadata["split_manifest_sha256"]:
        raise ValueError("split manifest metadata digest mismatch")
    base_manifest_path, _ = _safe_artifact_path(root, inventory["base_fingerprint_manifest"]["path"])
    source_manifest_path, _ = _safe_artifact_path(root, inventory["source_manifest"]["path"])
    try:
        base_manifest_payload = json.loads(base_manifest_path.read_text(encoding="utf-8"))
        source_manifest_payload = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("base fingerprint and source manifests must be UTF-8 JSON") from exc
    if not isinstance(base_manifest_payload, Mapping) or (
        base_manifest_payload.get("base_fingerprint") != metadata["base_fingerprint"]
        or base_manifest_payload.get("tokenizer_fingerprint") != metadata["tokenizer_fingerprint"]
    ):
        raise ValueError("base fingerprint manifest metadata mismatch")
    if not isinstance(source_manifest_payload, Mapping) or (
        source_manifest_payload.get("training_data_fingerprint") != metadata["training_data_fingerprint"]
    ):
        raise ValueError("source manifest training data fingerprint mismatch")
    if inventory["evaluation_report"]["sha256"] != metadata["evaluation_report_sha256"]:
        raise ValueError("evaluation report metadata digest mismatch")
    protocol_path, _ = _safe_artifact_path(root, inventory["evaluation_protocol"]["path"])
    try:
        protocol_payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("evaluation protocol must be a UTF-8 JSON protocol") from exc
    if not isinstance(protocol_payload, Mapping):
        raise ValueError("evaluation protocol must be a JSON object")
    validate_forgetting_protocol(protocol_payload)
    if protocol_payload["protocol_sha256"] != metadata["evaluation_protocol_sha256"]:
        raise ValueError("evaluation protocol identity digest mismatch")
    from .forgetting_monitor import validate_forgetting_protocol
    validate_forgetting_protocol(protocol_payload)
    report_path, _ = _safe_artifact_path(root, inventory["evaluation_report"]["path"])
    try:
        report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("evaluation report must be a UTF-8 JSON report") from exc
    if not isinstance(report_payload, Mapping) or report_payload.get("protocol_sha256") != metadata["evaluation_protocol_sha256"]:
        raise ValueError("evaluation report does not reference the frozen evaluation protocol")
    if ("parent_checkpoint" in inventory) != ("parent_checkpoint_sha256" in metadata):
        raise ValueError("parent checkpoint artifact and parent_checkpoint_sha256 must be supplied together")
    if metadata.get("parent_checkpoint_sha256") is not None:
        parent = inventory.get("parent_checkpoint")
        if parent is None or parent["sha256"] != metadata["parent_checkpoint_sha256"]:
            raise ValueError("parent checkpoint metadata digest mismatch")
    tokenizer_path, _ = _safe_artifact_path(root, inventory["tokenizer_artifact"]["path"])
    try:
        _, tokenizer_info = load_tokenizer_artifact(
            tokenizer_path,
            expected_sha256=metadata["tokenizer_artifact_sha256"],
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError("tokenizer artifact failed strict schema, digest, or implementation validation") from exc
    if tokenizer_info["tokenizer_sha256"] != metadata["tokenizer_artifact_sha256"]:
        raise ValueError("tokenizer artifact metadata digest mismatch")
    return dict(manifest)
