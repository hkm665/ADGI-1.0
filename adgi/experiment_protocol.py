"""Auditable three-way data split and one-time sealed-test release protocol.

This module enforces identity separation and immutable digest records. It does
not provide cryptographic secrecy or independent custody of sealed data.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


class ExperimentProtocolError(ValueError):
    pass


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ExperimentProtocolError(f"value is not canonical-JSON serializable: {exc}") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _validate_partition(name: str, observations: list[dict[str, Any]]) -> tuple[list[str], str]:
    if not isinstance(observations, list) or not observations:
        raise ExperimentProtocolError(f"{name} must be a non-empty list")
    ids = []
    for index, observation in enumerate(observations):
        if not isinstance(observation, dict):
            raise ExperimentProtocolError(f"{name}[{index}] must be an object")
        oid = observation.get("id")
        if not isinstance(oid, str) or not oid.strip():
            raise ExperimentProtocolError(f"{name}[{index}].id must be a non-empty string")
        ids.append(oid)
    if len(ids) != len(set(ids)):
        raise ExperimentProtocolError(f"{name} contains duplicate observation IDs")
    return ids, _digest(observations)


def build_split_manifest(train: list[dict[str, Any]],
                         validation: list[dict[str, Any]],
                         sealed_test: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate mutually exclusive partitions and return content-addressed manifest."""
    parts = {
        "TRAIN": _validate_partition("TRAIN", train),
        "VALIDATION": _validate_partition("VALIDATION", validation),
        "SEALED_TEST": _validate_partition("SEALED_TEST", sealed_test),
    }
    names = list(parts)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = sorted(set(parts[left][0]) & set(parts[right][0]))
            if overlap:
                raise ExperimentProtocolError(f"{left}/{right} ID overlap: {overlap}")
    body = {
        "schema": "adgi.split-manifest.v1",
        "partitions": {
            name: {"count": len(parts[name][0]), "observation_ids": sorted(parts[name][0]),
                   "content_sha256": parts[name][1]}
            for name in names
        },
        "id_sets_pairwise_disjoint": True,
    }
    body["manifest_sha256"] = _digest(body)
    return body


def _write_exclusive(path: str | Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = _canonical_bytes(payload) + b"\n"
    try:
        fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise ExperimentProtocolError(f"immutable record already exists: {target}") from exc
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        try:
            target.unlink()
        except OSError:
            pass
        raise


def freeze_experiment(split_manifest: dict[str, Any], candidate_manifest: Any,
                      configuration: dict[str, Any], code_commit: str,
                      freeze_path: str | Path) -> dict[str, Any]:
    """Freeze the selected candidates/configuration before sealed data is released."""
    if not isinstance(code_commit, str) or re.fullmatch(r"[0-9a-fA-F]{40}", code_commit) is None:
        raise ExperimentProtocolError("code_commit must be a 40-character Git commit SHA")
    if split_manifest.get("schema") != "adgi.split-manifest.v1":
        raise ExperimentProtocolError("unsupported split manifest")
    expected = dict(split_manifest)
    supplied_digest = expected.pop("manifest_sha256", None)
    if supplied_digest != _digest(expected):
        raise ExperimentProtocolError("split manifest digest mismatch")
    payload = {
        "schema": "adgi.experiment-freeze.v1",
        "split_manifest_sha256": supplied_digest,
        "candidate_manifest_sha256": _digest(candidate_manifest),
        "configuration_sha256": _digest(configuration),
        "code_commit": code_commit,
        "code_commit_verification": "CALLER_SUPPLIED_SHA_FORMAT_ONLY_NOT_AUTHENTICATED",
        "sealed_test_content_digest_computed_before_freeze": True,
        "sealed_test_values_used_for_candidate_selection_before_freeze": False,
        "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
    }
    payload["freeze_sha256"] = _digest(payload)
    _write_exclusive(freeze_path, payload)
    return payload


def unseal_sealed_test(freeze_path: str | Path, train: list[dict[str, Any]],
                       validation: list[dict[str, Any]], sealed_test: list[dict[str, Any]],
                       unseal_path: str | Path, *, candidate_manifest: Any,
                       configuration: dict[str, Any], code_commit: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify frozen split digest and create a one-time, immutable unseal record."""
    try:
        freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentProtocolError(f"cannot read freeze record: {exc}") from exc
    if freeze.get("schema") != "adgi.experiment-freeze.v1":
        raise ExperimentProtocolError("unsupported freeze record schema")
    supplied = freeze.get("freeze_sha256")
    body = dict(freeze)
    body.pop("freeze_sha256", None)
    if supplied != _digest(body):
        raise ExperimentProtocolError("freeze record digest mismatch")
    manifest = build_split_manifest(train, validation, sealed_test)
    if manifest["manifest_sha256"] != freeze.get("split_manifest_sha256"):
        raise ExperimentProtocolError("data partitions differ from the frozen split manifest")
    if _digest(candidate_manifest) != freeze.get("candidate_manifest_sha256"):
        raise ExperimentProtocolError("candidate manifest differs from the frozen selection")
    if _digest(configuration) != freeze.get("configuration_sha256"):
        raise ExperimentProtocolError("configuration differs from the frozen experiment")
    if (not isinstance(code_commit, str)
            or re.fullmatch(r"[0-9a-fA-F]{40}", code_commit) is None
            or code_commit != freeze.get("code_commit")):
        raise ExperimentProtocolError("code commit differs from the frozen experiment or is not a full SHA")
    record = {
        "schema": "adgi.sealed-unseal.v1",
        "freeze_sha256": supplied,
        "sealed_test_content_sha256": manifest["partitions"]["SEALED_TEST"]["content_sha256"],
        "sealed_test_count": len(sealed_test),
        "sealed_test_ids": manifest["partitions"]["SEALED_TEST"]["observation_ids"],
        "release_status": "UNSEALED_ONCE",
        "blindness_status": "NOT_INDEPENDENTLY_BLINDED",
    }
    record["unseal_sha256"] = _digest(record)
    _write_exclusive(unseal_path, record)
    return sealed_test, record
