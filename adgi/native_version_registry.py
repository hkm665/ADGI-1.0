"""Atomic ADGI training-version registry with CAS promotion and rollback.

The registry stores verified immutable packages, an append-only hash-chained
event journal, and one atomically replaced active-version pointer. Hashes
provide integrity, not signatures, independent custody, or authorization.
"""
from __future__ import annotations

try:
    import fcntl
except ImportError:  # Keep the ADGI package importable on non-POSIX platforms.
    fcntl = None

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from .native_fingerprints import canonical_sha256
from .native_version_package import verify_version_package

REGISTRY_SCHEMA = "adgi-training-version-registry-v1"
POINTER_NAME = "ACTIVE.json"
EVENTS_NAME = "events.jsonl"
PACKAGES_DIR = "packages"


def _package_digest(value: Any) -> str:
    if (
        not isinstance(value, str) or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError("package digest must be a lowercase SHA-256 digest")
    return value


def _positive_generation(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("registry generation must be a positive integer")
    return value


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _fsync_directory(path: Path) -> None:
    """Persist directory-entry changes on the containing filesystem."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_tree(root: Path) -> None:
    """Durably flush every regular file and directory before publishing a package."""
    directories: list[Path] = []
    for current, child_directories, filenames in os.walk(root, topdown=True, followlinks=False):
        directory = Path(current)
        directories.append(directory)
        for name in child_directories:
            child = directory / name
            if child.is_symlink():
                raise ValueError("immutable package tree cannot contain symlink directories")
        for name in filenames:
            file_path = directory / name
            if file_path.is_symlink() or not file_path.is_file():
                raise ValueError("immutable package tree can contain only regular files")
            fd = os.open(
                file_path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    for directory in reversed(directories):
        _fsync_directory(directory)


@contextmanager
def _exclusive_lock(root: Path) -> Iterator[None]:
    if fcntl is None:
        raise RuntimeError("atomic version registry locking requires POSIX fcntl support")
    missing_directories: list[Path] = []
    cursor = root
    while not cursor.exists():
        missing_directories.append(cursor)
        if cursor.parent == cursor:
            break
        cursor = cursor.parent
    root.mkdir(parents=True, exist_ok=True)
    for created_directory in reversed(missing_directories):
        _fsync_directory(created_directory.parent)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("registry_root must be a real directory, not a symlink")
    lock_path = root / ".registry.lock"
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        if not os.path.isfile(lock_path) or lock_path.is_symlink():
            raise ValueError("registry lock must be a regular non-symlink file")
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _read_pointer(root: Path) -> dict[str, Any] | None:
    path = root / POINTER_NAME
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError("active version pointer must be a regular file")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("active version pointer is missing or invalid JSON") from exc
    required = {
        "schema", "generation", "package_sha256", "previous_package_sha256",
        "operation", "reason",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("active version pointer fields do not match schema")
    if value["schema"] != REGISTRY_SCHEMA:
        raise ValueError("unsupported active version pointer schema")
    if isinstance(value["generation"], bool) or not isinstance(value["generation"], int) or value["generation"] < 1:
        raise ValueError("active version pointer generation is invalid")
    for key in ("package_sha256",):
        digest = value[key]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"active pointer {key} must be a lowercase SHA-256 digest")
    previous = value["previous_package_sha256"]
    if previous is not None and (
        not isinstance(previous, str) or len(previous) != 64
        or any(c not in "0123456789abcdef" for c in previous)
    ):
        raise ValueError("active pointer previous_package_sha256 is invalid")
    if value["operation"] not in {"PROMOTE", "ROLLBACK"}:
        raise ValueError("active pointer operation is invalid")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("active pointer reason must be non-empty")
    return value


def _write_pointer(root: Path, pointer: dict[str, Any]) -> None:
    destination = root / POINTER_NAME
    fd, temporary = tempfile.mkstemp(prefix=POINTER_NAME + ".", suffix=".tmp", dir=str(root))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(_canonical_bytes(pointer))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        _fsync_directory(root)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_events(root: Path) -> list[dict[str, Any]]:
    path = root / EVENTS_NAME
    if not path.exists():
        return []
    if path.is_symlink() or not path.is_file():
        raise ValueError("registry event journal must be a regular file")
    events = []
    previous = "0" * 64
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"registry event journal has invalid JSON at line {line_number}") from exc
        if not isinstance(event, dict) or set(event) != {
            "sequence", "event_type", "timestamp", "payload",
            "previous_event_sha256", "event_sha256",
        }:
            raise ValueError(f"registry event schema is invalid at line {line_number}")
        if (
            isinstance(event["sequence"], bool) or not isinstance(event["sequence"], int)
            or event["sequence"] != line_number
            or event["previous_event_sha256"] != previous
        ):
            raise ValueError(f"registry event chain is broken at line {line_number}")
        if not isinstance(event["timestamp"], str) or not event["timestamp"]:
            raise ValueError(f"registry event timestamp is invalid at line {line_number}")
        supplied = event["event_sha256"]
        unsigned = dict(event)
        unsigned.pop("event_sha256")
        actual = canonical_sha256(unsigned)
        if supplied != actual:
            raise ValueError(f"registry event digest mismatch at line {line_number}")
        event_type = event["event_type"]
        payload = event["payload"]
        if event_type not in {"REGISTERED", "PROMOTION_INTENT", "PROMOTION_COMMITTED", "PROMOTION_ABORTED"}:
            raise ValueError(f"registry event type is unsupported at line {line_number}")
        if not isinstance(payload, dict):
            raise ValueError(f"registry event payload is invalid at line {line_number}")
        if event_type == "REGISTERED":
            if set(payload) != {"package_sha256"}:
                raise ValueError(f"registry registration payload is malformed at line {line_number}")
            _package_digest(payload["package_sha256"])
        elif event_type == "PROMOTION_INTENT":
            if set(payload) != {
                "from_package_sha256", "to_package_sha256", "generation",
                "operation", "reason",
            }:
                raise ValueError(f"promotion intent payload is malformed at line {line_number}")
            if payload["from_package_sha256"] is not None:
                _package_digest(payload["from_package_sha256"])
            _package_digest(payload["to_package_sha256"])
            _positive_generation(payload["generation"])
            if payload["operation"] not in {"PROMOTE", "ROLLBACK"}:
                raise ValueError(f"promotion intent operation is invalid at line {line_number}")
            if not isinstance(payload["reason"], str) or not payload["reason"].strip():
                raise ValueError(f"promotion intent reason is invalid at line {line_number}")
            if events and events[-1]["event_type"] == "PROMOTION_INTENT":
                raise ValueError(f"nested promotion intent at line {line_number}")
        elif event_type in {"PROMOTION_COMMITTED", "PROMOTION_ABORTED"}:
            expected_fields = {
                "intent_event_sha256", "from_package_sha256", "to_package_sha256",
                "generation", "operation",
            }
            if event_type == "PROMOTION_ABORTED":
                expected_fields.add("reason")
            if set(payload) != expected_fields:
                raise ValueError(f"promotion resolution payload is malformed at line {line_number}")
            if not events or events[-1]["event_type"] != "PROMOTION_INTENT":
                raise ValueError(f"promotion resolution has no immediately preceding intent at line {line_number}")
            intent = events[-1]
            _package_digest(payload["intent_event_sha256"])
            if payload["intent_event_sha256"] != intent["event_sha256"]:
                raise ValueError(f"promotion resolution intent reference is invalid at line {line_number}")
            if (
                payload["from_package_sha256"] != intent["payload"]["from_package_sha256"]
                or payload["to_package_sha256"] != intent["payload"]["to_package_sha256"]
                or payload["generation"] != intent["payload"]["generation"]
                or payload["operation"] != intent["payload"]["operation"]
            ):
                raise ValueError(f"promotion resolution does not match intent at line {line_number}")
            if event_type == "PROMOTION_ABORTED" and (
                not isinstance(payload["reason"], str) or not payload["reason"].strip()
            ):
                raise ValueError(f"promotion abort reason is invalid at line {line_number}")
        if events and events[-1]["event_type"] == "PROMOTION_INTENT" and event_type not in {
            "PROMOTION_COMMITTED", "PROMOTION_ABORTED",
        }:
            raise ValueError(f"promotion intent was not resolved before line {line_number}")
        events.append(event)
        previous = supplied
    return events


def _append_event(root: Path, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    events = _read_events(root)
    unsigned = {
        "sequence": len(events) + 1,
        "event_type": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
        "previous_event_sha256": events[-1]["event_sha256"] if events else "0" * 64,
    }
    event = {**unsigned, "event_sha256": canonical_sha256(unsigned)}
    path = root / EVENTS_NAME
    journal_was_missing = not path.exists()
    fd = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        encoded = memoryview(_canonical_bytes(event) + b"\n")
        offset = 0
        while offset < len(encoded):
            written = os.write(fd, encoded[offset:])
            if written <= 0:
                raise OSError("registry event append made no forward progress")
            offset += written
        os.fsync(fd)
    finally:
        os.close(fd)
    if journal_was_missing:
        _fsync_directory(root)
    return event


def abort_pending_promotion(
    registry_root: str | os.PathLike[str],
    *,
    expected_active_sha256: str | None,
    reason: str,
) -> dict[str, Any]:
    """Audibly abort an intent only when the active pointer is still unchanged.

    If the pointer already moved to the intent target, recovery must commit it;
    this function will not silently reverse or reinterpret that operation.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty audit explanation")
    if expected_active_sha256 is not None:
        _package_digest(expected_active_sha256)
    root = Path(registry_root)
    with _exclusive_lock(root):
        events = _read_events(root)
        if not events or events[-1]["event_type"] != "PROMOTION_INTENT":
            raise ValueError("registry has no unresolved promotion intent to abort")
        intent_event = events[-1]
        intent = intent_event["payload"]
        if intent["from_package_sha256"] != expected_active_sha256:
            raise RuntimeError("abort expected-active digest does not match promotion intent")
        pointer = _read_pointer(root)
        current_digest = pointer["package_sha256"] if pointer else None
        if current_digest != expected_active_sha256:
            raise RuntimeError("cannot abort: active pointer already changed; reconcile the promotion instead")
        if pointer is None and intent["generation"] != 1:
            raise ValueError("cannot abort inconsistent initial-generation intent")
        if pointer is not None and intent["generation"] != pointer["generation"] + 1:
            raise ValueError("cannot abort intent with inconsistent generation")
        payload = {
            "intent_event_sha256": intent_event["event_sha256"],
            "from_package_sha256": intent["from_package_sha256"],
            "to_package_sha256": intent["to_package_sha256"],
            "generation": intent["generation"],
            "operation": intent["operation"],
            "reason": reason.strip(),
        }
        event = _append_event(root, "PROMOTION_ABORTED", payload)
        return {"aborted": True, "event": event}


def _package_path(root: Path, package_sha256: str) -> Path:
    return root / PACKAGES_DIR / _package_digest(package_sha256)


def _reconcile_pending_intent(root: Path) -> None:
    events = _read_events(root)
    if not events or events[-1]["event_type"] != "PROMOTION_INTENT":
        return
    intent = events[-1]["payload"]
    pointer = _read_pointer(root)
    if pointer is None or (
        pointer["package_sha256"] != intent["to_package_sha256"]
        or pointer["previous_package_sha256"] != intent["from_package_sha256"]
        or pointer["generation"] != intent["generation"]
        or pointer["operation"] != intent["operation"]
        or pointer["reason"] != intent["reason"]
    ):
        raise ValueError("registry has an unresolved promotion intent; pointer and journal disagree")
    _append_event(root, "PROMOTION_COMMITTED", {
        "intent_event_sha256": events[-1]["event_sha256"],
        "from_package_sha256": intent["from_package_sha256"],
        "to_package_sha256": intent["to_package_sha256"],
        "generation": intent["generation"],
        "operation": intent["operation"],
    })


def register_version_package(
    registry_root: str | os.PathLike[str],
    package_root: str | os.PathLike[str],
) -> dict[str, Any]:
    """Copy a verified package into content-addressed registry storage."""
    root = Path(registry_root)
    source = Path(package_root)
    if not source.is_dir() or source.is_symlink():
        raise ValueError("package_root must be a real directory")
    verified = verify_version_package(source)
    digest = verified["package_sha256"]
    with _exclusive_lock(root):
        _reconcile_pending_intent(root)
        events = _read_events(root)
        registered_digests = {
            event["payload"]["package_sha256"]
            for event in events
            if event["event_type"] == "REGISTERED"
        }
        packages = root / PACKAGES_DIR
        packages_was_missing = not packages.exists()
        packages.mkdir(parents=True, exist_ok=True)
        if packages_was_missing:
            _fsync_directory(root)
        if packages.is_symlink() or not packages.is_dir():
            raise ValueError("registry packages directory must be a real directory")
        destination = _package_path(root, digest)
        if destination.exists():
            verify_version_package(destination, expected_package_sha256=digest)
            recovered_registration = digest not in registered_digests
            if recovered_registration:
                _append_event(root, "REGISTERED", {"package_sha256": digest})
            return {
                "package_sha256": digest,
                "package_path": str(destination),
                "already_registered": True,
                "registration_recovered": recovered_registration,
            }
        temporary = Path(tempfile.mkdtemp(prefix=digest + ".", dir=str(packages)))
        shutil.rmtree(temporary)
        try:
            shutil.copytree(source, temporary, symlinks=True)
            copied = verify_version_package(temporary, expected_package_sha256=digest)
            if copied["package_sha256"] != digest:
                raise ValueError("copied package identity changed during registration")
            _fsync_tree(temporary)
            os.replace(temporary, destination)
            _fsync_directory(packages)
            if digest not in registered_digests:
                _append_event(root, "REGISTERED", {"package_sha256": digest})
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return {"package_sha256": digest, "package_path": str(destination), "already_registered": False}


def _change_active(
    registry_root: str | os.PathLike[str],
    package_sha256: str,
    *,
    expected_active_sha256: str | None,
    reason: str,
    operation: str,
) -> dict[str, Any]:
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty audit explanation")
    if operation not in {"PROMOTE", "ROLLBACK"}:
        raise ValueError("unsupported registry operation")
    root = Path(registry_root)
    with _exclusive_lock(root):
        _reconcile_pending_intent(root)
        target = _package_path(root, package_sha256)
        if not target.is_dir():
            raise FileNotFoundError(f"version package is not registered: {package_sha256}")
        verify_version_package(target, expected_package_sha256=package_sha256)
        current = _read_pointer(root)
        current_digest = current["package_sha256"] if current else None
        if current_digest != expected_active_sha256:
            raise RuntimeError(
                f"active version compare-and-swap failed: expected {expected_active_sha256!r}, found {current_digest!r}"
            )
        if current_digest == package_sha256:
            return {"changed": False, "active": current}
        generation = (current["generation"] + 1) if current else 1
        intent = {
            "from_package_sha256": current_digest,
            "to_package_sha256": package_sha256,
            "generation": generation,
            "operation": operation,
            "reason": reason.strip(),
        }
        intent_event = _append_event(root, "PROMOTION_INTENT", intent)
        pointer = {
            "schema": REGISTRY_SCHEMA,
            "generation": generation,
            "package_sha256": package_sha256,
            "previous_package_sha256": current_digest,
            "operation": operation,
            "reason": reason.strip(),
        }
        _write_pointer(root, pointer)
        _append_event(root, "PROMOTION_COMMITTED", {
            "intent_event_sha256": intent_event["event_sha256"],
            "from_package_sha256": current_digest,
            "to_package_sha256": package_sha256,
            "generation": generation,
            "operation": operation,
        })
        return {"changed": True, "active": pointer}


def promote_version(
    registry_root: str | os.PathLike[str],
    package_sha256: str,
    *,
    expected_active_sha256: str | None,
    reason: str,
) -> dict[str, Any]:
    """Promote a registered package using an atomic compare-and-swap."""
    return _change_active(
        registry_root, package_sha256,
        expected_active_sha256=expected_active_sha256,
        reason=reason, operation="PROMOTE",
    )


def rollback_version(
    registry_root: str | os.PathLike[str],
    target_package_sha256: str,
    *,
    expected_active_sha256: str,
    reason: str,
) -> dict[str, Any]:
    """Roll back to an already registered package with CAS protection."""
    if not isinstance(expected_active_sha256, str) or not expected_active_sha256:
        raise ValueError("rollback requires the expected current active package digest")
    return _change_active(
        registry_root, target_package_sha256,
        expected_active_sha256=expected_active_sha256,
        reason=reason, operation="ROLLBACK",
    )


def get_active_version(registry_root: str | os.PathLike[str]) -> dict[str, Any] | None:
    root = Path(registry_root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("registry_root must be an existing real directory")
    pointer = _read_pointer(root)
    if pointer is None:
        return None
    package = _package_path(root, pointer["package_sha256"])
    verified = verify_version_package(package, expected_package_sha256=pointer["package_sha256"])
    return {"pointer": pointer, "manifest": verified}


def verify_version_registry(registry_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Verify event-chain integrity and consistency of active pointer state."""
    root = Path(registry_root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("registry_root must be an existing real directory")
    events = _read_events(root)
    pointer = _read_pointer(root)
    registered = {
        event["payload"]["package_sha256"]
        for event in events if event["event_type"] == "REGISTERED"
    }
    for digest in sorted(registered):
        verify_version_package(
            _package_path(root, digest), expected_package_sha256=digest,
        )
    pending = bool(events and events[-1]["event_type"] == "PROMOTION_INTENT")
    if pending:
        intent = events[-1]["payload"]
        pointer_digest = pointer["package_sha256"] if pointer else None
        pointer_is_target = pointer is not None and (
            pointer["package_sha256"] == intent["to_package_sha256"]
            and pointer["previous_package_sha256"] == intent["from_package_sha256"]
            and pointer["generation"] == intent["generation"]
            and pointer["operation"] == intent["operation"]
            and pointer["reason"] == intent["reason"]
        )
        pointer_is_unchanged = pointer_digest == intent["from_package_sha256"] and (
            (pointer is None and intent["generation"] == 1)
            or (pointer is not None and intent["generation"] == pointer["generation"] + 1)
        )
        if not pointer_is_target and not pointer_is_unchanged:
            raise ValueError("pending promotion intent matches neither prior nor target pointer state")
    if pointer is not None:
        active = _package_path(root, pointer["package_sha256"])
        verify_version_package(active, expected_package_sha256=pointer["package_sha256"])
        committed = next((e for e in reversed(events) if e["event_type"] == "PROMOTION_COMMITTED"), None)
        if not pending and (
            committed is None
            or committed["payload"]["to_package_sha256"] != pointer["package_sha256"]
            or committed["payload"]["generation"] != pointer["generation"]
        ):
            raise ValueError("active pointer does not match the latest committed promotion event")
    return {
        "schema": REGISTRY_SCHEMA,
        "event_count": len(events),
        "active_package_sha256": pointer["package_sha256"] if pointer else None,
        "active_generation": pointer["generation"] if pointer else 0,
        "pending_promotion_commit": pending,
        "integrity": "VERIFIED",
    }
