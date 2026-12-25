"""Durable immutable checkpoint objects and fenced session commits.

This module stores opaque checkpoint payload bytes. Model-specific deserialization and
candidate-state restoration remain the responsibility of the training integration.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping


MANIFEST_SCHEMA = "adgi-checkpoint-manifest-v2"


class CheckpointStoreError(RuntimeError):
    """Base error for checkpoint persistence and session coordination."""


class LeaseConflict(CheckpointStoreError):
    """A different owner currently holds an unexpired session lease."""


class StaleFence(CheckpointStoreError):
    """The owner or fencing token no longer identifies the active lease."""


class ParentConflict(CheckpointStoreError):
    """The requested parent/generation does not match the committed head."""


class IdempotencyConflict(CheckpointStoreError):
    """An idempotency key was reused for a different commit request."""


def _canonical_json(value: Any) -> bytes:
    try:
        text = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError(f"value is not canonical-JSON serializable: {exc}") from exc
    return text.encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size




def _fsync_directory(path: Path) -> None:
    """Persist directory entry updates on POSIX; tolerate platforms without O_DIRECTORY."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _ensure_directory(path: Path) -> None:
    """Create missing directory components and persist each parent entry."""
    missing = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        directory.mkdir()
        _fsync_directory(directory.parent)


class CheckpointStore:
    """File-backed immutable objects with SQLite-CAS session metadata.

    SQLite serializes metadata writers with BEGIN IMMEDIATE and FULL synchronous
    durability. Object bytes are published first under their SHA-256 name; a failed
    metadata transaction may leave an unreferenced object, never a false committed
    head. Committed object paths are never overwritten.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.root = Path(root)
        self.objects = self.root / "objects" / "sha256"
        self.temporary = self.root / "tmp"
        self.database = self.root / "checkpoint-index.sqlite3"
        self.clock = clock
        _ensure_directory(self.objects)
        _ensure_directory(self.temporary)
        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database, timeout=30.0, isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _initialize_database(self) -> None:
        connection = self._connect()
        try:
            schema_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if schema_version not in (0, 1):
                raise CheckpointStoreError(
                    f"unsupported checkpoint index schema version: {schema_version}"
                )
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    generation INTEGER NOT NULL,
                    head_digest TEXT,
                    lease_owner TEXT,
                    lease_expires_at REAL NOT NULL,
                    fencing_token INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS checkpoint_commits (
                    session_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    parent_digest TEXT,
                    object_digest TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    request_digest TEXT NOT NULL,
                    committed_at REAL NOT NULL,
                    PRIMARY KEY (session_id, idempotency_key),
                    UNIQUE (session_id, generation),
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );
                """
            )
            connection.execute("PRAGMA user_version=1")
        finally:
            connection.close()

    def _object_path(self, digest: str) -> Path:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("object digest must be a lowercase SHA-256 hex string")
        return self.objects / digest[:2] / digest

    def _publish_object(self, payload: bytes | str | os.PathLike[str]) -> tuple[str, int]:
        if isinstance(payload, bytes):
            digest, size = _sha256(payload), len(payload)
            source_path = None
        elif isinstance(payload, (str, os.PathLike)):
            source_path = Path(payload)
            if not source_path.is_file():
                raise FileNotFoundError(f"checkpoint payload file does not exist: {source_path}")
            digest, size = _sha256_file(source_path)
        else:
            raise TypeError("checkpoint payload must be bytes or a filesystem path")
        destination = self._object_path(digest)
        _ensure_directory(destination.parent)

        descriptor, temporary_name = tempfile.mkstemp(
            prefix="checkpoint-", suffix=".tmp", dir=self.temporary,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                if source_path is None:
                    stream.write(payload)
                else:
                    with source_path.open("rb") as source_stream:
                        for chunk in iter(lambda: source_stream.read(1024 * 1024), b""):
                            stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())

            read_back_digest, read_back_size = _sha256_file(temporary_path)
            if read_back_size != size or read_back_digest != digest:
                raise CheckpointStoreError("temporary checkpoint read-back verification failed")

            try:
                # Persist the immutable mode before atomically linking the inode
                # into its content-addressed location.
                os.chmod(temporary_path, 0o444)
                immutable_fd = os.open(temporary_path, os.O_RDONLY)
                try:
                    os.fsync(immutable_fd)
                finally:
                    os.close(immutable_fd)
                # A hard link publishes the already-fsynced inode atomically and
                # fails rather than replacing an existing content-addressed object.
                os.link(temporary_path, destination)
                _fsync_directory(destination.parent)
            except FileExistsError:
                existing_digest, existing_size = _sha256_file(destination)
                if existing_size != size or existing_digest != digest:
                    raise CheckpointStoreError("existing immutable object failed integrity verification")
        finally:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
        return digest, size

    def read_object(self, digest: str, *, expected_size: int | None = None) -> bytes:
        path = self._object_path(digest)
        try:
            payload = path.read_bytes()
        except FileNotFoundError as exc:
            raise CheckpointStoreError("checkpoint object is missing") from exc
        if expected_size is not None and len(payload) != expected_size:
            raise CheckpointStoreError("checkpoint object size does not match manifest")
        if _sha256(payload) != digest:
            raise CheckpointStoreError("checkpoint object SHA-256 verification failed")
        return payload

    def copy_head_to_file(self, session_id: str, destination: str | os.PathLike[str]):
        """Copy the current immutable head to a file while verifying it in bounded memory."""
        self._validate_identity(session_id, "session_id")
        destination = Path(destination)
        connection = self._connect()
        try:
            session = connection.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,),
            ).fetchone()
            if session is None or session["head_digest"] is None:
                return None
            commit = connection.execute(
                """SELECT * FROM checkpoint_commits
                   WHERE session_id=? AND generation=?""",
                (session_id, session["generation"]),
            ).fetchone()
            if commit is None:
                raise CheckpointStoreError("session head has no matching commit record")
            if commit["object_digest"] != session["head_digest"]:
                raise CheckpointStoreError("session head digest does not match commit record")
            result = self._commit_result(commit, replayed=False)
        finally:
            connection.close()

        manifest = result["manifest"]
        source = self._object_path(result["object_digest"])
        digest = hashlib.sha256()
        size = 0
        destination_created = False
        try:
            with source.open("rb") as source_stream:
                with destination.open("xb") as target_stream:
                    destination_created = True
                    for chunk in iter(lambda: source_stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                        size += len(chunk)
                        target_stream.write(chunk)
                    target_stream.flush()
                    os.fsync(target_stream.fileno())
        except FileNotFoundError as exc:
            if destination_created:
                try:
                    destination.unlink()
                except FileNotFoundError:
                    pass
            if not source.exists():
                raise CheckpointStoreError("checkpoint object is missing") from exc
            raise
        except Exception:
            if destination_created:
                try:
                    destination.unlink()
                except FileNotFoundError:
                    pass
            raise
        if size != manifest["payload_size"] or digest.hexdigest() != result["object_digest"]:
            try:
                destination.unlink()
            except FileNotFoundError:
                pass
            raise CheckpointStoreError("checkpoint object failed streamed integrity verification")
        return result

    def acquire_lease(
        self, session_id: str, owner: str, *, lease_seconds: float,
    ) -> dict[str, Any]:
        self._validate_identity(session_id, "session_id")
        self._validate_identity(owner, "owner")
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)):
            raise TypeError("lease_seconds must be a finite positive number")
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be a finite positive number")
        now = float(self.clock())
        expires = now + float(lease_seconds)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,),
            ).fetchone()
            if row is None:
                token = 1
                connection.execute(
                    "INSERT INTO sessions VALUES (?, 0, NULL, ?, ?, ?)",
                    (session_id, owner, expires, token),
                )
                generation, head = 0, None
            elif row["lease_expires_at"] > now and row["lease_owner"] != owner:
                raise LeaseConflict("session already has an unexpired lease")
            elif row["lease_expires_at"] > now:
                # A lease acquisition is a new ownership attempt, not a renewal.
                # Even the same owner label may be shared by two processes; allowing
                # reacquisition with the same fence would leave the older process valid.
                raise LeaseConflict("session already has an unexpired lease; use renew_lease")
            else:
                token = int(row["fencing_token"]) + 1
                connection.execute(
                    """UPDATE sessions
                       SET lease_owner=?, lease_expires_at=?, fencing_token=?
                       WHERE session_id=?""",
                    (owner, expires, token, session_id),
                )
                generation, head = int(row["generation"]), row["head_digest"]
            connection.commit()
            return {
                "session_id": session_id, "owner": owner,
                "fencing_token": token, "lease_expires_at": expires,
                "generation": generation, "head_digest": head,
            }
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def renew_lease(
        self, session_id: str, owner: str, fencing_token: int, *,
        lease_seconds: float,
    ) -> float:
        if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, (int, float)):
            raise TypeError("lease_seconds must be a finite positive number")
        if not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be a finite positive number")
        now = float(self.clock())
        expires = now + float(lease_seconds)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,),
            ).fetchone()
            self._assert_active_lease(row, owner, fencing_token, now)
            connection.execute(
                "UPDATE sessions SET lease_expires_at=? WHERE session_id=?",
                (expires, session_id),
            )
            connection.commit()
            return expires
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def release_lease(self, session_id: str, owner: str, fencing_token: int) -> None:
        now = float(self.clock())
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,),
            ).fetchone()
            self._assert_active_lease(row, owner, fencing_token, now)
            connection.execute(
                "UPDATE sessions SET lease_expires_at=? WHERE session_id=?",
                (now, session_id),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def commit_checkpoint(
        self,
        session_id: str,
        owner: str,
        fencing_token: int,
        *,
        expected_generation: int,
        expected_parent_digest: str | None,
        idempotency_key: str,
        payload: bytes | str | os.PathLike[str],
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._validate_identity(session_id, "session_id")
        self._validate_identity(owner, "owner")
        self._validate_identity(idempotency_key, "idempotency_key")
        if isinstance(expected_generation, bool) or not isinstance(expected_generation, int) or expected_generation < 0:
            raise ValueError("expected_generation must be a non-negative integer")
        if expected_parent_digest is not None:
            self._object_path(expected_parent_digest)
        if not isinstance(payload, bytes) and not isinstance(payload, (str, os.PathLike)):
            raise TypeError("checkpoint payload must be bytes or a filesystem path")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        metadata_json = _canonical_json(dict(metadata)).decode("utf-8")
        if isinstance(payload, bytes):
            object_digest, object_size = _sha256(payload), len(payload)
        else:
            payload_path = Path(payload)
            if not payload_path.is_file():
                raise FileNotFoundError(f"checkpoint payload file does not exist: {payload_path}")
            object_digest, object_size = _sha256_file(payload_path)
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "payload_sha256": object_digest,
            "payload_size": object_size,
            "metadata": json.loads(metadata_json),
        }
        manifest_json = _canonical_json(manifest).decode("utf-8")
        request_digest = _sha256(_canonical_json({
            "session_id": session_id,
            "expected_generation": expected_generation,
            "expected_parent_digest": expected_parent_digest,
            "object_digest": object_digest,
            "manifest": manifest,
        }))

        # Cheap preflight avoids publishing bytes for an already-stale writer.
        # The same checks are repeated after fsync/publication to close the race
        # where a lease expires or another writer advances the head meanwhile.
        now = float(self.clock())
        preflight = self._connect()
        try:
            preflight.execute("BEGIN IMMEDIATE")
            prior = preflight.execute(
                """SELECT * FROM checkpoint_commits
                   WHERE session_id=? AND idempotency_key=?""",
                (session_id, idempotency_key),
            ).fetchone()
            if prior is not None:
                if prior["request_digest"] != request_digest:
                    raise IdempotencyConflict("idempotency key was already used for a different commit")
                preflight.commit()
                return self._commit_result(prior, replayed=True)
            session = preflight.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,),
            ).fetchone()
            self._assert_active_lease(session, owner, fencing_token, now)
            if int(session["generation"]) != expected_generation:
                raise ParentConflict("session generation changed; checkpoint commit rejected")
            if session["head_digest"] != expected_parent_digest:
                raise ParentConflict("session parent checkpoint changed; checkpoint commit rejected")
            preflight.commit()
        except Exception:
            preflight.rollback()
            raise
        finally:
            preflight.close()

        # Publish immutable bytes before the metadata transaction. If the second
        # fence/CAS check fails, this can leave only an unreferenced immutable object.
        published_digest, published_size = self._publish_object(payload)
        if published_digest != object_digest or published_size != object_size:
            raise CheckpointStoreError("published checkpoint object differs from preflight digest")

        now = float(self.clock())
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            prior = connection.execute(
                """SELECT * FROM checkpoint_commits
                   WHERE session_id=? AND idempotency_key=?""",
                (session_id, idempotency_key),
            ).fetchone()
            if prior is not None:
                if prior["request_digest"] != request_digest:
                    raise IdempotencyConflict("idempotency key was already used for a different commit")
                connection.commit()
                return self._commit_result(prior, replayed=True)

            session = connection.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,),
            ).fetchone()
            self._assert_active_lease(session, owner, fencing_token, now)
            if int(session["generation"]) != expected_generation:
                raise ParentConflict("session generation changed; checkpoint commit rejected")
            if session["head_digest"] != expected_parent_digest:
                raise ParentConflict("session parent checkpoint changed; checkpoint commit rejected")

            generation = expected_generation + 1
            connection.execute(
                """INSERT INTO checkpoint_commits
                   (session_id, idempotency_key, generation, parent_digest,
                    object_digest, manifest_json, request_digest, committed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (session_id, idempotency_key, generation, expected_parent_digest,
                 object_digest, manifest_json, request_digest, now),
            )
            connection.execute(
                """UPDATE sessions SET generation=?, head_digest=?
                   WHERE session_id=?""",
                (generation, object_digest, session_id),
            )
            committed = connection.execute(
                """SELECT * FROM checkpoint_commits
                   WHERE session_id=? AND idempotency_key=?""",
                (session_id, idempotency_key),
            ).fetchone()
            connection.commit()
            return self._commit_result(committed, replayed=False)
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get_commit(
        self, session_id: str, idempotency_key: str,
    ) -> dict[str, Any] | None:
        """Return a verified idempotency record without requiring a live lease."""
        self._validate_identity(session_id, "session_id")
        self._validate_identity(idempotency_key, "idempotency_key")
        connection = self._connect()
        try:
            row = connection.execute(
                """SELECT * FROM checkpoint_commits
                   WHERE session_id=? AND idempotency_key=?""",
                (session_id, idempotency_key),
            ).fetchone()
            return self._commit_result(row, replayed=True) if row is not None else None
        finally:
            connection.close()

    def get_head_metadata(self, session_id: str) -> dict[str, Any] | None:
        """Return the committed head manifest without loading checkpoint bytes.

        Callers that need to inspect tokenizer/model metadata can do so without
        materializing a potentially multi-gigabyte payload. Use get_head() or
        read_object() before restoring so payload integrity is verified.
        """
        self._validate_identity(session_id, "session_id")
        connection = self._connect()
        try:
            session = connection.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,),
            ).fetchone()
            if session is None or session["head_digest"] is None:
                return None
            commit = connection.execute(
                """SELECT * FROM checkpoint_commits
                   WHERE session_id=? AND generation=?""",
                (session_id, session["generation"]),
            ).fetchone()
            if commit is None:
                raise CheckpointStoreError("session head has no matching commit record")
            if commit["object_digest"] != session["head_digest"]:
                raise CheckpointStoreError("session head digest does not match commit record")
            return self._commit_result(commit, replayed=False)
        finally:
            connection.close()

    def get_head(self, session_id: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            session = connection.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,),
            ).fetchone()
            if session is None or session["head_digest"] is None:
                return None
            commit = connection.execute(
                """SELECT * FROM checkpoint_commits
                   WHERE session_id=? AND generation=?""",
                (session_id, session["generation"]),
            ).fetchone()
            if commit is None:
                raise CheckpointStoreError("session head has no matching commit record")
            if commit["object_digest"] != session["head_digest"]:
                raise CheckpointStoreError("session head digest does not match commit record")
            result = self._commit_result(commit, replayed=False)
            manifest = result["manifest"]
            result["payload"] = self.read_object(
                result["object_digest"], expected_size=manifest["payload_size"],
            )
            return result
        finally:
            connection.close()

    @staticmethod
    def _commit_result(row: sqlite3.Row, *, replayed: bool) -> dict[str, Any]:
        manifest = json.loads(row["manifest_json"])
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != MANIFEST_SCHEMA
            or manifest.get("payload_sha256") != row["object_digest"]
            or isinstance(manifest.get("payload_size"), bool)
            or not isinstance(manifest.get("payload_size"), int)
            or manifest["payload_size"] < 0
            or not isinstance(manifest.get("metadata"), dict)
        ):
            raise CheckpointStoreError("committed checkpoint manifest is invalid")
        return {
            "session_id": row["session_id"],
            "generation": int(row["generation"]),
            "parent_digest": row["parent_digest"],
            "object_digest": row["object_digest"],
            "manifest": manifest,
            "idempotency_key": row["idempotency_key"],
            "committed_at": float(row["committed_at"]),
            "replayed": replayed,
        }

    @staticmethod
    def _validate_identity(value: str, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")

    @staticmethod
    def _assert_active_lease(
        row: sqlite3.Row | None, owner: str, fencing_token: int, now: float,
    ) -> None:
        if row is None:
            raise StaleFence("session does not exist or has no active lease")
        if (
            row["lease_owner"] != owner
            or int(row["fencing_token"]) != fencing_token
            or float(row["lease_expires_at"]) <= now
        ):
            raise StaleFence("session lease expired or fencing token is stale")
