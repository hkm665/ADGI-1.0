"""Immutable, content-addressed tokenizer artifacts for ADGI.

Artifacts are created once and never overwritten. Batch corpus lineage is not
part of tokenizer identity; the serialized tokenizer contract is.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

from .native_tokenizer import ByteBPETokenizer
from .halc import HALCTokenizer
from .native_transformer import ByteTokenizer

ARTIFACT_SCHEMA = "adgi-tokenizer-artifact-v1"


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def tokenizer_to_artifact_metadata(tokenizer: Any) -> dict:
    if isinstance(tokenizer, (ByteBPETokenizer, HALCTokenizer)):
        return tokenizer.to_metadata()
    if isinstance(tokenizer, ByteTokenizer):
        return {
            "tokenizer": "adgi-utf8-byte-tokenizer-v1",
            "vocab_size": int(tokenizer.vocab_size),
            "special_tokens": {
                "pad": int(tokenizer.PAD), "bos": int(tokenizer.BOS),
                "eos": int(tokenizer.EOS), "unk": int(tokenizer.UNK),
            },
            "encoding": "utf-8 bytes mapped to token_id=byte+4",
        }
    raise TypeError("unsupported ADGI tokenizer artifact type")


def save_tokenizer_artifact(tokenizer: Any, path: str | os.PathLike[str]) -> dict:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = tokenizer_to_artifact_metadata(tokenizer)
    artifact = {
        "schema": ARTIFACT_SCHEMA,
        "tokenizer_metadata": metadata,
        "tokenizer_sha256": hashlib.sha256(_canonical(metadata)).hexdigest(),
    }
    encoded = _canonical(artifact)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        # Hard-link publication is atomic and refuses to replace an existing artifact.
        os.link(temporary, destination)
    except FileExistsError as exc:
        raise FileExistsError(f"tokenizer artifact is immutable and already exists: {destination}") from exc
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {
        "path": str(destination),
        "tokenizer_sha256": artifact["tokenizer_sha256"],
        "schema": ARTIFACT_SCHEMA,
    }


def load_tokenizer_artifact_bytes(
    encoded: bytes, *, expected_sha256: str | None = None,
):
    """Load and verify an immutable tokenizer artifact from one byte snapshot."""
    if not isinstance(encoded, bytes):
        raise TypeError("encoded tokenizer artifact must be bytes")
    try:
        artifact = json.loads(encoded.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("tokenizer artifact must be valid UTF-8 JSON") from exc
    if not isinstance(artifact, Mapping) or artifact.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError("unsupported tokenizer artifact schema")
    metadata = artifact.get("tokenizer_metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("tokenizer artifact metadata must be a mapping")
    digest = hashlib.sha256(_canonical(dict(metadata))).hexdigest()
    if artifact.get("tokenizer_sha256") != digest:
        raise ValueError("tokenizer artifact SHA-256 mismatch")
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("tokenizer artifact does not match expected SHA-256")
    if metadata.get("tokenizer") == ByteBPETokenizer.tokenizer_id:
        tokenizer = ByteBPETokenizer.from_metadata(metadata)
    elif metadata.get("schema") == HALCTokenizer.tokenizer_id:
        tokenizer = HALCTokenizer.from_metadata(metadata)
    elif metadata.get("tokenizer") == "adgi-utf8-byte-tokenizer-v1":
        tokenizer = ByteTokenizer()
        if metadata != tokenizer_to_artifact_metadata(tokenizer):
            raise ValueError("fixed byte tokenizer artifact contract mismatch")
    else:
        raise ValueError("unsupported tokenizer artifact implementation")
    return tokenizer, {
        "schema": ARTIFACT_SCHEMA,
        "tokenizer_sha256": digest,
        "tokenizer_metadata": dict(metadata),
    }


def load_tokenizer_artifact(path: str | os.PathLike[str], *, expected_sha256: str | None = None):
    source = Path(path)
    return load_tokenizer_artifact_bytes(
        source.read_bytes(), expected_sha256=expected_sha256,
    )
