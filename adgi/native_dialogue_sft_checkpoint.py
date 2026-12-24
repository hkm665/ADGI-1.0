"""Safe base-checkpoint initialization for dialogue SFT."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
from datetime import datetime
from typing import Any

import torch

from .native_training import CHECKPOINT_SCHEMA, load_native_checkpoint
from .native_tokenizer import ByteBPETokenizer
from .native_transformer import NativeTransformerConfig, build_model




def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_base_corpus_rights(metadata: dict[str, Any]) -> dict[str, Any]:
    """Require explicit, fingerprint-bound approval for the base training corpus."""
    corpus = metadata.get("corpus")
    identity = metadata.get("adgi_training_identity")
    identity = identity if isinstance(identity, dict) else {}
    corpus = corpus if isinstance(corpus, dict) else {}

    approval = identity.get("base_corpus_rights_approval")
    if approval is None:
        approval = corpus.get("rights_approval")
    fingerprint = identity.get("base_corpus_fingerprint") or corpus.get("corpus_fingerprint")
    document_count = identity.get("base_corpus_document_count")
    if document_count is None:
        document_count = corpus.get("document_count")
    provenance_complete = identity.get("base_corpus_provenance_complete")
    if provenance_complete is None:
        provenance_complete = corpus.get("provenance_complete")

    if provenance_complete is not True:
        raise PermissionError("base checkpoint corpus provenance is incomplete")
    if not isinstance(approval, dict):
        raise PermissionError("base checkpoint lacks explicit training-rights approval")
    if approval.get("schema") != "adgi-corpus-rights-approval-v1":
        raise PermissionError("base checkpoint has unsupported corpus-rights approval schema")
    if approval.get("approval_status") != "approved" or approval.get("training_rights_approved") is not True:
        raise PermissionError("base checkpoint corpus is not explicitly approved for model training")
    if approval.get("corpus_fingerprint") != fingerprint or not isinstance(fingerprint, str):
        raise PermissionError("base checkpoint rights approval is not bound to its corpus fingerprint")
    if (
        not isinstance(document_count, int) or isinstance(document_count, bool)
        or document_count <= 0
        or approval.get("document_approval_count") != document_count
    ):
        raise PermissionError("base checkpoint rights approval document count does not match corpus")
    uses = approval.get("permitted_uses")
    if not isinstance(uses, list) or "model_training" not in uses:
        raise PermissionError("base checkpoint rights approval does not permit model_training")
    jurisdictions = approval.get("jurisdictions")
    if (
        not isinstance(jurisdictions, list) or not jurisdictions
        or any(not isinstance(item, str) or not item.strip() for item in jurisdictions)
    ):
        raise PermissionError("base checkpoint rights approval has no jurisdiction scope")
    for field in ("approved_by", "approval_ref", "approved_at", "approval_manifest_sha256"):
        value = approval.get(field)
        if not isinstance(value, str) or not value.strip():
            raise PermissionError(f"base checkpoint rights approval is missing {field}")
    if len(approval["approval_manifest_sha256"]) != 64 or any(
        char not in "0123456789abcdef" for char in approval["approval_manifest_sha256"].lower()
    ):
        raise PermissionError("base checkpoint rights approval manifest digest is invalid")
    full_manifest = identity.get("base_corpus_rights_manifest")
    if full_manifest is None:
        full_manifest = approval.get("approval_manifest")
    if not isinstance(full_manifest, dict):
        raise PermissionError("base checkpoint lacks the full per-document rights approval manifest")
    canonical = json.dumps(
        full_manifest, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )
    actual_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if actual_digest != approval["approval_manifest_sha256"].lower():
        raise PermissionError("base checkpoint rights approval manifest digest does not match full manifest")
    for field in (
        "schema", "approval_status", "training_rights_approved",
        "approved_by", "approval_ref", "approved_at", "corpus_fingerprint",
    ):
        if full_manifest.get(field) != approval.get(field):
            raise PermissionError(f"base checkpoint rights summary differs from full manifest: {field}")
    if sorted(full_manifest.get("jurisdictions", [])) != sorted(jurisdictions):
        raise PermissionError("base checkpoint rights jurisdictions differ from full manifest")
    if sorted(full_manifest.get("permitted_uses", [])) != sorted(uses):
        raise PermissionError("base checkpoint permitted uses differ from full manifest")
    rows = full_manifest.get("document_approvals")
    if not isinstance(rows, list) or len(rows) != document_count:
        raise PermissionError("base checkpoint full rights manifest has incomplete document approvals")
    seen_document_ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise PermissionError("base checkpoint document rights entry is not an object")
        document_id = row.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip() or document_id in seen_document_ids:
            raise PermissionError("base checkpoint document rights IDs are missing or duplicated")
        seen_document_ids.add(document_id)
        if row.get("approval_status") != "approved" or row.get("training_rights_approved") is not True:
            raise PermissionError(f"base checkpoint document {document_id} is not approved for model training")
        for field in ("reviewer", "evidence_reference", "license_ref"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise PermissionError(f"base checkpoint document {document_id} is missing {field}")
        if not isinstance(row.get("license_status"), str) or row["license_status"] == "unknown":
            raise PermissionError(f"base checkpoint document {document_id} has unknown license status")
        for field in ("content_sha256",):
            value = row.get(field)
            if not isinstance(value, str) or len(value) != 64 or any(
                char not in "0123456789abcdef" for char in value.lower()
            ):
                raise PermissionError(f"base checkpoint document {document_id} has invalid {field}")
        reviewed_at = row.get("reviewed_at")
        try:
            reviewed = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
        except (AttributeError, ValueError) as exc:
            raise PermissionError(f"base checkpoint document {document_id} has invalid reviewed_at") from exc
        if reviewed.tzinfo is None or reviewed.utcoffset() is None:
            raise PermissionError(f"base checkpoint document {document_id} reviewed_at lacks timezone")
        if row.get("source_id") is not None:
            for field in (
                "source_id", "source_version", "source_document_path",
                "source_content_sha256", "source_archive_sha256",
            ):
                value = row.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise PermissionError(f"base checkpoint document {document_id} is missing {field}")
                if field.endswith("sha256") and (
                    len(value) != 64 or any(char not in "0123456789abcdef" for char in value.lower())
                ):
                    raise PermissionError(f"base checkpoint document {document_id} has invalid {field}")
    try:
        approved_at = datetime.fromisoformat(approval["approved_at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise PermissionError("base checkpoint rights approval timestamp is invalid") from exc
    if approved_at.tzinfo is None or approved_at.utcoffset() is None:
        raise PermissionError("base checkpoint rights approval timestamp must include a timezone")
    return approval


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

    _validate_base_corpus_rights(metadata)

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
        "parent_checkpoint_sha256": _sha256_file(source),
        "initialization": "base_checkpoint",
    }


def build_dialogue_sft_checkpoint_metadata(
    base_metadata: dict[str, Any], *, train_jsonl_sha256: str,
    validation_jsonl_sha256: str, train_tree_ids_sha256: str,
    validation_tree_ids_sha256: str,
) -> dict[str, Any]:
    """Retain the frozen tokenizer identity while attaching new SFT lineage."""
    metadata = dict(base_metadata)
    base_corpus = metadata.get("corpus")
    base_corpus = base_corpus if isinstance(base_corpus, dict) else {}
    identity = metadata.get("adgi_training_identity")
    identity = dict(identity) if isinstance(identity, dict) else {}
    if not isinstance(identity.get("base_corpus_rights_approval"), dict):
        identity["base_corpus_rights_approval"] = base_corpus.get("rights_approval")
        identity["base_corpus_rights_manifest"] = (
            base_corpus.get("rights_approval", {}).get("approval_manifest")
            if isinstance(base_corpus.get("rights_approval"), dict) else None
        )
        identity["base_corpus_fingerprint"] = base_corpus.get("corpus_fingerprint")
        identity["base_corpus_document_count"] = base_corpus.get("document_count")
        identity["base_corpus_provenance_complete"] = base_corpus.get("provenance_complete")
    metadata["corpus"] = {
        "kind": "dialogue_sft",
        "train_jsonl_sha256": train_jsonl_sha256,
        "validation_jsonl_sha256": validation_jsonl_sha256,
        "train_tree_ids_sha256": train_tree_ids_sha256,
        "validation_tree_ids_sha256": validation_tree_ids_sha256,
    }
    identity.update({
        "objective": "multi-turn-natural-language-dialogue-sft",
        "train_jsonl_sha256": train_jsonl_sha256,
        "validation_jsonl_sha256": validation_jsonl_sha256,
    })
    metadata["adgi_training_identity"] = identity
    return metadata
