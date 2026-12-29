"""Command-line entry point for ADGI-native text pretraining."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
import json
import os
import random
from datetime import datetime

import torch

from .checkpoint_store import CheckpointStore
from .native_checkpoint_store import (
    NativeCheckpointStoreWriter,
    resume_native_training_from_store,
)
from .native_data import (
    build_stateful_text_dataloaders,
    corpus_fingerprint,
    load_text_documents,
    split_text_documents,
    round_source_corpus_fingerprint,
)
from .native_tokenizer import ByteBPETokenizer
from .multi_round_extraction import LEDGER_SCHEMA, ledger_digest
from .native_training import _validated_multi_round_metadata
from .native_training import (
    CHECKPOINT_SCHEMA,
    NativeTrainingConfig,
    train_native_transformer,
)
from .native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from .native_fingerprints import build_base_fingerprint_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 .txt/.md files or JSONL corpus directory/file")
    parser.add_argument("--output", required=True, help="checkpoint destination")
    parser.add_argument("--resume", help="resume from an ADGI checkpoint with identical corpus/tokenizer metadata")
    parser.add_argument("--checkpoint-store", help="durable checkpoint object-store directory")
    parser.add_argument("--session-id", help="checkpoint-store training session ID")
    parser.add_argument("--lease-owner", help="unique checkpoint writer identity")
    parser.add_argument("--lease-seconds", type=float, default=3600.0)
    parser.add_argument("--round-manifest", help="JSON MRKE round identity manifest")
    parser.add_argument("--allow-multi-round-transition", action="store_true", help="explicitly authorize loading the exact parent-round checkpoint")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--profile", choices=("smoke", "adgi_12l", "adgi_48l", "experimental_80l"), default="smoke", help="explicit model scale; smoke is non-canonical")
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--use-cognitive-context", action="store_true")
    parser.add_argument("--packing", action="store_true", help="enable opt-in boundary-safe length-aware segment packing; incompatible with cognitive prefix context")
    parser.add_argument("--activation-checkpointing", action="store_true", help="opt in to dense SwiGLU activation checkpointing during training; increases compute and is incompatible with MoE")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--diagnostic-interval-steps", type=int, default=100)
    parser.add_argument("--max-diagnostic-records", type=int, default=1000)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=32768)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=200000)
    parser.add_argument("--require-provenance", action="store_true", help="reject documents without explicit license status and license reference")
    parser.add_argument("--approved-corpus-manifest", help="reviewed JSON rights-approval manifest bound to the exact corpus fingerprint")
    parser.add_argument("--require-rights-approval", action="store_true", help="fail closed unless an explicit training-rights approval manifest matches this corpus")
    parser.add_argument("--device", default="cpu")
    return parser


def _load_approved_corpus_manifest(path, documents):
    """Validate global and per-document human rights approval for this exact corpus.

    License labels and URLs are evidence references only; this function never
    infers training permission from a license name or public-domain assertion.
    Every loaded document must have a matching, explicit, evidence-backed
    training-rights decision in the approval manifest.
    """
    if not path:
        raise PermissionError("--require-rights-approval requires --approved-corpus-manifest")
    try:
        with open(path, "r", encoding="utf-8") as stream:
            approval = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError(f"cannot read approved corpus rights manifest: {exc}") from exc
    if not isinstance(approval, dict):
        raise PermissionError("approved corpus rights manifest must be a JSON object")

    required_text = ("approved_by", "approval_ref", "corpus_fingerprint")
    for field in required_text:
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise PermissionError(f"approved corpus rights manifest requires non-empty {field}")
    if approval.get("schema") != "adgi-corpus-rights-approval-v1":
        raise PermissionError("unsupported approved corpus rights manifest schema")
    if approval.get("approval_status") != "approved" or approval.get("training_rights_approved") is not True:
        raise PermissionError("corpus rights manifest does not explicitly approve model training")
    if approval["corpus_fingerprint"] != corpus_fingerprint(documents):
        raise PermissionError("approved corpus rights manifest fingerprint does not match the loaded corpus")
    uses = approval.get("permitted_uses")
    if (not isinstance(uses, list) or any(not isinstance(item, str) for item in uses)
            or "model_training" not in uses):
        raise PermissionError("corpus rights manifest must explicitly include permitted_uses=model_training")
    jurisdictions = approval.get("jurisdictions")
    if (not isinstance(jurisdictions, list) or not jurisdictions
            or any(not isinstance(item, str) or not item.strip() for item in jurisdictions)):
        raise PermissionError("corpus rights manifest requires explicit jurisdictions")

    def require_aware_timestamp(value, field):
        if not isinstance(value, str) or not value.strip():
            raise PermissionError(f"{field} must be a non-empty ISO-8601 timestamp")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise PermissionError(f"{field} must be an ISO-8601 timestamp") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise PermissionError(f"{field} must include a timezone")

    require_aware_timestamp(approval.get("approved_at"), "approved_at")

    if not isinstance(documents, (list, tuple)) or not documents:
        raise PermissionError("rights approval requires a non-empty loaded corpus")
    expected = {}
    for document in documents:
        document_id = getattr(document, "document_id", None)
        if not isinstance(document_id, str) or not document_id.strip() or document_id in expected:
            raise PermissionError("loaded corpus requires unique non-empty document IDs")
        expected[document_id] = document

    rows = approval.get("document_approvals")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise PermissionError("rights manifest must contain exactly one document_approvals entry per loaded document")
    approved_documents = {}
    for row in rows:
        if not isinstance(row, dict):
            raise PermissionError("each document rights approval must be an object")
        document_id = row.get("document_id")
        if not isinstance(document_id, str) or document_id not in expected:
            raise PermissionError("document rights approval contains an unknown document_id")
        if document_id in approved_documents:
            raise PermissionError(f"duplicate document rights approval: {document_id}")
        document = expected[document_id]
        if row.get("approval_status") != "approved" or row.get("training_rights_approved") is not True:
            raise PermissionError(f"document {document_id} is not explicitly approved for model training")
        if not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip():
            raise PermissionError(f"document {document_id} requires a named rights reviewer")
        if not isinstance(row.get("evidence_reference"), str) or not row["evidence_reference"].strip():
            raise PermissionError(f"document {document_id} requires a rights evidence reference")
        require_aware_timestamp(row.get("reviewed_at"), f"document {document_id} reviewed_at")
        license_status = getattr(document, "license_status", "unknown")
        license_ref = getattr(document, "license_ref", None)
        if not isinstance(license_status, str) or license_status == "unknown":
            raise PermissionError(f"document {document_id} has unknown license status")
        if not isinstance(license_ref, str) or not license_ref.strip():
            raise PermissionError(f"document {document_id} lacks license evidence")
        if row.get("license_status") != license_status:
            raise PermissionError(f"document {document_id} license status differs from reviewed corpus metadata")
        if row.get("license_ref") != license_ref:
            raise PermissionError(f"document {document_id} license reference differs from reviewed corpus metadata")
        content_sha256 = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
        if row.get("content_sha256") != content_sha256:
            raise PermissionError(f"document {document_id} content hash differs from rights review")
        source_identity_fields = (
            "source_id", "source_version", "source_document_path",
            "source_content_sha256", "source_archive_sha256",
        )
        if getattr(document, "source_id", None) is not None:
            for field in source_identity_fields:
                expected_value = getattr(document, field, None)
                if not isinstance(expected_value, str) or not expected_value.strip():
                    raise PermissionError(f"document {document_id} lacks required {field}")
                if row.get(field) != expected_value:
                    raise PermissionError(f"document {document_id} {field} differs from rights review")
        approved_documents[document_id] = row

    missing = sorted(set(expected) - set(approved_documents))
    if missing:
        raise PermissionError(f"rights manifest omits {len(missing)} loaded document(s): {', '.join(missing[:10])}")

    canonical = json.dumps(approval, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "schema": approval["schema"],
        "approval_status": approval["approval_status"],
        "training_rights_approved": True,
        "approved_by": approval["approved_by"].strip(),
        "approval_ref": approval["approval_ref"].strip(),
        "approved_at": approval["approved_at"],
        "jurisdictions": sorted(set(item.strip() for item in jurisdictions)),
        "permitted_uses": sorted(set(uses)),
        "corpus_fingerprint": approval["corpus_fingerprint"],
        "document_approval_count": len(approved_documents),
        "approval_manifest_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        # Preserve the exact reviewer-supplied manifest for downstream checkpoint consumers.
        "approval_manifest": approval,
    }


def _build_tokenizer_corpus(
    documents, *, include_context: bool, max_bytes: int, seed: int = 17,
):
    """Build a deterministic, document-balanced sample without reusing byte spans."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("tokenizer-sample-bytes must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("tokenizer sample seed must be an integer")

    candidates = []
    for document in documents:
        if isinstance(document.text, str) and document.text:
            candidates.append(document.text.encode("utf-8"))
        if include_context:
            candidates.extend(
                item.text.encode("utf-8")
                for item in document.context
                if isinstance(item.text, str) and item.text
            )
    candidates = [item for item in candidates if item]
    if not candidates:
        raise ValueError("training partition contains no tokenizer training text")

    rng = random.Random(seed)
    rng.shuffle(candidates)
    # Each candidate is a list of still-unseen byte intervals. Removing every
    # selected interval prevents later redistribution rounds from sampling it again.
    active = [[(encoded, 0, len(encoded))] for encoded in candidates]
    remaining = max_bytes
    samples = []
    while remaining > 0 and active:
        round_start_remaining = remaining
        quota = max(1, (remaining + len(active) - 1) // len(active))
        next_active = []
        for segments in active:
            if remaining <= 0:
                break
            eligible = [
                (encoded, left, right)
                for encoded, left, right in segments
                if right > left
            ]
            if not eligible:
                continue
            # Prefer the largest remaining interval; ties are deterministic.
            encoded, left, right = max(eligible, key=lambda item: item[2] - item[1])
            take = min(quota, right - left, remaining)
            boundaries = [left]
            boundaries.extend(
                index for index in range(left + 1, right)
                if encoded[index] & 0xC0 != 0x80
            )
            boundaries.append(right)
            if take >= right - left:
                # Preserve a complete short document/segment whenever it fits.
                start, stop = left, right
            else:
                starts = [
                    value for value in boundaries[:-1]
                    if bisect_right(boundaries, value + take) > 0
                    and boundaries[bisect_right(boundaries, value + take) - 1] > value
                ]
                if not starts:
                    next_active.append(segments)
                    continue
                start = rng.choice(starts)
                end_index = bisect_right(boundaries, start + take) - 1
                stop = boundaries[end_index]
            if stop <= start:
                next_active.append(segments)
                continue
            samples.append(encoded[start:stop].decode("utf-8"))
            consumed = stop - start
            remaining -= consumed
            updated = []
            for segment, seg_left, seg_right in segments:
                if segment is not encoded or seg_right <= start or seg_left >= stop:
                    updated.append((segment, seg_left, seg_right))
                    continue
                if seg_left < start:
                    updated.append((segment, seg_left, start))
                if stop < seg_right:
                    updated.append((segment, stop, seg_right))
            if updated:
                next_active.append(updated)
        active = next_active
        if remaining == round_start_remaining:
            # No complete UTF-8 code point fits the remaining budget.
            break
    if not samples:
        raise ValueError("training partition contains no tokenizer training text")
    return samples


def _canonical_json_sha256(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _default_max_seq_len(profile: str) -> int:
    return {"smoke": 768, "adgi_12l": 512}.get(profile, 4096)


def _build_model_config(args, *, vocab_size: int) -> NativeTransformerConfig:
    """Resolve an explicit profile without allowing smoke defaults to leak into 48L."""
    if args.profile == "smoke":
        defaults = {
            "d_model": 128, "n_layers": 4, "n_heads": 4,
            "n_kv_heads": 2, "d_ff": 352, "max_seq_len": 768,
        }
        factory = NativeTransformerConfig
    elif args.profile == "adgi_12l":
        defaults = {"max_seq_len": 512}
        factory = NativeTransformerConfig.adgi_12l_profile
    elif args.profile == "adgi_48l":
        defaults = {"max_seq_len": 4096}
        factory = NativeTransformerConfig.adgi_48l_profile
    else:
        defaults = {"max_seq_len": 4096}
        factory = NativeTransformerConfig.adgi_80l_profile

    values = {"vocab_size": vocab_size, "activation_checkpointing": bool(getattr(args, "activation_checkpointing", False))}
    for arg_name, config_name in (
        ("d_model", "d_model"), ("layers", "n_layers"),
        ("heads", "n_heads"), ("kv_heads", "n_kv_heads"), ("d_ff", "d_ff"),
    ):
        supplied = getattr(args, arg_name)
        if supplied is not None:
            values[config_name] = supplied
    values["max_seq_len"] = args.max_seq_len if args.max_seq_len is not None else defaults["max_seq_len"]
    if args.profile == "smoke":
        for key in ("d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff"):
            values.setdefault(key, defaults[key])
    if args.profile in ("adgi_12l", "adgi_48l", "experimental_80l") and "n_layers" in values:
        expected_layers = {"adgi_12l": 12, "adgi_48l": 48, "experimental_80l": 80}[args.profile]
        if values["n_layers"] != expected_layers:
            raise ValueError(f"{args.profile} fixes n_layers={expected_layers}; use smoke or a dedicated experimental profile for other depths")
    if args.use_cognitive_context:
        values["max_seq_len"] += args.max_context_tokens

    config = factory(**values)
    config.validate()
    return config


def _training_identity(profile_id, model_config, tokenizer_metadata, manifest):
    tokenizer_fingerprint = _canonical_json_sha256({
        key: value for key, value in tokenizer_metadata.items()
        if key not in ("corpus", "adgi_training_identity")
    })
    return {
        "profile_id": profile_id,
        "model_config_sha256": _canonical_json_sha256(model_config.to_dict()),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "data_manifest_sha256": _canonical_json_sha256(manifest),
        "training_objective_id": "causal_next_token_cross_entropy_v1",
    }

def _validate_profile_rights_flags(profile, require_rights_approval, require_provenance):
    if profile != "smoke" and not require_rights_approval:
        raise PermissionError("non-smoke pretraining requires --require-rights-approval")
    if profile != "smoke" and not require_provenance:
        raise PermissionError("non-smoke pretraining requires --require-provenance")


def _validate_loader_corpus_binding(documents, manifest, rights_approval=None, require_provenance=False):
    """Bind the actual training loader to the corpus that passed rights preflight."""
    expected_fingerprint = corpus_fingerprint(documents)
    actual_fingerprint = manifest.get("corpus_fingerprint") if isinstance(manifest, dict) else None
    if actual_fingerprint != expected_fingerprint:
        raise ValueError(
            "corpus changed between rights/provenance preflight and training loader construction"
        )
    if rights_approval is not None:
        if rights_approval.get("corpus_fingerprint") != expected_fingerprint:
            raise PermissionError("rights approval is not bound to the training loader corpus")
    if require_provenance and manifest.get("provenance_complete") is not True:
        raise PermissionError("training loader corpus has incomplete license provenance")


def _load_round_manifest(path):
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return _validated_multi_round_metadata(json.load(handle))


def _validate_round_context(documents, round_metadata):
    if round_metadata is None:
        return
    actual_digest = round_source_corpus_fingerprint(documents)
    if actual_digest != round_metadata["source_digest"]:
        raise ValueError("loaded source corpus/evidence digest does not match round manifest source_digest")
    if {doc.source_corpus_id for doc in documents} != {round_metadata["source_corpus_id"]}:
        raise ValueError("loaded source_corpus_id values do not match round manifest source_corpus_id")
    for document in documents:
        by_channel = {}
        for item in document.context:
            by_channel.setdefault(item.channel, []).append(item)
        task_matches = []
        for item in by_channel.get("task", []):
            if item.trust != "candidate":
                continue
            try:
                payload = json.loads(item.text)
            except (TypeError, json.JSONDecodeError):
                continue
            identity = payload.get("round") if isinstance(payload, dict) else None
            if not isinstance(identity, dict):
                identity = payload if isinstance(payload, dict) else {}
            if (
                identity.get("round_id") == round_metadata["round_id"]
                and identity.get("round_index") == round_metadata["round_index"]
                and identity.get("round_objective") == round_metadata["round_objective"]
            ):
                task_matches.append(item)
        if not task_matches:
            raise ValueError(f"document {document.document_id!r} lacks exact candidate-trust MRKE task identity")
        evidence = by_channel.get("evidence", [])
        if not any(item.trust == "untrusted" and item.source_ref for item in evidence):
            raise ValueError(f"document {document.document_id!r} lacks untrusted source evidence context")
        if round_metadata["round_index"] > 1:
            matched = False
            for item in by_channel.get("memory", []):
                if item.trust != "candidate" or item.source_ref != round_metadata.get("prior_extractions_ref"):
                    continue
                try:
                    payload = json.loads(item.text)
                    if not isinstance(payload, dict) or payload.get("schema") != LEDGER_SCHEMA:
                        continue
                    entries = payload.get("entries")
                    if not isinstance(entries, list):
                        continue
                    actual_ledger = ledger_digest(entries)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if (
                    payload.get("parent_round_id") == round_metadata.get("parent_round_id")
                    and payload.get("prior_ledger_digest") == actual_ledger
                    and actual_ledger == round_metadata.get("prior_ledger_digest")
                    and payload.get("parent_checkpoint_sha256") == round_metadata.get("parent_checkpoint_sha256")
                ):
                    matched = True
                    break
            if not matched:
                raise ValueError(f"document {document.document_id!r} lacks candidate prior-ledger memory pinned to round identity")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_seq_len is None:
        args.max_seq_len = _default_max_seq_len(args.profile)
    _validate_profile_rights_flags(
        args.profile, args.require_rights_approval, args.require_provenance
    )
    if args.checkpoint_store:
        if args.resume:
            raise ValueError("--resume and --checkpoint-store cannot be used together")
        if not args.session_id:
            raise ValueError("--checkpoint-store requires --session-id")
        if args.lease_seconds <= 0:
            raise ValueError("--lease-seconds must be positive")
        store = CheckpointStore(args.checkpoint_store)
        store_head = store.get_head_metadata(args.session_id)
        lease_owner = args.lease_owner or f"native-pretrain:{os.getpid()}"
    else:
        if args.session_id or args.lease_owner:
            raise ValueError("--session-id/--lease-owner require --checkpoint-store")
        store = None
        store_head = None
        lease_owner = None

    documents = load_text_documents(args.data)
    round_metadata = _load_round_manifest(args.round_manifest)
    if args.allow_multi_round_transition and (
        round_metadata is None or round_metadata.get("round_index", 1) <= 1
    ):
        raise ValueError("--allow-multi-round-transition requires a later-round manifest")
    if round_metadata is not None and round_metadata["round_index"] > 1 and not (
        args.resume or store_head is not None
    ):
        raise ValueError("later MRKE rounds require resuming from the declared parent checkpoint")
    if round_metadata is not None and not args.use_cognitive_context:
        raise ValueError("--round-manifest requires --use-cognitive-context")
    _validate_round_context(documents, round_metadata)
    if args.require_rights_approval and not args.require_provenance:
        raise PermissionError("--require-rights-approval also requires --require-provenance")
    rights_approval = (
        _load_approved_corpus_manifest(args.approved_corpus_manifest, documents)
        if args.require_rights_approval else None
    )
    if args.approved_corpus_manifest and rights_approval is None:
        # Supplying an approval manifest is meaningful only when strict validation is enabled.
        raise ValueError("--approved-corpus-manifest requires --require-rights-approval")
    if args.require_provenance:
        missing = [
            doc.document_id for doc in documents
            if doc.license_status == "unknown" or not doc.license_ref
        ]
        if missing:
            preview = ", ".join(missing[:10])
            raise PermissionError(
                f"training corpus is missing license evidence for {len(missing)} document(s): {preview}"
            )
    train_documents, _ = split_text_documents(
        documents,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )

    resume_payload = None
    saved_metadata = None
    if store_head is not None:
        store_metadata = store_head["manifest"]["metadata"]
        saved_metadata = store_metadata.get("tokenizer_metadata")
        model_config_data = store_metadata.get("model_config")
        if not isinstance(saved_metadata, dict) or not isinstance(model_config_data, dict):
            raise ValueError("checkpoint-store head is missing tokenizer/model metadata")
        tokenizer_name = saved_metadata.get("tokenizer")
        if tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(saved_metadata)
        elif saved_metadata.get("kind") == "byte-utf8-v1":
            tokenizer = ByteTokenizer()
        else:
            raise ValueError("checkpoint-store head has unsupported tokenizer metadata")
        model_config = NativeTransformerConfig(**model_config_data)
        tokenizer_metadata = dict(saved_metadata)
    elif args.resume:
        resume_payload = torch.load(args.resume, map_location=args.device, weights_only=True)
        if not isinstance(resume_payload, dict) or resume_payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("resume checkpoint has an unsupported schema")
        saved_metadata = resume_payload.get("tokenizer_metadata") or {}
        tokenizer_name = saved_metadata.get("tokenizer")
        if tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(saved_metadata)
        elif saved_metadata.get("kind") == "byte-utf8-v1":
            tokenizer = ByteTokenizer()
        else:
            raise ValueError("resume checkpoint has unsupported tokenizer metadata")
        model_config = NativeTransformerConfig(**resume_payload["model_config"])
        tokenizer_metadata = dict(saved_metadata)
    else:
        samples = _build_tokenizer_corpus(
            train_documents,
            include_context=args.use_cognitive_context,
            max_bytes=args.tokenizer_sample_bytes,
            seed=args.seed,
        )
        tokenizer = ByteBPETokenizer.train(
            samples,
            vocab_size=args.tokenizer_vocab_size,
        )
        model_config = None
        tokenizer_metadata = None

    train_source, validation_loader, manifest = build_stateful_text_dataloaders(
        args.data,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        tokenizer=tokenizer,
        include_cognitive_context=args.use_cognitive_context,
        max_context_tokens=args.max_context_tokens if args.use_cognitive_context else 0,
        packing=args.packing,
    )
    _validate_loader_corpus_binding(
        documents, manifest, rights_approval=rights_approval,
        require_provenance=args.require_provenance,
    )
    if rights_approval is not None:
        manifest["rights_approval"] = rights_approval

    if store_head is not None or resume_payload is not None:
        if tokenizer_metadata.get("corpus") != manifest:
            raise ValueError("resume corpus/split/context manifest does not match checkpoint")
        if bool(args.activation_checkpointing) != model_config.activation_checkpointing:
            raise ValueError(
                "resume activation-checkpointing setting does not match checkpoint; "
                "pass --activation-checkpointing to resume an enabled run"
            )
        if model_config.vocab_size != tokenizer.vocab_size:
            raise ValueError("resume checkpoint model vocabulary does not match tokenizer")
        expected_seq_len = args.max_seq_len + (
            args.max_context_tokens if args.use_cognitive_context else 0
        )
        if model_config.max_seq_len != expected_seq_len:
            raise ValueError("resume sequence/context configuration does not match checkpoint")
        saved_identity = saved_metadata.get("adgi_training_identity")
        if not isinstance(saved_identity, dict):
            raise ValueError(
                "resume checkpoint is missing ADGI training identity; "
                "legacy checkpoint cannot be promoted"
            )
        expected_identity = _training_identity(
            args.profile, model_config, saved_metadata, manifest
        )
        if saved_identity != expected_identity:
            raise ValueError("resume profile/model/tokenizer/data/objective identity does not match checkpoint")
    else:
        model_config = _build_model_config(args, vocab_size=tokenizer.vocab_size)
        tokenizer_metadata = {
            **tokenizer.to_metadata(),
            "corpus": manifest,
        }
        tokenizer_metadata["adgi_training_identity"] = _training_identity(
            args.profile, model_config, tokenizer_metadata, manifest
        )

    # Seed only after corpus, provenance, tokenizer, and resume identity preflight.
    # Rejected inputs must not mutate the caller process RNG streams.
    # All corpus/license/identity preflight gates have passed. Only now mutate
    # process RNG state for deterministic model initialization and training.
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = build_model(model_config)
    base_fingerprint_manifest = build_base_fingerprint_manifest(
        model_config, model=model, tokenizer_metadata=tokenizer_metadata,
    )
    training_config = NativeTrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        seed=args.seed,
        activation_checkpointing=args.activation_checkpointing,
        diagnostic_interval_steps=args.diagnostic_interval_steps,
        max_diagnostic_records=args.max_diagnostic_records,
    )
    batch_factory = lambda provider: provider.iter_batches()

    if store is not None and store_head is not None:
        result = resume_native_training_from_store(
            store,
            args.session_id,
            model,
            owner=lease_owner,
            data_stateful=train_source,
            train_batch_factory=batch_factory,
            config=training_config,
            tokenizer_metadata=tokenizer_metadata,
            validation_batches=validation_loader,
            device=args.device,
            lease_seconds=args.lease_seconds,
            checkpoint_path=args.output,
            base_fingerprint_manifest=base_fingerprint_manifest,
            multi_round_metadata=round_metadata,
            allow_multi_round_transition=args.allow_multi_round_transition,
        )
        model = result["model"]
        store_head_report = result["checkpoint_store_head"]
    elif store is not None:
        writer = NativeCheckpointStoreWriter(
            store, args.session_id, lease_owner, lease_seconds=args.lease_seconds,
        )
        try:
            result = train_native_transformer(
                model,
                None,
                train_batch_factory=batch_factory,
                data_stateful=train_source,
                require_data_source_state=True,
                require_data_source_preflight=True,
                config=training_config,
                validation_batches=validation_loader,
                checkpoint_path=args.output,
                checkpoint_callback=writer,
                tokenizer_metadata=tokenizer_metadata,
                base_fingerprint_manifest=base_fingerprint_manifest,
                device=args.device,
                multi_round_metadata=round_metadata,
                allow_multi_round_transition=args.allow_multi_round_transition,
            )
            store_head_report = writer.head
        finally:
            writer.close()
    else:
        result = train_native_transformer(
            model,
            None,
            train_batch_factory=batch_factory,
            data_stateful=train_source,
            require_data_source_state=True,
            require_data_source_preflight=True,
            config=training_config,
            validation_batches=validation_loader,
            checkpoint_path=args.output,
            resume_from=args.resume,
            tokenizer_metadata=tokenizer_metadata,
            base_fingerprint_manifest=base_fingerprint_manifest,
            device=args.device,
            multi_round_metadata=round_metadata,
            allow_multi_round_transition=args.allow_multi_round_transition,
        )
        store_head_report = None

    report = {
        "status": (
            "training_interrupted"
            if result["stopped_at_max_steps"] else "training_completed"
        ),
        "checkpoint": args.output,
        "global_step": result["global_step"],
        "completed_epochs": result["completed_epochs"],
        "stopped_at_max_steps": result["stopped_at_max_steps"],
        "checkpoint_may_be_stale": result["checkpoint_may_be_stale"],
        "history": result["history"],
        "step_diagnostics": result.get("diagnostic_history", []),
        "corpus": manifest,
        "tokenizer": tokenizer.to_metadata(),
        "model_config": model_config.to_dict(),
        "profile_id": args.profile,
        "training_identity": tokenizer_metadata.get("adgi_training_identity"),
        "multi_round": result.get("multi_round", {"round_aware": False}),
        "run_classification": (
            "NON_CANONICAL_SMOKE_RUN" if args.profile == "smoke"
            else ("EXPERIMENTAL_SCALE_UP" if args.profile == "experimental_80l"
                  else ("RESEARCH_12L_LANGUAGE_BASELINE" if args.profile == "adgi_12l"
                        else "CANONICAL_48L_PROFILE"))
        ),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "data_source_state_restored": result.get("data_source_state_restored", False),
        "data_source_preflight_performed": result.get("data_source_preflight_performed", False),
        "warning": "Pretraining loss is not evidence of semantic understanding; use the live Chinese holdout benchmark.",
    }
    if store is not None:
        report["checkpoint_store"] = {
            "path": args.checkpoint_store,
            "session_id": args.session_id,
            "generation": store_head_report["generation"],
            "object_digest": store_head_report["object_digest"],
        }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
