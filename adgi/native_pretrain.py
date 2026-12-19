"""Command-line entry point for ADGI-native text pretraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch

from .native_data import (
    build_text_dataloaders,
    load_text_documents,
    split_text_documents,
    round_source_corpus_fingerprint,
)
from .native_tokenizer import ByteBPETokenizer
from .halc import HALCTokenizer, mine_ngram_entries
from .multi_round_extraction import LEDGER_SCHEMA, ledger_digest
from .native_training import _validated_multi_round_metadata
from .native_training import (
    CHECKPOINT_SCHEMA,
    NativeTrainingConfig,
    save_native_checkpoint,
    train_native_transformer,
)
from .native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from .native_fingerprints import build_base_fingerprint_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 .txt/.md files or JSONL corpus directory/file")
    parser.add_argument("--output", required=True, help="checkpoint destination")
    parser.add_argument("--resume", help="resume from an ADGI checkpoint with identical corpus/tokenizer metadata")
    parser.add_argument("--round-manifest", help="JSON MRKE round identity manifest")
    parser.add_argument("--allow-multi-round-transition", action="store_true", help="explicitly authorize loading the exact parent-round checkpoint")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--profile", choices=("smoke", "adgi_48l", "experimental_80l"), default="smoke", help="explicit model scale; smoke is non-canonical")
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--use-cognitive-context", action="store_true")
    parser.add_argument("--packing", action="store_true", help="enable opt-in boundary-safe length-aware segment packing; incompatible with cognitive prefix context")
    parser.add_argument("--activation-checkpointing", action="store_true", help="opt in to dense SwiGLU activation checkpointing during training; increases compute and is incompatible with MoE")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--tokenizer-backend", choices=("byte_bpe", "halc"), default="byte_bpe", help="tokenizer used by Native training")
    parser.add_argument("--halc-dictionary", help="JSON file containing explicitly approved HALC dictionary entries; required for --tokenizer-backend halc")
    parser.add_argument("--halc-mine-candidates", action="store_true", help="mine an unapproved HALC candidate report from the training split only, then exit")
    parser.add_argument("--halc-candidate-output", help="new JSON report path; required with --halc-mine-candidates and never overwritten")
    parser.add_argument("--halc-min-frequency", type=int, default=3)
    parser.add_argument("--halc-max-chars", type=int, default=8)
    parser.add_argument("--halc-max-entries", type=int, default=4096)
    parser.add_argument("--halc-review-report", help="candidate report to review against this exact training split")
    parser.add_argument("--halc-review-decisions", help="JSON object mapping candidate surface to approved or rejected")
    parser.add_argument("--halc-review-output", help="new approved dictionary JSON path; never overwritten")
    parser.add_argument("--tokenizer-vocab-size", type=int, default=512)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=200000)
    parser.add_argument("--require-provenance", action="store_true", help="reject documents without explicit license status and license reference")
    parser.add_argument("--device", default="cpu")
    return parser


def _build_tokenizer_corpus(documents, *, include_context: bool, max_bytes: int):
    if max_bytes <= 0:
        raise ValueError("tokenizer-sample-bytes must be positive")
    remaining = max_bytes
    samples = []
    for document in documents:
        candidates = [document.text]
        if include_context:
            candidates.extend(item.text for item in document.context)
        for candidate in candidates:
            if remaining <= 0:
                break
            encoded = candidate.encode("utf-8")[:remaining]
            sample = encoded.decode("utf-8", errors="ignore")
            if sample:
                samples.append(sample)
                remaining -= len(encoded)
        if remaining <= 0:
            break
    if not samples:
        raise ValueError("training partition contains no tokenizer training text")
    return samples



def _load_halc_dictionary(path: str) -> HALCTokenizer:
    if not path:
        raise ValueError("--tokenizer-backend halc requires --halc-dictionary")
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and payload.get("schema") == HALCTokenizer.tokenizer_id:
        return HALCTokenizer.from_metadata(payload)
    entries = payload.get("entries") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        raise ValueError("HALC dictionary JSON must be a list of approved entries or an HALC metadata object")
    # Candidates are deliberately not auto-promoted: production vocabulary
    # entries must carry admission_status="approved".
    return HALCTokenizer(entries)


def _validate_halc_dictionary_corpus(tokenizer: HALCTokenizer, documents, *, include_context: bool = False) -> None:
    """Reject HALC entries absent from the actual training partition."""
    training_texts = []
    for document in documents:
        training_texts.append(document.text)
        if include_context:
            training_texts.extend(item.text for item in document.context)
    missing = [entry.surface for entry in tokenizer.entries
               if not any(entry.surface in text for text in training_texts)]
    if missing:
        preview = ", ".join(repr(value) for value in missing[:10])
        raise ValueError(
            f"HALC dictionary contains {len(missing)} entry/entries absent from the training partition: {preview}"
        )


def _canonical_json_sha256(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_model_config(args, *, vocab_size: int) -> NativeTransformerConfig:
    """Resolve an explicit profile without allowing smoke defaults to leak into 48L."""
    if args.profile == "smoke":
        defaults = {
            "d_model": 128, "n_layers": 4, "n_heads": 4,
            "n_kv_heads": 2, "d_ff": 352, "max_seq_len": 768,
        }
        factory = NativeTransformerConfig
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
    if args.profile in ("adgi_48l", "experimental_80l") and "n_layers" in values:
        expected_layers = 48 if args.profile == "adgi_48l" else 80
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
    if args.resume and args.halc_dictionary:
        raise ValueError(
            "--halc-dictionary cannot be combined with --resume; "
            "resume restores the frozen tokenizer from the checkpoint"
        )
    if args.max_seq_len is None:
        args.max_seq_len = 768 if args.profile == "smoke" else 4096
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    documents = load_text_documents(args.data)
    round_metadata = _load_round_manifest(args.round_manifest)
    if args.allow_multi_round_transition and (
        round_metadata is None or round_metadata.get("round_index", 1) <= 1
    ):
        raise ValueError("--allow-multi-round-transition requires a later-round manifest")
    if round_metadata is not None and round_metadata["round_index"] > 1 and not args.resume:
        raise ValueError("later MRKE rounds require --resume with the declared parent checkpoint")
    if round_metadata is not None and not args.use_cognitive_context:
        raise ValueError("--round-manifest requires --use-cognitive-context")
    _validate_round_context(documents, round_metadata)
    if args.require_provenance:
        missing = [doc.document_id for doc in documents if doc.license_status == "unknown" or not doc.license_ref]
        if missing:
            preview = ", ".join(missing[:10])
            raise PermissionError(f"training corpus is missing license evidence for {len(missing)} document(s): {preview}")
    train_documents, _ = split_text_documents(
        documents,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    if args.halc_review_report or args.halc_review_decisions or args.halc_review_output:
        if args.resume or args.halc_dictionary or args.halc_mine_candidates:
            raise ValueError("HALC review export cannot be combined with resume, training dictionary, or candidate mining")
        if not (args.halc_review_report and args.halc_review_decisions and args.halc_review_output):
            raise ValueError("HALC review export requires --halc-review-report, --halc-review-decisions and --halc-review-output")
        training_records = []
        for document in train_documents:
            record = {
                "document_id": document.document_id,
                "text_sha256": hashlib.sha256(document.text.encode("utf-8")).hexdigest(),
            }
            if args.use_cognitive_context:
                record["context"] = [
                    {
                        "channel": item.channel,
                        "text_sha256": hashlib.sha256(item.text.encode("utf-8")).hexdigest(),
                    }
                    for item in document.context
                ]
            training_records.append(record)
        with open(args.halc_review_report, "r", encoding="utf-8") as handle:
            report = json.load(handle)
        with open(args.halc_review_decisions, "r", encoding="utf-8") as handle:
            decisions = json.load(handle)
        if not isinstance(report, dict) or report.get("schema") != "adgi-halc-candidate-review-report-v1":
            raise ValueError("unsupported HALC candidate review report")
        if report.get("admission_status") != "candidate_only" or report.get("model_training_allowed") is not False:
            raise ValueError("HALC review report is not an unapproved candidate-only report")
        if report.get("source_split") != "train_only" or report.get("training_partition_sha256") != _canonical_json_sha256(training_records):
            raise ValueError("HALC review report training partition does not match this run")
        if not isinstance(decisions, dict) or not decisions:
            raise ValueError("HALC review decisions must be a non-empty surface-to-decision object")
        candidates = report.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("HALC candidate report entries are malformed")
        by_surface = {row.get("surface"): row for row in candidates if isinstance(row, dict)}
        if len(by_surface) != len(candidates):
            raise ValueError("HALC candidate report contains malformed or duplicate surfaces")
        unknown = set(decisions) - set(by_surface)
        invalid = {
            surface: value for surface, value in decisions.items()
            if not isinstance(value, str) or value not in {"approved", "rejected"}
        }
        if unknown or invalid:
            raise ValueError(f"invalid HALC review decisions; unknown={sorted(unknown)}, invalid={sorted(invalid)}")
        approved = []
        for surface, decision in decisions.items():
            row = by_surface[surface]
            if row.get("admission_status") != "candidate":
                raise ValueError(f"HALC review source is not a candidate: {surface!r}")
            if decision == "approved":
                approved.append({key: row[key] for key in ("surface", "kind", "frequency", "language", "entry_class", "variable_policy")} | {"admission_status": "approved"})
        if not approved:
            raise ValueError("HALC review produced no approved dictionary entries")
        approved_tokenizer = HALCTokenizer(approved)
        with open(args.halc_review_report, "rb") as handle:
            source_report_sha256 = hashlib.sha256(handle.read()).hexdigest()
        export = {
            "schema": "adgi-halc-reviewed-dictionary-v1",
            "source_report_sha256": source_report_sha256,
            "training_partition_sha256": report["training_partition_sha256"],
            "reviewed_candidate_count": len(decisions),
            "approved_entry_count": len(approved),
            "rejected_entry_count": sum(value == "rejected" for value in decisions.values()),
            "entries": [entry.to_dict() for entry in approved_tokenizer.entries],
        }
        with open(args.halc_review_output, "x", encoding="utf-8") as handle:
            json.dump(export, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        print(json.dumps({"status": "halc_reviewed_dictionary_created", "output": args.halc_review_output, "approved_entry_count": len(approved), "training_partition_sha256": report["training_partition_sha256"]}, ensure_ascii=False, indent=2))
        return 0
    if args.halc_mine_candidates:
        if args.resume or args.halc_dictionary:
            raise ValueError("--halc-mine-candidates cannot be combined with --resume or --halc-dictionary")
        if not args.halc_candidate_output:
            raise ValueError("--halc-mine-candidates requires --halc-candidate-output")
        if args.halc_min_frequency < 2 or args.halc_max_chars < 2 or args.halc_max_entries < 0:
            raise ValueError("HALC candidate mining requires min-frequency>=2, max-chars>=2 and max-entries>=0")
        training_records = []
        training_texts = []
        for document in train_documents:
            record = {
                "document_id": document.document_id,
                "text_sha256": hashlib.sha256(document.text.encode("utf-8")).hexdigest(),
            }
            training_texts.append(document.text)
            if args.use_cognitive_context:
                context_records = []
                for item in document.context:
                    context_records.append({
                        "channel": item.channel,
                        "text_sha256": hashlib.sha256(item.text.encode("utf-8")).hexdigest(),
                    })
                    training_texts.append(item.text)
                record["context"] = context_records
            training_records.append(record)
        candidates = mine_ngram_entries(
            training_texts,
            min_frequency=args.halc_min_frequency,
            max_chars=args.halc_max_chars,
            max_entries=args.halc_max_entries,
        )
        diagnostic_tokenizer = HALCTokenizer(candidates, allow_unreviewed=True)
        training_byte_tokens = sum(len(text.encode("utf-8")) for text in training_texts)
        training_halc_tokens = sum(
            len(diagnostic_tokenizer.encode(text, add_bos=False, add_eos=False))
            for text in training_texts
        )
        candidate_rows = []
        for entry in candidates:
            surface_bytes = len(entry.surface.encode("utf-8"))
            candidate_rows.append({
                **entry.to_dict(),
                "utf8_bytes": surface_bytes,
                "standalone_gross_token_savings_upper_bound": entry.frequency * (surface_bytes - 1),
                "embedding_rows_required_if_approved": 1,
                "review_required": True,
            })
        candidate_report = {
            "schema": "adgi-halc-candidate-review-report-v1",
            "admission_status": "candidate_only",
            "model_training_allowed": False,
            "source_split": "train_only",
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
            "training_document_count": len(training_records),
            "training_document_ids": [record["document_id"] for record in training_records],
            "training_partition_sha256": _canonical_json_sha256(training_records),
            "training_utf8_bytes": training_byte_tokens,
            "candidate_count": len(candidate_rows),
            "diagnostic_candidate_vocab_size": diagnostic_tokenizer.vocab_size,
            "diagnostic_train_byte_fallback_token_count": training_byte_tokens,
            "diagnostic_train_halc_token_count": training_halc_tokens,
            "diagnostic_train_token_reduction_fraction": (
                1.0 - training_halc_tokens / training_byte_tokens if training_byte_tokens else 0.0
            ),
            "candidate_metrics_note": (
                "Frequency is a per-document non-overlapping occurrence count. "
                "Savings are standalone upper bounds against UTF-8 byte fallback, not additive or measured DP savings; "
                "overlapping candidates compete. No candidate is approved automatically."
            ),
            "candidates": candidate_rows,
        }
        with open(args.halc_candidate_output, "x", encoding="utf-8") as handle:
            json.dump(candidate_report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        print(json.dumps({
            "status": "halc_candidate_report_created",
            "report": args.halc_candidate_output,
            "candidate_count": len(candidate_rows),
            "training_partition_sha256": candidate_report["training_partition_sha256"],
            "admission_status": "candidate_only",
            "model_training_allowed": False,
        }, ensure_ascii=False, indent=2))
        return 0
    resume_payload = None
    if args.resume:
        resume_payload = torch.load(args.resume, map_location=args.device, weights_only=True)
        if not isinstance(resume_payload, dict) or resume_payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("resume checkpoint has an unsupported schema")
        saved_metadata = resume_payload.get("tokenizer_metadata") or {}
        tokenizer_name = saved_metadata.get("tokenizer")
        if saved_metadata.get("schema") == HALCTokenizer.tokenizer_id:
            tokenizer = HALCTokenizer.from_metadata(saved_metadata)
        elif tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(saved_metadata)
        elif saved_metadata.get("kind") == "byte-utf8-v1":
            tokenizer = ByteTokenizer()
        else:
            raise ValueError("resume checkpoint has unsupported tokenizer metadata")
    else:
        if args.tokenizer_backend == "halc":
            tokenizer = _load_halc_dictionary(args.halc_dictionary)
            _validate_halc_dictionary_corpus(
                tokenizer, train_documents,
                include_context=args.use_cognitive_context,
            )
        else:
            if args.halc_dictionary:
                raise ValueError("--halc-dictionary is only valid with --tokenizer-backend halc")
            samples = _build_tokenizer_corpus(
                train_documents,
                include_context=args.use_cognitive_context,
                max_bytes=args.tokenizer_sample_bytes,
            )
            tokenizer = ByteBPETokenizer.train(
                samples,
                vocab_size=args.tokenizer_vocab_size,
            )
    train_loader, validation_loader, manifest = build_text_dataloaders(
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
    if resume_payload is not None:
        tokenizer_metadata = resume_payload.get("tokenizer_metadata") or {}
        if tokenizer_metadata.get("corpus") != manifest:
            raise ValueError("resume corpus/split/context manifest does not match checkpoint")
        model_config = NativeTransformerConfig(**resume_payload["model_config"])
        if bool(args.activation_checkpointing) != model_config.activation_checkpointing:
            raise ValueError("resume activation-checkpointing setting does not match checkpoint; pass --activation-checkpointing to resume an enabled run")
        if model_config.vocab_size != tokenizer.vocab_size:
            raise ValueError("resume checkpoint model vocabulary does not match tokenizer")
        expected_seq_len = args.max_seq_len or (768 if args.profile == "smoke" else 4096)
        expected_seq_len += args.max_context_tokens if args.use_cognitive_context else 0
        if model_config.max_seq_len != expected_seq_len:
            raise ValueError("resume sequence/context configuration does not match checkpoint")
        saved_identity = saved_metadata.get("adgi_training_identity")
        if not isinstance(saved_identity, dict):
            raise ValueError("resume checkpoint is missing ADGI training identity; legacy checkpoint cannot be promoted")
        expected_identity = _training_identity(args.profile, model_config, saved_metadata, manifest)
        if saved_identity != expected_identity:
            raise ValueError("resume profile/model/tokenizer/data/objective identity does not match checkpoint")
        tokenizer_metadata = dict(saved_metadata)
    else:
        model_config = _build_model_config(args, vocab_size=tokenizer.vocab_size)
        tokenizer_metadata = {
            **tokenizer.to_metadata(),
            "corpus": manifest,
        }
        tokenizer_metadata["adgi_training_identity"] = _training_identity(
            args.profile, model_config, tokenizer_metadata, manifest
        )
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
    )
    result = train_native_transformer(
        model,
        train_loader,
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
    stopped_at_max_steps = bool(result["stopped_at_max_steps"])
    if stopped_at_max_steps:
        # The epoch trainer intentionally does not write a resumable checkpoint
        # when max_steps interrupts an epoch. Preserve the current model weights
        # as an explicitly inference-only snapshot instead of leaving --output
        # absent or pointing at a stale checkpoint from an earlier epoch/run.
        save_native_checkpoint(
            args.output,
            result["model"],
            optimizer=None,
            training_state={
                "completed_epochs": result["completed_epochs"],
                "multi_round": result.get("multi_round", {"round_aware": False}),
                "global_step": result["global_step"],
                "history": result["history"],
                "training_config": asdict(training_config),
                "partial_epoch": True,
                "checkpoint_kind": "partial_inference_snapshot",
                "resume_supported": False,
                "resume_policy": "inference_only",
            },
            tokenizer_metadata=tokenizer_metadata,
            base_fingerprint_manifest=base_fingerprint_manifest,
        )
    report = {
        "status": "stopped_at_max_steps" if stopped_at_max_steps else "training_completed",
        "checkpoint": args.output,
        "checkpoint_written": Path(args.output).is_file(),
        "checkpoint_kind": (
            "partial_inference_snapshot" if stopped_at_max_steps
            else "resumable_training_checkpoint"
        ),
        "resume_supported": not stopped_at_max_steps,
        "completed_epochs": result["completed_epochs"],
        "global_step": result["global_step"],
        "history": result["history"],
        "corpus": manifest,
        "tokenizer": tokenizer.to_metadata(),
        "model_config": model_config.to_dict(),
        "profile_id": args.profile,
        "training_identity": tokenizer_metadata.get("adgi_training_identity"),
        "multi_round": result.get("multi_round", {"round_aware": False}),
        "run_classification": "NON_CANONICAL_SMOKE_RUN" if args.profile == "smoke" else ("EXPERIMENTAL_SCALE_UP" if args.profile == "experimental_80l" else "CANONICAL_48L_PROFILE"),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "warning": "Pretraining loss is not evidence of semantic understanding; use the live Chinese holdout benchmark.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
