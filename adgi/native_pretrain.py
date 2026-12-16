"""Command-line entry point for ADGI-native text pretraining."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import torch

from .native_data import (
    build_text_dataloaders,
    load_text_documents,
    round_source_corpus_fingerprint,
    split_text_documents,
)
from .native_tokenizer import ByteBPETokenizer
from .native_tokenizer_artifact import (
    load_tokenizer_artifact, save_tokenizer_artifact, tokenizer_to_artifact_metadata,
)
from .multi_round_extraction import LEDGER_SCHEMA, ledger_digest
from .native_training import _validated_multi_round_metadata
from .native_training import (
    CHECKPOINT_SCHEMA,
    NativeTrainingConfig,
    train_native_transformer,
)
from .native_transformer import ByteTokenizer, NativeTransformerConfig, build_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="UTF-8 .txt/.md files or JSONL corpus directory/file")
    parser.add_argument("--output", required=True, help="checkpoint destination")
    parser.add_argument("--resume", help="resume from an ADGI checkpoint with compatible frozen base identity")
    parser.add_argument("--tokenizer-artifact", help="load an existing immutable tokenizer artifact")
    parser.add_argument("--initialize-tokenizer-artifact", action="store_true", help="create the tokenizer artifact at --tokenizer-artifact; fails if it already exists")
    parser.add_argument("--round-manifest", help="JSON MRKE round identity manifest; required to start/resume a round-aware run")
    parser.add_argument("--allow-multi-round-transition", action="store_true",
                        help="explicitly authorize loading the exact parent-round checkpoint into the next round")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--use-cognitive-context", action="store_true")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=352)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=512)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=200000)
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


def _load_round_manifest(path):
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    return _validated_multi_round_metadata(value)


def _validate_round_context(documents, round_metadata):
    """Fail closed unless each extraction target carries matching typed context."""
    if round_metadata is None:
        return
    round_id = round_metadata["round_id"]
    objective = round_metadata["round_objective"]
    actual_source_digest = round_source_corpus_fingerprint(documents)
    if actual_source_digest != round_metadata["source_digest"]:
        raise ValueError(
            "loaded source corpus/evidence digest does not match round manifest source_digest"
        )
    actual_corpus_ids = {document.source_corpus_id for document in documents}
    if actual_corpus_ids != {round_metadata["source_corpus_id"]}:
        raise ValueError(
            "loaded source_corpus_id values do not match round manifest source_corpus_id"
        )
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
                identity.get("round_id") == round_id
                and identity.get("round_index") == round_metadata["round_index"]
                and identity.get("round_objective") == objective
            ):
                task_matches.append(item)
        if not task_matches:
            raise ValueError(
                f"document {document.document_id!r} lacks exact candidate-trust MRKE task identity"
            )
        if not any(
            item.trust == "untrusted" and item.source_ref
            for item in by_channel.get("evidence", [])
        ):
            raise ValueError(
                f"document {document.document_id!r} lacks untrusted source evidence context"
            )
        if round_metadata["round_index"] > 1:
            memory_matches = []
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
                    # Recompute from the actual entry payload. Never trust a digest
                    # string copied alongside tampered or incomplete ledger entries.
                    actual_digest = ledger_digest(entries)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if (
                    payload.get("parent_round_id") == round_metadata.get("parent_round_id")
                    and payload.get("prior_ledger_digest") == actual_digest
                    and actual_digest == round_metadata.get("prior_ledger_digest")
                    and payload.get("parent_checkpoint_sha256") == round_metadata.get("parent_checkpoint_sha256")
                ):
                    memory_matches.append(item)
            if not memory_matches:
                raise ValueError(
                    f"document {document.document_id!r} lacks candidate prior-ledger memory pinned to round identity"
                )


def _validate_parent_checkpoint_binding(round_metadata, resume_payload, checkpoint_sha256):
    """Return whether this is a valid parent->child transition; same-round resume returns False."""
    if round_metadata is None or round_metadata.get("round_index", 1) <= 1:
        raise ValueError("parent checkpoint binding is only valid for later MRKE rounds")
    round_metadata = _validated_multi_round_metadata(round_metadata)
    if not isinstance(resume_payload, dict) or resume_payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("later MRKE rounds require a valid ADGI native parent/resume checkpoint")
    training_state = resume_payload.get("training_state")
    if not isinstance(training_state, dict):
        raise ValueError("resume checkpoint is missing training_state")
    parent_metadata = training_state.get("multi_round")
    if not isinstance(parent_metadata, dict):
        raise ValueError("resume checkpoint is missing round-aware parent metadata")
    parent_metadata = _validated_multi_round_metadata(parent_metadata)
    if parent_metadata.get("round_id") == round_metadata.get("round_id"):
        # Resuming a checkpoint already in this same round is not a transition.
        if parent_metadata.get("parent_checkpoint_sha256") != round_metadata.get("parent_checkpoint_sha256"):
            raise ValueError("same-round resume parent checkpoint identity differs from round manifest")
        return False
    if parent_metadata.get("round_id") != round_metadata.get("parent_round_id"):
        raise ValueError("resume checkpoint is neither the declared parent round nor this same round")
    if parent_metadata.get("round_index") != round_metadata.get("round_index") - 1:
        raise ValueError("resume checkpoint round index is not the immediate parent round")
    if parent_metadata.get("source_corpus_id") != round_metadata.get("source_corpus_id"):
        raise ValueError("parent checkpoint source_corpus_id does not match the child round")
    expected_sha = round_metadata.get("parent_checkpoint_sha256")
    if not isinstance(expected_sha, str) or checkpoint_sha256 != expected_sha:
        raise ValueError("parent checkpoint SHA-256 does not match round manifest")
    expected_ledger = round_metadata.get("prior_ledger_digest")
    parent_output = parent_metadata.get("output_ledger_digest")
    if not isinstance(parent_output, str) or parent_output != expected_ledger:
        raise ValueError("child prior_ledger_digest does not match parent checkpoint output_ledger_digest")
    return True


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Frozen artifact mode is explicit; never silently rebuild an existing base tokenizer.
    if args.initialize_tokenizer_artifact and not args.tokenizer_artifact:
        raise ValueError("--initialize-tokenizer-artifact requires --tokenizer-artifact")
    round_metadata = _load_round_manifest(args.round_manifest)
    if round_metadata is not None and not args.use_cognitive_context:
        raise ValueError("--round-manifest requires --use-cognitive-context")
    if args.allow_multi_round_transition and (
        round_metadata is None or round_metadata.get("round_index", 1) <= 1
    ):
        raise ValueError("--allow-multi-round-transition requires a later-round manifest")
    if round_metadata is not None and round_metadata["round_index"] > 1 and not args.resume:
        raise ValueError("later MRKE rounds require --resume with the declared parent checkpoint")
    documents = load_text_documents(args.data)
    _validate_round_context(documents, round_metadata)
    train_documents, _ = split_text_documents(
        documents,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    resume_payload = None
    multi_round_transition = False
    tokenizer_artifact_report = None
    if args.resume:
        resume_bytes = Path(args.resume).read_bytes()
        resume_payload = torch.load(io.BytesIO(resume_bytes), map_location=args.device, weights_only=True)
        if round_metadata is not None and round_metadata["round_index"] > 1:
            multi_round_transition = _validate_parent_checkpoint_binding(
                round_metadata, resume_payload, hashlib.sha256(resume_bytes).hexdigest(),
            )
            if multi_round_transition and not args.allow_multi_round_transition:
                raise ValueError("cross-round resume requires explicit --allow-multi-round-transition")
            if args.allow_multi_round_transition and not multi_round_transition:
                raise ValueError("--allow-multi-round-transition was supplied for a same-round resume")
        elif args.allow_multi_round_transition:
            raise ValueError("--allow-multi-round-transition requires a child round manifest")
        if not isinstance(resume_payload, dict) or resume_payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("resume checkpoint has an unsupported schema")
        saved_metadata = resume_payload.get("tokenizer_metadata") or {}
        tokenizer_name = saved_metadata.get("tokenizer")
        if tokenizer_name == ByteBPETokenizer.tokenizer_id:
            tokenizer = ByteBPETokenizer.from_metadata(saved_metadata)
        elif saved_metadata.get("kind") == "byte-utf8-v1" or tokenizer_name == "adgi-utf8-byte-tokenizer-v1":
            tokenizer = ByteTokenizer()
        else:
            raise ValueError("resume checkpoint has unsupported tokenizer metadata")
        if args.tokenizer_artifact:
            artifact_tokenizer, tokenizer_artifact_report = load_tokenizer_artifact(args.tokenizer_artifact)
            if tokenizer_to_artifact_metadata(artifact_tokenizer) != tokenizer_to_artifact_metadata(tokenizer):
                raise ValueError("tokenizer artifact does not match resume checkpoint tokenizer")
    else:
        if args.tokenizer_artifact and Path(args.tokenizer_artifact).exists():
            tokenizer, tokenizer_artifact_report = load_tokenizer_artifact(args.tokenizer_artifact)
        else:
            if args.tokenizer_artifact and not args.initialize_tokenizer_artifact:
                raise FileNotFoundError(
                    "tokenizer artifact does not exist; pass --initialize-tokenizer-artifact only for the first frozen-base creation"
                )
            samples = _build_tokenizer_corpus(
                train_documents,
                include_context=args.use_cognitive_context,
                max_bytes=args.tokenizer_sample_bytes,
            )
            tokenizer = ByteBPETokenizer.train(
                samples,
                vocab_size=args.tokenizer_vocab_size,
            )
            if args.tokenizer_artifact:
                tokenizer_artifact_report = save_tokenizer_artifact(tokenizer, args.tokenizer_artifact)
    train_loader, validation_loader, manifest = build_text_dataloaders(
        args.data,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        tokenizer=tokenizer,
        include_cognitive_context=args.use_cognitive_context,
        max_context_tokens=args.max_context_tokens if args.use_cognitive_context else 0,
    )
    if resume_payload is not None:
        tokenizer_metadata = resume_payload.get("tokenizer_metadata") or {}
        # A new batch is allowed to have a different corpus/split digest.
        # The frozen tokenizer/architecture identity is validated in
        # train_native_transformer against the checkpoint base fingerprint.
        tokenizer_metadata = {
            **{key: value for key, value in tokenizer_metadata.items() if key != "corpus"},
            "corpus": manifest,
        }
        model_config = NativeTransformerConfig(**resume_payload["model_config"])
        if model_config.vocab_size != tokenizer.vocab_size:
            raise ValueError("resume checkpoint model vocabulary does not match tokenizer")
        if model_config.max_seq_len != args.max_seq_len + (
            args.max_context_tokens if args.use_cognitive_context else 0
        ):
            raise ValueError("resume sequence/context configuration does not match checkpoint")
    else:
        tokenizer_metadata = {
            **tokenizer_to_artifact_metadata(tokenizer),
            "corpus": manifest,
        }
        model_config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            d_ff=args.d_ff,
            max_seq_len=args.max_seq_len + (
                args.max_context_tokens if args.use_cognitive_context else 0
            ),
        )
    model = build_model(model_config)
    result = train_native_transformer(
        model,
        train_loader,
        config=NativeTrainingConfig(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            max_steps=args.max_steps,
            seed=args.seed,
        ),
        validation_batches=validation_loader,
        checkpoint_path=args.output,
        resume_from=args.resume,
        tokenizer_metadata=tokenizer_metadata,
        device=args.device,
        multi_round_metadata=round_metadata,
        allow_multi_round_transition=multi_round_transition,
    )
    report = {
        "status": "training_completed",
        "checkpoint": args.output,
        "global_step": result["global_step"],
        "history": result["history"],
        "corpus": manifest,
        "tokenizer": tokenizer_to_artifact_metadata(tokenizer),
        "tokenizer_artifact": tokenizer_artifact_report,
        "model_config": model_config.to_dict(),
        "multi_round": result["multi_round"],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "warning": "Pretraining loss is not evidence of semantic understanding; use the live Chinese holdout benchmark.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
