"""Command-line entry point for ADGI-native text pretraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import random

import torch

from .native_data import (
    build_text_dataloaders,
    load_text_documents,
    split_text_documents,
)
from .native_tokenizer import ByteBPETokenizer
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
    parser.add_argument("--resume", help="resume from an ADGI checkpoint with identical corpus/tokenizer metadata")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--profile", choices=("smoke", "adgi_48l", "experimental_80l"), default="smoke", help="explicit model scale; smoke is non-canonical")
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--max-context-tokens", type=int, default=256)
    parser.add_argument("--use-cognitive-context", action="store_true")
    parser.add_argument("--packing", action="store_true", help="enable opt-in boundary-safe length-aware segment packing; incompatible with cognitive prefix context")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--d-ff", type=int)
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

    values = {"vocab_size": vocab_size}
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

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_seq_len is None:
        args.max_seq_len = 768 if args.profile == "smoke" else 4096
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    documents = load_text_documents(args.data)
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
    resume_payload = None
    if args.resume:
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
    else:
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
    )
    report = {
        "status": "training_completed",
        "checkpoint": args.output,
        "global_step": result["global_step"],
        "history": result["history"],
        "corpus": manifest,
        "tokenizer": tokenizer.to_metadata(),
        "model_config": model_config.to_dict(),
        "profile_id": args.profile,
        "training_identity": tokenizer_metadata.get("adgi_training_identity"),
        "run_classification": "NON_CANONICAL_SMOKE_RUN" if args.profile == "smoke" else ("EXPERIMENTAL_SCALE_UP" if args.profile == "experimental_80l" else "CANONICAL_48L_PROFILE"),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "warning": "Pretraining loss is not evidence of semantic understanding; use the live Chinese holdout benchmark.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
