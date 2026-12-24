#!/usr/bin/env python3
"""Train ADGI's native Transformer to answer from provenance-bearing evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

# Support direct execution as `python scripts/train_native_evidence_sft.py`
# without requiring an editable install of the repository package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from adgi.native_evidence_sft_data import (
    EvidenceSFTDataset,
    collate_evidence_sft,
    load_evidence_sft_jsonl,
    split_evidence_sft_examples,
)
from adgi.native_language_provider import NativeTransformerLanguageProvider
from adgi.native_training import NativeTrainingConfig, save_native_checkpoint, train_native_transformer


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="reviewed evidence-answer JSONL")
    parser.add_argument("--approval-manifest", required=True, help="human-approved manifest bound to the exact JSONL SHA-256")
    parser.add_argument("--pretrained", required=True, help="existing ADGI Native checkpoint")
    parser.add_argument("--output", required=True, help="new SFT checkpoint; must differ from input")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-seq-len", type=int, help="must not exceed pretrained checkpoint context")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size <= 0 or args.epochs <= 0:
        raise SystemExit("--batch-size and --epochs must be positive")
    data_path = Path(args.data).resolve()
    pretrained_path = Path(args.pretrained).resolve()
    output_path = Path(args.output).resolve()
    if output_path in {data_path, pretrained_path}:
        raise SystemExit("--output must not overwrite the source dataset or pretrained checkpoint")
    if args.max_seq_len is not None and args.max_seq_len < 16:
        raise SystemExit("--max-seq-len must be at least 16")
    dataset_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
    approval_path = Path(args.approval_manifest).resolve()
    try:
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError(f"cannot read SFT approval manifest: {exc}") from exc
    if not isinstance(approval, dict) or approval.get("schema") != "adgi-evidence-sft-approval-v1":
        raise PermissionError("unsupported or malformed evidence SFT approval manifest")
    for field in ("approved_by", "approval_ref", "dataset_sha256"):
        if not isinstance(approval.get(field), str) or not approval[field].strip():
            raise PermissionError(f"SFT approval manifest requires non-empty {field}")
    if approval.get("approval_status") != "approved" or approval.get("training_rights_approved") is not True:
        raise PermissionError("SFT approval manifest does not explicitly authorize model training")
    if approval["dataset_sha256"] != dataset_sha256:
        raise PermissionError("SFT approval manifest SHA-256 does not match the exact JSONL bytes")
    permitted_uses = approval.get("permitted_uses")
    if not isinstance(permitted_uses, list) or "model_training" not in permitted_uses:
        raise PermissionError("SFT approval manifest must explicitly permit model_training")
    jurisdictions = approval.get("jurisdictions")
    if not isinstance(jurisdictions, list) or not jurisdictions or any(
        not isinstance(item, str) or not item.strip() for item in jurisdictions
    ):
        raise PermissionError("SFT approval manifest requires explicit jurisdictions")
    approved_at = approval.get("approved_at")
    if not isinstance(approved_at, str) or not approved_at.strip():
        raise PermissionError("SFT approval manifest requires timezone-aware approved_at")
    from datetime import datetime
    try:
        parsed_approval_time = datetime.fromisoformat(approved_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PermissionError("SFT approval manifest approved_at must be ISO-8601") from exc
    if parsed_approval_time.tzinfo is None or parsed_approval_time.utcoffset() is None:
        raise PermissionError("SFT approval manifest approved_at must include a timezone")

    # Every JSONL row is independently checked for training authorization,
    # approved license, expert review, and independent verification below.
    examples = load_evidence_sft_jsonl(data_path)
    train_examples, validation_examples = split_evidence_sft_examples(
        examples, validation_fraction=args.validation_fraction, seed=args.seed
    )
    pretrained_sha256 = hashlib.sha256(pretrained_path.read_bytes()).hexdigest()
    base_payload = torch.load(pretrained_path, map_location=args.device, weights_only=True)
    if not isinstance(base_payload, dict) or not isinstance(base_payload.get("training_state"), dict):
        raise SystemExit("pretrained checkpoint must contain a native training_state")
    base_training_state = base_payload["training_state"]
    base_global_step = base_training_state.get("global_step")
    if isinstance(base_global_step, bool) or not isinstance(base_global_step, int) or base_global_step <= 0:
        raise SystemExit("pretrained checkpoint must have completed at least one optimizer step")
    # Loading a model for preflight may initialize modules before checkpoint
    # weights overwrite them. Preserve caller RNG so rejected inputs are pure.
    python_rng_before_model_load = random.getstate()
    torch_rng_before_model_load = torch.get_rng_state().clone()
    cuda_rng_before_model_load = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available() else []
    )
    try:
        provider = NativeTransformerLanguageProvider.from_checkpoint(
            str(pretrained_path), device=args.device
        )
    finally:
        random.setstate(python_rng_before_model_load)
        torch.set_rng_state(torch_rng_before_model_load)
        if cuda_rng_before_model_load:
            torch.cuda.set_rng_state_all(cuda_rng_before_model_load)

    model = provider.model
    tokenizer = provider.tokenizer
    max_seq_len = args.max_seq_len or model.config.max_seq_len
    if max_seq_len > model.config.max_seq_len:
        raise SystemExit("--max-seq-len cannot exceed the pretrained checkpoint context")

    train_dataset = EvidenceSFTDataset(
        train_examples, tokenizer=tokenizer, max_seq_len=max_seq_len
    )
    validation_dataset = EvidenceSFTDataset(
        validation_examples, tokenizer=tokenizer, max_seq_len=max_seq_len
    )
    # Rights, annotation, split, checkpoint, and token-length preflights have
    # all passed. RNG mutation starts only when actual training is ready.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        generator=generator, collate_fn=collate_evidence_sft,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_evidence_sft,
    )
    tokenizer_metadata = (
        tokenizer.to_metadata()
        if callable(getattr(tokenizer, "to_metadata", None))
        else {
            "tokenizer": "utf8-byte-v1",
            "kind": "byte-utf8-v1",
            "vocab_size": tokenizer.vocab_size,
            "pad": tokenizer.PAD,
            "bos": tokenizer.BOS,
            "eos": tokenizer.EOS,
            "unk": tokenizer.UNK,
        }
    )
    metadata = {
        **tokenizer_metadata,
        "objective": "native-evidence-conditioned-answer-sft-v1",
        "pretrained_checkpoint_sha256": pretrained_sha256,
        "pretrained_global_step": base_global_step,
        "dataset_sha256": dataset_sha256,
        "dataset_approval": {
            "schema": approval["schema"],
            "approved_by": approval["approved_by"],
            "approval_ref": approval["approval_ref"],
            "approved_at": approval["approved_at"],
            "jurisdictions": approval["jurisdictions"],
            "permitted_uses": approval["permitted_uses"],
        },
        "example_count": len(examples),
        "train_example_ids": [item.example_id for item in train_examples],
        "validation_example_ids": [item.example_id for item in validation_examples],
        "train_group_ids": sorted({item.group_id for item in train_examples}),
        "validation_group_ids": sorted({item.group_id for item in validation_examples}),
        "split_seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "max_seq_len": max_seq_len,
        "loss_scope": "answer-completion-only; evidence-is-context-only",
        "context_channel": "evidence",
        "review_policy": "explicit-training-authorization+approved-license+expert-review+independent-verification",
    }
    training_config = NativeTrainingConfig(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    result = train_native_transformer(
        model,
        train_loader,
        config=training_config,
        validation_batches=validation_loader,
        checkpoint_path=output_path,
        tokenizer_metadata=metadata,
        device=args.device,
    )
    # train_native_transformer intentionally avoids writing an epoch-complete
    # checkpoint when max_steps interrupts an epoch. The CLI still promises an
    # output artifact, so persist the trained weights with an explicit partial-
    # epoch marker. Resume starts at completed_epochs and restarts that epoch;
    # it must not interpret this snapshot as a completed epoch boundary.
    checkpoint_saved_by_trainer = output_path.is_file()
    if not checkpoint_saved_by_trainer:
        save_native_checkpoint(
            output_path,
            model,
            optimizer=None,
            training_state={
                "completed_epochs": result["completed_epochs"],
                "global_step": result["global_step"],
                "history": result["history"],
                "training_config": {
                    "epochs": training_config.epochs,
                    "learning_rate": training_config.learning_rate,
                    "weight_decay": training_config.weight_decay,
                    "grad_clip_norm": training_config.grad_clip_norm,
                    "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
                    "max_steps": training_config.max_steps,
                    "seed": training_config.seed,
                    "cognitive_state_mode": training_config.cognitive_state_mode,
                },
                "partial_epoch": bool(result["stopped_at_max_steps"]),
                "checkpoint_kind": "partial_inference_snapshot",
                "resume_supported": False,
                "resume_policy": "inference_only",
            },
            tokenizer_metadata=metadata,
        )
    report = {
        "status": "training_stopped_at_max_steps" if result["stopped_at_max_steps"] else "training_completed",
        "checkpoint_saved": output_path.is_file(),
        "checkpoint_saved_by_epoch_trainer": checkpoint_saved_by_trainer,
        "partial_epoch_checkpoint": bool(result["stopped_at_max_steps"]),
        "resume_supported": checkpoint_saved_by_trainer or False,
        "output_checkpoint": str(output_path),
        "dataset_sha256": dataset_sha256,
        "pretrained_checkpoint_sha256": pretrained_sha256,
        "pretrained_global_step": base_global_step,
        "example_count": len(examples),
        "train_count": len(train_examples),
        "validation_count": len(validation_examples),
        "global_step": result["global_step"],
        "history": result["history"],
        "model_config": model.config.to_dict(),
        "warning": (
            "This is a training-pipeline result, not a capability claim. "
            "Use independent held-out evidence-use evaluation before claiming improvement."
        ),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
