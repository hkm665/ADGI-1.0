#!/usr/bin/env python3
"""Evaluate a native checkpoint on an untouched semantic-frame JSONL holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from adgi.language_provider import LanguageRequest
from adgi.native_language_provider import NativeTransformerLanguageProvider
from adgi.native_sft_data import load_semantic_sft_jsonl
from adgi.native_semantic_evaluation import assert_holdout_is_disjoint, score_semantic_frames


def _checkpoint_manifest_for_report(provider) -> dict[str, Any] | None:
    manifest = getattr(provider, "checkpoint_manifest", None)
    return dict(manifest) if isinstance(manifest, dict) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Untouched semantic-frame holdout JSONL")
    parser.add_argument("--manifest", help="Optional generator manifest; defaults to sibling manifest.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-exact-match", type=float, default=0.85)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    if not 0 < args.minimum_exact_match <= 1:
        parser.error("--minimum-exact-match must be in (0, 1]")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")

    checkpoint_path = Path(args.checkpoint)
    data_path = Path(args.data)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("tokenizer_metadata"), dict):
        raise ValueError("checkpoint is missing native SFT metadata")
    metadata = payload["tokenizer_metadata"]
    examples = load_semantic_sft_jsonl(data_path)

    manifest_path = Path(args.manifest) if args.manifest else data_path.parent / "manifest.json"
    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert_holdout_is_disjoint(examples, metadata, manifest)

    provider = NativeTransformerLanguageProvider.from_checkpoint(checkpoint_path)
    predictions = []
    errors = []
    traces = []
    for example in examples:
        try:
            response = provider.generate_intent_draft(LanguageRequest(
                request_id="semantic-holdout-" + example.example_id,
                text=example.text,
                context=example.context,
                temperature=0.0,
                max_tokens=args.max_tokens,
            ))
            predictions.append(dict(response.intent_draft))
            errors.append(None)
            traces.append({
                "id": example.example_id,
                "provider": response.provider,
                "model": response.model,
                "model_version": response.model_version,
                "finish_reason": response.finish_reason,
                "generated_token_count": response.raw_response.get("generated_token_count"),
            })
        except Exception as exc:
            predictions.append(None)
            errors.append(type(exc).__name__ + ": " + str(exc))
            traces.append({"id": example.example_id, "error_type": type(exc).__name__})

    scored = score_semantic_frames(examples, predictions, errors)
    checkpoint_digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    data_digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    report = {
        "schema_version": "adgi-native-semantic-holdout-v1",
        "evaluation_type": "untouched_semantic_frame_exact_match",
        "checkpoint_sha256": checkpoint_digest,
        "checkpoint_manifest": _checkpoint_manifest_for_report(provider),
        "dataset_sha256": data_digest,
        "dataset_label_provenance": (
            manifest.get("label_provenance", "unspecified") if manifest else "unspecified"
        ),
        "split_provenance_verified": True,
        "manifest_verified": manifest is not None,
        "holdout_group_membership_verified": manifest is not None,
        "training_initialization_mode": (
            "pretrained" if metadata.get("pretrained_checkpoint_sha256") else "random_from_scratch_or_unspecified"
        ),
        **scored,
        "minimum_exact_match": args.minimum_exact_match,
        "acceptance_passed": scored["exact_frame_accuracy"] >= args.minimum_exact_match,
        "traces": traces,
        "limitations": [
            "Exact match is strict and does not replace human review of annotation quality.",
            "Synthetic template labels are pipeline evidence only, not open-domain language understanding.",
            "A holdout pass is valid only for the recorded dataset and checkpoint digests.",
        ],
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    print(json.dumps({
        key: report[key] for key in (
            "evaluation_type", "example_count", "exact_frame_matches",
            "exact_frame_accuracy", "generation_or_parse_errors",
            "minimum_exact_match", "acceptance_passed",
            "dataset_label_provenance", "split_provenance_verified",
            "manifest_verified", "holdout_group_membership_verified",
        )
    }, ensure_ascii=False, indent=2))
    print("Detailed report:", output_path)
    return 0 if report["acceptance_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
