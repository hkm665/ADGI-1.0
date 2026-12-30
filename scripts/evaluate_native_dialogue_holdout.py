#!/usr/bin/env python3
"""Generate blind continuations from explicit prompt/reference records without refitting a tokenizer."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import torch

from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.evaluate_native_pretrain_generation import (
    _canonical_digest,
    _generation_metrics,
    _split_review_artifacts,
    _write_jsonl_rows,
)


def _load_records(path: Path):
    records = []
    seen_ids = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = ("sample_id", "dialog_id", "prompt", "reference_continuation")
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError(f"record at {path}:{line_number} requires non-empty string fields {required}")
        if row["sample_id"] in seen_ids:
            raise ValueError(f"duplicate sample_id at {path}:{line_number}")
        seen_ids.add(row["sample_id"])
        records.append(row)
    return records


def _safe_prompt_suffix(tokenizer, prompt: str, max_prompt_tokens: int):
    if max_prompt_tokens < 2:
        raise ValueError("max_prompt_tokens must be at least 2 to preserve BOS and prompt content")
    token_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    for count in range(min(len(token_ids), max_prompt_tokens - 1), 0, -1):
        suffix = token_ids[-count:]
        try:
            tokenizer.decode(suffix, errors="strict")
        except UnicodeDecodeError:
            continue
        return [tokenizer.BOS, *suffix]
    raise ValueError("prompt has no UTF-8-safe suffix within the configured token budget")


def _select_one_record_per_dialog(records, *, tokenizer, min_reference_tokens: int, samples: int, seed: int):
    if min_reference_tokens <= 0 or samples <= 0:
        raise ValueError("minimum reference tokens and sample count must be positive")
    by_dialog = {}
    rejected_short = 0
    for row in records:
        reference_ids = tokenizer.encode(row["reference_continuation"], add_bos=False, add_eos=False)
        if len(reference_ids) < min_reference_tokens:
            rejected_short += 1
            continue
        by_dialog.setdefault(row["dialog_id"], []).append(row)
    candidates = []
    for dialog_id, rows in by_dialog.items():
        rows = sorted(rows, key=lambda item: item["sample_id"])
        # Choose one eligible turn per independent dialogue session. The choice
        # is seeded and does not prefer a longer or easier reference.
        candidates.append((dialog_id, rows))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = []
    for dialog_id, rows in candidates:
        selected.append(rows[rng.randrange(len(rows))])
        if len(selected) >= samples:
            break
    return selected, {
        "eligible_distinct_dialog_count": len(candidates),
        "eligible_turn_record_count": sum(len(rows) for _dialog_id, rows in candidates),
        "rejected_short_reference_turn_count": rejected_short,
        "selected_distinct_dialog_count": len(selected),
    }


def _without_terminal_eos(token_ids, eos_token_id: int):
    values = list(token_ids)
    if values and values[-1] == eos_token_id:
        values.pop()
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--records", required=True, help="Prompt/reference JSONL from an independently held-out source")
    parser.add_argument("--output", required=True, help="Internal evidence JSONL")
    parser.add_argument("--blind-output")
    parser.add_argument("--sealed-reference-output")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--minimum-review-samples", type=int, default=50)
    parser.add_argument("--max-prompt-tokens", type=int, default=128)
    parser.add_argument("--min-reference-tokens", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--sampling-temperature", type=float, default=0.8)
    parser.add_argument("--sampling-top-k", type=int, default=50)
    parser.add_argument("--sampling-top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if min(args.samples, args.minimum_review_samples, args.max_prompt_tokens,
           args.min_reference_tokens, args.max_new_tokens) <= 0:
        parser.error("sample and token counts must be positive")
    if args.max_prompt_tokens < 2:
        parser.error("--max-prompt-tokens must be at least 2")
    if args.sampling_temperature <= 0 or args.sampling_top_k <= 0 or not 0 < args.sampling_top_p <= 1:
        parser.error("sampling temperature/top-k/top-p must be positive and top-p <= 1")

    checkpoint = Path(args.checkpoint)
    records_path = Path(args.records)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("checkpoint is missing native model configuration")
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    restored = load_native_checkpoint(checkpoint, model, map_location="cpu")
    tokenizer_metadata = restored.get("tokenizer_metadata") or {}
    tokenizer = ByteBPETokenizer.from_metadata(tokenizer_metadata)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
    model.eval()

    checkpoint_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    tokenizer_digest = _canonical_digest(tokenizer.to_metadata())
    training_corpus = tokenizer_metadata.get("corpus") or {}
    training_corpus_fingerprint = training_corpus.get("corpus_fingerprint")
    evaluation_records_digest = hashlib.sha256(records_path.read_bytes()).hexdigest()
    generation_config = {
        "samples": args.samples,
        "minimum_review_samples": args.minimum_review_samples,
        "max_prompt_tokens": args.max_prompt_tokens,
        "min_reference_tokens": args.min_reference_tokens,
        "max_new_tokens": args.max_new_tokens,
        "sampling_temperature": args.sampling_temperature,
        "sampling_top_k": args.sampling_top_k,
        "sampling_top_p": args.sampling_top_p,
        "seed": args.seed,
    }

    records = _load_records(records_path)
    selected, selection_report = _select_one_record_per_dialog(
        records,
        tokenizer=tokenizer,
        min_reference_tokens=args.min_reference_tokens,
        samples=args.samples,
        seed=args.seed,
    )
    rows = []
    for index, record in enumerate(selected):
        prompt_ids = _safe_prompt_suffix(tokenizer, record["prompt"], args.max_prompt_tokens)
        reference_ids = tokenizer.encode(
            record["reference_continuation"], add_bos=False, add_eos=False
        )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long)
        greedy_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.EOS,
        )[0, len(prompt_ids):].tolist()
        torch.manual_seed(args.seed + index + 1)
        sampled_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.EOS,
            temperature=args.sampling_temperature,
            top_k=args.sampling_top_k,
            top_p=args.sampling_top_p,
        )[0, len(prompt_ids):].tolist()
        greedy_ids = _without_terminal_eos(greedy_ids, tokenizer.EOS)
        sampled_ids = _without_terminal_eos(sampled_ids, tokenizer.EOS)
        rows.append({
            **record,
            "prompt": tokenizer.decode(prompt_ids[1:], errors="strict"),
            "expected_continuation": tokenizer.decode(reference_ids, errors="strict"),
            "greedy_continuation": tokenizer.decode(greedy_ids),
            "sampled_continuation": tokenizer.decode(sampled_ids),
            "prompt_token_count": len(prompt_ids),
            "expected_token_count": len(reference_ids),
            "greedy_token_count": len(greedy_ids),
            "sampled_token_count": len(sampled_ids),
            "greedy_metrics": _generation_metrics(greedy_ids),
            "sampled_metrics": _generation_metrics(sampled_ids),
            "sampling_config": {
                "temperature": args.sampling_temperature,
                "top_k": args.sampling_top_k,
                "top_p": args.sampling_top_p,
                "seed": args.seed + index + 1,
            },
            "evidence": {
                "checkpoint_sha256": checkpoint_digest,
                "training_corpus_fingerprint": training_corpus_fingerprint,
                "evaluation_records_sha256": evaluation_records_digest,
                "tokenizer_sha256": tokenizer_digest,
                "generation_config": generation_config,
            },
        })

    output = Path(args.output)
    blind_output = Path(args.blind_output) if args.blind_output else Path(str(output) + ".blind.jsonl")
    sealed_output = (
        Path(args.sealed_reference_output)
        if args.sealed_reference_output
        else Path(str(output) + ".sealed-references.jsonl")
    )
    for path in (output, blind_output, sealed_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    blind_rows, sealed_rows, internal_rows = _split_review_artifacts(rows)
    ready = (
        selection_report["selected_distinct_dialog_count"] >= args.minimum_review_samples
        and len(rows) >= args.minimum_review_samples
    )
    summary = {
        "record_type": "evaluation_summary",
        "source": "CrossWOZ",
        "source_split": "official_test_only",
        "language_bucket": "zh",
        "domain": "task_oriented_cross_domain",
        "requested_sample_count": args.samples,
        "minimum_review_samples": args.minimum_review_samples,
        **selection_report,
        "sample_count": len(rows),
        "sample_gate": "READY_FOR_HUMAN_REVIEW" if ready else "INSUFFICIENT_DISTINCT_DIALOG_SAMPLES",
        "human_readability_review": "REQUIRED_NOT_AUTOMATICALLY_PASSED",
        "artifact_separation": {
            "blind_review_file": str(blind_output),
            "sealed_reference_file": str(sealed_output),
            "internal_evidence_file": str(output),
        },
        "evidence": {
            "checkpoint_sha256": checkpoint_digest,
            "training_corpus_fingerprint": training_corpus_fingerprint,
            "evaluation_records_sha256": evaluation_records_digest,
            "tokenizer_sha256": tokenizer_digest,
            "generation_config": generation_config,
        },
    }
    output.write_text(
        json.dumps(summary, ensure_ascii=False) + "\n"
        + "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in internal_rows),
        encoding="utf-8",
    )
    _write_jsonl_rows(blind_output, blind_rows)
    _write_jsonl_rows(sealed_output, sealed_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
