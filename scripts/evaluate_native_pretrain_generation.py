#!/usr/bin/env python3
"""Generate held-out continuations from a randomly initialized native pretraining run."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
from pathlib import Path

import torch

from adgi.native_data import load_text_documents, split_text_documents
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer


def _restore_tokenizer(metadata):
    if isinstance(metadata, dict) and metadata.get("kind") == ByteTokenizer.kind:
        return ByteTokenizer.from_metadata(metadata)
    return ByteBPETokenizer.from_metadata(metadata)


def _raw_bytes_from_token_ids(tokenizer, token_ids):
    raw = bytearray()
    special_token_ids = []
    for token in token_ids:
        value = int(token)
        if value < 0 or value >= tokenizer.vocab_size:
            raise ValueError("generated token ID is outside the checkpoint tokenizer vocabulary")
        if value < 4:
            special_token_ids.append(value)
        elif isinstance(tokenizer, ByteTokenizer):
            raw.append(value - 4)
        else:
            raw.extend(tokenizer._pieces[value])
    return bytes(raw), special_token_ids


def _audit_generated_bytes(tokenizer, token_ids):
    raw, special_ids = _raw_bytes_from_token_ids(tokenizer, token_ids)
    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return {
            "valid_utf8": False,
            "decoded_text": None,
            "raw_bytes_hex": raw.hex(),
            "raw_byte_count": len(raw),
            "special_token_ids": special_ids,
            "invalid_start": exc.start,
            "invalid_end": exc.end,
            "invalid_reason": exc.reason,
            "trailing_incomplete_codepoint": (
                exc.end == len(raw) and exc.reason == "unexpected end of data"
            ),
        }
    return {
        "valid_utf8": True,
        "decoded_text": decoded,
        "raw_bytes_hex": raw.hex(),
        "raw_byte_count": len(raw),
        "special_token_ids": special_ids,
        "invalid_start": None,
        "invalid_end": None,
        "invalid_reason": None,
        "trailing_incomplete_codepoint": False,
    }


def _byte_generation_metrics(raw_bytes: bytes, *, ngram_size: int = 3):
    if not raw_bytes:
        return {"unique_byte_ratio": 0.0, "repeated_byte_ngram_ratio": 0.0}
    ngrams = [
        raw_bytes[index:index + ngram_size]
        for index in range(max(0, len(raw_bytes) - ngram_size + 1))
    ]
    return {
        "unique_byte_ratio": len(set(raw_bytes)) / len(raw_bytes),
        "repeated_byte_ngram_ratio": (
            sum(count - 1 for count in Counter(ngrams).values()) / len(ngrams)
            if ngrams else 0.0
        ),
    }


def _language_bucket(text: str) -> str:
    cjk = sum(1 for char in text if "\u3400" <= char <= "\u9fff")
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if cjk == 0 and latin == 0:
        return "other"
    return "zh" if cjk >= latin else "en"


def _select_stratified_documents(documents, *, samples: int, seed: int):
    """Select equal bilingual quotas; never hide a language shortfall with the other."""
    buckets = {"zh": [], "en": []}
    for document in documents:
        language = _language_bucket(document.text)
        if language in buckets:
            buckets[language].append(document)
    rng = random.Random(seed)
    for values in buckets.values():
        values.sort(key=lambda item: item.document_id)
        rng.shuffle(values)

    zh_target = (samples + 1) // 2
    en_target = samples // 2
    selected = []
    for language, target in (("zh", zh_target), ("en", en_target)):
        selected.extend(buckets[language][:target])
    return selected



def _bilingual_sample_report(eligible_documents, selected_documents, *, samples: int):
    targets = {"zh": (samples + 1) // 2, "en": samples // 2}
    eligible_counts = {
        language: sum(
            1 for document in eligible_documents
            if _language_bucket(document.text) == language
        )
        for language in ("zh", "en")
    }
    selected_counts = {
        language: sum(
            1 for document in selected_documents
            if _language_bucket(document.text) == language
        )
        for language in ("zh", "en")
    }
    shortfalls = {
        language: max(0, targets[language] - selected_counts[language])
        for language in ("zh", "en")
    }
    minimum_review_count = 50
    review_minimum_shortfalls = {
        language: max(0, minimum_review_count - selected_counts[language])
        for language in ("zh", "en")
    }
    return {
        "target_sample_count_by_language": targets,
        "eligible_validation_document_count_by_language": eligible_counts,
        "sample_count_by_language": selected_counts,
        "sample_count_shortfall_by_language": shortfalls,
        "minimum_review_samples_per_language": minimum_review_count,
        "review_minimum_shortfall_by_language": review_minimum_shortfalls,
        "bilingual_sample_gate": (
            "READY_FOR_HUMAN_REVIEW"
            if all(value == 0 for value in review_minimum_shortfalls.values())
            else "INSUFFICIENT_BILINGUAL_SAMPLE_COUNT"
        ),
    }



def _reference_content_tokens(token_ids, eos_token_id: int):
    """Drop the terminal EOS marker; it is not readable reference content."""
    values = list(token_ids)
    if values and values[-1] == eos_token_id:
        values.pop()
    return values


def _has_minimum_reference_content(token_ids, eos_token_id: int, minimum_tokens: int) -> bool:
    if minimum_tokens <= 0:
        raise ValueError("minimum reference token count must be positive")
    return len(_reference_content_tokens(token_ids, eos_token_id)) >= minimum_tokens

def _canonical_digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_jsonl_rows(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _split_review_artifacts(rows):
    """Separate anonymous blind-review rows from sealed references and internal evidence."""
    blind_rows = []
    sealed_reference_rows = []
    internal_rows = []
    for row in rows:
        sample_id = row["sample_id"]
        blind_rows.append({
            "sample_id": sample_id,
            "language_bucket": row["language_bucket"],
            "prompt": row["prompt"],
            "continuation": row["sampled_continuation"],
        })
        sealed_reference_rows.append({
            "sample_id": sample_id,
            "reference_continuation": row["expected_continuation"],
        })
        internal_rows.append(row)
    return blind_rows, sealed_reference_rows, internal_rows


def _utf8_safe_prompt_length(tokenizer, token_ids, max_tokens: int) -> int:
    """Return the longest prefix ending on a complete UTF-8 character boundary."""
    limit = min(max_tokens, len(token_ids) - 1)
    for length in range(limit, 0, -1):
        try:
            tokenizer.decode(token_ids[:length], errors="strict")
        except UnicodeDecodeError:
            continue
        return length
    raise ValueError("no non-empty UTF-8-safe prompt prefix is available")


def _generation_metrics(token_ids, *, ngram_size: int = 3):
    values = [int(value) for value in token_ids]
    if not values:
        return {"unique_token_ratio": 0.0, "repeated_ngram_ratio": 0.0}
    ngrams = [tuple(values[i:i + ngram_size])
              for i in range(max(0, len(values) - ngram_size + 1))]
    repeated = 0
    seen = set()
    for gram in ngrams:
        if gram in seen:
            repeated += 1
        seen.add(gram)
    return {
        "unique_token_ratio": len(set(values)) / len(values),
        "repeated_ngram_ratio": repeated / len(ngrams) if ngrams else 0.0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True, help="Internal complete evidence JSONL")
    parser.add_argument("--blind-output", help="Anonymous reviewer JSONL; defaults to OUTPUT.blind.jsonl")
    parser.add_argument("--sealed-reference-output", help="Sealed reference JSONL; defaults to OUTPUT.sealed-references.jsonl")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--prompt-tokens", type=int, default=48)
    parser.add_argument("--min-reference-tokens", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--sampling-temperature", type=float, default=0.8)
    parser.add_argument("--sampling-top-k", type=int, default=50)
    parser.add_argument("--sampling-top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    if min(args.samples, args.prompt_tokens, args.max_new_tokens, args.min_reference_tokens) <= 0:
        parser.error("sample and token counts must be positive")
    if args.sampling_temperature <= 0 or args.sampling_top_k <= 0 or not 0 < args.sampling_top_p <= 1:
        parser.error("sampling temperature/top-k/top-p must be positive and top-p <= 1")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("checkpoint is missing native model configuration")
    config = NativeTransformerConfig(**payload["model_config"])
    model = build_model(config)
    restored = load_native_checkpoint(args.checkpoint, model, map_location="cpu")
    tokenizer = _restore_tokenizer(restored.get("tokenizer_metadata") or {})
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
    model.eval()

    checkpoint_digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    tokenizer_metadata = restored.get("tokenizer_metadata") or {}
    tokenizer_identity = tokenizer.to_metadata()
    tokenizer_digest = _canonical_digest(tokenizer_identity)
    tokenizer_kind = tokenizer_identity.get("kind", tokenizer_identity.get("tokenizer", "unknown"))
    corpus_manifest = tokenizer_metadata.get("corpus")
    corpus_fingerprint = _canonical_digest(corpus_manifest) if corpus_manifest is not None else None
    generation_config = {
        "max_new_tokens": args.max_new_tokens,
        "sampling_temperature": args.sampling_temperature,
        "sampling_top_k": args.sampling_top_k,
        "sampling_top_p": args.sampling_top_p,
        "seed": args.seed,
        "prompt_tokens": args.prompt_tokens,
        "min_reference_tokens": args.min_reference_tokens,
        "validation_fraction": args.validation_fraction,
    }

    documents = load_text_documents(args.data)
    _train, validation = split_text_documents(
        documents, validation_fraction=args.validation_fraction, seed=args.seed
    )
    if not validation:
        raise ValueError("held-out validation partition is empty")
    rows = []
    encoded_by_id = {
        document.document_id: tokenizer.encode(document.text, add_bos=True, add_eos=True)
        for document in validation
    }
    prompt_lengths = {}
    eligible = []
    for document in validation:
        tokens = encoded_by_id[document.document_id]
        if len(tokens) <= 1:
            continue
        prompt_length = _utf8_safe_prompt_length(
            tokenizer, tokens, args.prompt_tokens
        )
        if prompt_length < len(tokens) and _has_minimum_reference_content(
            tokens[prompt_length:], tokenizer.EOS, args.min_reference_tokens
        ):
            prompt_lengths[document.document_id] = prompt_length
            eligible.append(document)
    skipped_short = len(validation) - len(eligible)
    selected_documents = _select_stratified_documents(
        eligible, samples=args.samples, seed=args.seed
    )
    for document in selected_documents:
        tokens = encoded_by_id[document.document_id]
        prompt_length = prompt_lengths[document.document_id]
        prompt = tokens[:prompt_length]
        expected = _reference_content_tokens(tokens[prompt_length:], tokenizer.EOS)[:args.max_new_tokens]
        input_ids = torch.tensor([prompt], dtype=torch.long)
        greedy = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.EOS,
        )[0, len(prompt):].tolist()
        torch.manual_seed(args.seed + len(rows) + 1)
        sampled = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.EOS,
            temperature=args.sampling_temperature,
            top_k=args.sampling_top_k,
            top_p=args.sampling_top_p,
        )[0, len(prompt):].tolist()
        greedy_audit = _audit_generated_bytes(tokenizer, greedy)
        sampled_audit = _audit_generated_bytes(tokenizer, sampled)
        greedy_raw, _ = _raw_bytes_from_token_ids(tokenizer, greedy)
        sampled_raw, _ = _raw_bytes_from_token_ids(tokenizer, sampled)
        sample_id = hashlib.sha256(
            f"{checkpoint_digest}:{args.seed}:{document.document_id}".encode("utf-8")
        ).hexdigest()[:24]
        rows.append({
            "sample_id": sample_id,
            "document_id": document.document_id,
            "language_bucket": _language_bucket(document.text),
            "prompt": tokenizer.decode(prompt, errors="strict"),
            "expected_continuation": tokenizer.decode(expected, errors="strict"),
            "greedy_continuation": (
                greedy_audit["decoded_text"] if greedy_audit["valid_utf8"]
                else f"[INVALID_UTF8:{greedy_audit['raw_bytes_hex']}]"
            ),
            "sampled_continuation": (
                sampled_audit["decoded_text"] if sampled_audit["valid_utf8"]
                else f"[INVALID_UTF8:{sampled_audit['raw_bytes_hex']}]"
            ),
            "greedy_output_audit": greedy_audit,
            "sampled_output_audit": sampled_audit,
            "greedy_byte_metrics": _byte_generation_metrics(greedy_raw),
            "sampled_byte_metrics": _byte_generation_metrics(sampled_raw),
            "requested_prompt_token_count": args.prompt_tokens,
            "prompt_token_count": len(prompt),
            "expected_token_count": len(expected),
            "minimum_reference_token_count": args.min_reference_tokens,
            "greedy_token_count": len(greedy),
            "sampled_token_count": len(sampled),
            "greedy_metrics": _generation_metrics(greedy),
            "sampled_metrics": _generation_metrics(sampled),
            "sampling_config": {
                "temperature": args.sampling_temperature,
                "top_k": args.sampling_top_k,
                "top_p": args.sampling_top_p,
                "seed": args.seed + len(rows) + 1,
            },
            "evidence": {
                "tokenizer_kind": tokenizer_kind,
                "checkpoint_sha256": checkpoint_digest,
                "corpus_fingerprint": corpus_fingerprint,
                "tokenizer_sha256": tokenizer_digest,
                "generation_config": generation_config,
            },
        })
    if not rows:
        raise ValueError("no held-out document was long enough for generation")
    output = Path(args.output)
    blind_output = Path(args.blind_output) if args.blind_output else Path(str(output) + ".blind.jsonl")
    sealed_output = (
        Path(args.sealed_reference_output)
        if args.sealed_reference_output
        else Path(str(output) + ".sealed-references.jsonl")
    )
    for path in (output, blind_output, sealed_output):
        path.parent.mkdir(parents=True, exist_ok=True)

    blind_rows, sealed_reference_rows, internal_rows = _split_review_artifacts(rows)
    summary = {
        "record_type": "evaluation_summary",
        "requested_sample_count": args.samples,
        "eligible_validation_document_count": len(eligible),
        "skipped_short_document_count": skipped_short,
        "sample_count": len(rows),
        "sample_count_shortfall": max(0, args.samples - len(rows)),
        **_bilingual_sample_report(eligible, selected_documents, samples=args.samples),
        "mean_greedy_repeated_ngram_ratio": sum(
            row["greedy_metrics"]["repeated_ngram_ratio"] for row in rows
        ) / len(rows),
        "mean_sampled_repeated_ngram_ratio": sum(
            row["sampled_metrics"]["repeated_ngram_ratio"] for row in rows
        ) / len(rows),
        "tokenizer_kind": tokenizer_kind,
        "utf8_validity": {
            "greedy_valid_count": sum(row["greedy_output_audit"]["valid_utf8"] for row in rows),
            "greedy_invalid_count": sum(not row["greedy_output_audit"]["valid_utf8"] for row in rows),
            "sampled_valid_count": sum(row["sampled_output_audit"]["valid_utf8"] for row in rows),
            "sampled_invalid_count": sum(not row["sampled_output_audit"]["valid_utf8"] for row in rows),
        },
        "human_readability_review": "REQUIRED_NOT_AUTOMATICALLY_PASSED",
        "artifact_separation": {
            "blind_review_file": str(blind_output),
            "sealed_reference_file": str(sealed_output),
            "internal_evidence_file": str(output),
        },
        "evidence": {
            "checkpoint_sha256": checkpoint_digest,
            "corpus_fingerprint": corpus_fingerprint,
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
    _write_jsonl_rows(sealed_output, sealed_reference_rows)
    print(json.dumps({**summary, "output": str(output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
