#!/usr/bin/env python3
"""Generate held-out continuations from a checkpoint-bound native pretraining run."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

import torch

from adgi.cognitive_context import encode_cognitive_context
from adgi.native_data import (
    CORPUS_FINGERPRINT_SCHEMA,
    TEXT_SPLIT_ALGORITHM,
    corpus_fingerprint,
    document_ids_fingerprint,
    ordered_document_ids_fingerprint,
    load_text_documents,
    split_text_documents,
)
from adgi.native_training import load_native_checkpoint
from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_tokenizer import ByteBPETokenizer

ROLE_MARKER_RE = re.compile(r"(?m)^(User|Assistant):\n")


def _tokenizer_from_metadata(metadata):
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint tokenizer metadata must be a dictionary")
    if metadata.get("tokenizer") == ByteBPETokenizer.tokenizer_id:
        return ByteBPETokenizer.from_metadata(metadata)
    if metadata.get("kind") == "byte-utf8-v1":
        return ByteTokenizer()
    raise ValueError("checkpoint has unsupported tokenizer metadata")


def _checkpoint_identity_manifest(checkpoint_path, restored, tokenizer):
    """Bind a persisted generation-evaluation artifact to its exact checkpoint/tokenizer."""
    tokenizer_metadata = restored.get("tokenizer_metadata", {})
    tokenizer_id = getattr(tokenizer, "tokenizer_id", None)
    tokenizer_fingerprint = getattr(tokenizer, "fingerprint", None)
    if tokenizer_id is None:
        tokenizer_id = "utf8-byte-v1"
    if tokenizer_fingerprint is None:
        identity = {
            "schema": "adgi-tokenizer-identity-v1",
            "tokenizer": tokenizer_id,
            "vocab_size": tokenizer.vocab_size,
        }
        canonical = json.dumps(
            identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        tokenizer_fingerprint = hashlib.sha256(canonical).hexdigest()
    checkpoint_digest = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
    training_state = restored.get("training_state", {})
    model_version = (
        training_state.get("model_version")
        if isinstance(training_state, dict) else None
    ) or checkpoint_digest[:16]
    return {
        "schema": "adgi-native-inference-manifest-v1",
        "checkpoint_sha256": checkpoint_digest,
        "model_version": model_version,
        "tokenizer": tokenizer_id,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "vocab_size": tokenizer.vocab_size,
        "prompt_contract_version": tokenizer_metadata.get(
            "prompt_contract_version", "adgi-semantic-frame-v1"
        ),
    }


def _language_bucket(text: str) -> str:
    cjk = sum(1 for char in text if "\u3400" <= char <= "\u9fff")
    latin = sum(1 for char in text if char.isascii() and char.isalpha())
    if cjk == 0 and latin == 0:
        return "other"
    return "zh" if cjk >= latin else "en"


def _utf8_safe_token_prefix(tokenizer, token_ids, max_tokens: int):
    """Use the longest token prefix that ends on a valid UTF-8 boundary."""
    upper = min(len(token_ids), max_tokens)
    for end in range(upper, 0, -1):
        prefix = token_ids[:end]
        try:
            tokenizer.decode(prefix, errors="strict")
        except UnicodeDecodeError:
            continue
        return prefix
    # An empty prefix is valid UTF-8 too. Callers decide whether it provides
    # enough usable reference text for an evaluation sample.
    return []


def _utf8_safe_prompt_prefix(tokenizer, token_ids, max_tokens: int):
    """Use the longest prompt prefix that ends on a valid UTF-8 boundary."""
    return _utf8_safe_token_prefix(tokenizer, token_ids, max_tokens)


def _heldout_generation_prefixes(
    document, tokenizer, *, prompt_tokens: int, max_new_tokens: int,
    min_expected_continuation_tokens: int,
):
    """Build a user-to-assistant test when explicit assistant-turn boundaries exist."""
    if document.assistant_turn_end_offsets:
        matches = list(ROLE_MARKER_RE.finditer(document.text))
        if (
            len(matches) < 2
            or matches[0].group(1) != "User"
            or matches[1].group(1) != "Assistant"
        ):
            return None
        answer_end = document.assistant_turn_end_offsets[0]
        assistant_marker_end = matches[1].end()
        if answer_end <= assistant_marker_end:
            return None
        prompt_text = document.text[:assistant_marker_end]
        answer_text = document.text[assistant_marker_end:answer_end]
        if not answer_text.strip():
            return None
        prompt = tokenizer.encode(prompt_text, add_bos=True, add_eos=False)
        if len(prompt) > prompt_tokens:
            return None
        continuation = tokenizer.encode(answer_text, add_bos=False, add_eos=False)
        if len(continuation) < min_expected_continuation_tokens:
            return None
        if len(continuation) < max_new_tokens:
            continuation.append(tokenizer.EOS)
        else:
            continuation = continuation[:max_new_tokens]
        return prompt, continuation

    # Legacy documents have no turn metadata; preserve their original prefix protocol.
    tokens = tokenizer.encode(document.text, add_bos=True, add_eos=True)
    prompt = _utf8_safe_prompt_prefix(tokenizer, tokens, prompt_tokens)
    continuation = _utf8_safe_token_prefix(
        tokenizer, tokens[len(prompt):], max_new_tokens
    )
    continuation = _normalize_generated_tokens(
        continuation, eos_token_id=tokenizer.EOS, max_new_tokens=max_new_tokens,
    )["token_ids"]
    if len(continuation) < min_expected_continuation_tokens:
        return None
    if not tokenizer.decode(continuation, errors="strict").strip():
        return None
    return prompt, continuation



def _generation_context_kwargs(document, tokenizer, *, max_context_tokens: int, mode: str):
    """Build the same bounded typed context prefix used by the training dataset."""
    if mode not in {"none", "all", "verified"}:
        raise ValueError("context mode must be 'none', 'all', or 'verified'")
    if isinstance(max_context_tokens, bool) or not isinstance(max_context_tokens, int) or max_context_tokens < 0:
        raise ValueError("max_context_tokens must be a non-negative integer")
    if mode == "none" or max_context_tokens == 0:
        return {}
    items = tuple(
        item for item in document.context
        if mode == "all" or item.trust == "verified"
    )
    if not items:
        return {}
    encoded = encode_cognitive_context(items, tokenizer)
    context_ids, context_types = [], []
    # Match CognitiveTokenBlockDataset: never cut a typed record at the budget.
    for record in encoded["provenance"]:
        start, end = record["token_start"], record["token_end"]
        if len(context_ids) + end - start > max_context_tokens:
            continue
        context_ids.extend(encoded["input_ids"][start:end])
        context_types.extend(encoded["type_ids"][start:end])
    if not context_ids:
        return {}
    ids = torch.tensor([context_ids], dtype=torch.long)
    types = torch.tensor([context_types], dtype=torch.long)
    return {
        "context_input_ids": ids,
        "context_type_ids": types,
        "context_attention_mask": torch.ones_like(ids),
    }



def _context_contains_expected_continuation(
    document, tokenizer, expected_token_ids, *, max_context_tokens: int,
) -> bool:
    """Reject target leakage against all context, independent of the ablation arm.

    Using the all-context superset keeps the eligible document cohort identical
    for none/verified/all comparisons, so context-mode results are paired.
    """
    context_kwargs = _generation_context_kwargs(
        document, tokenizer, max_context_tokens=max_context_tokens, mode="all",
    )
    if not context_kwargs:
        return False
    context_text = tokenizer.decode(
        context_kwargs["context_input_ids"][0].tolist(), errors="strict",
    )
    expected_text = tokenizer.decode(expected_token_ids, errors="strict")
    normalize = lambda value: " ".join(value.split()).casefold()
    target = normalize(expected_text)
    context = normalize(context_text)
    # The held-out continuation can begin with the tail of the prompt (for
    # example, a question suffix) before reaching the answer text. Requiring
    # the entire continuation to occur in context misses leakage whenever
    # that harmless prefix is absent from the stored evidence. Instead reject
    # when any substantial contiguous window from the expected continuation
    # is present in the all-context superset.
    min_overlap_chars = 24
    if len(target) < min_overlap_chars:
        return False
    return any(
        target[start:start + min_overlap_chars] in context
        for start in range(len(target) - min_overlap_chars + 1)
    )


def _generation_language_bucket(document, tokenizer, *, prompt_tokens: int, max_new_tokens: int) -> str:
    prefixes = _heldout_generation_prefixes(
        document, tokenizer, prompt_tokens=prompt_tokens,
        max_new_tokens=max_new_tokens, min_expected_continuation_tokens=1,
    )
    if prefixes is None:
        return "other"
    _prompt, continuation = prefixes
    text = tokenizer.decode(continuation, errors="replace")
    # OASST-style role markers are metadata, not evidence of the response language.
    text = text.replace("User:", " ").replace("Assistant:", " ")
    return _language_bucket(text)


def _select_stratified_documents(
    documents, *, samples: int, seed: int, language_by_document_id=None,
    min_per_language: int = 0,
):
    if isinstance(min_per_language, bool) or not isinstance(min_per_language, int):
        raise TypeError("min_per_language must be an integer")
    if min_per_language < 0:
        raise ValueError("min_per_language must be non-negative")
    if samples < 0 or 2 * min_per_language > samples:
        raise ValueError("samples must cover the requested Chinese/English minimum")
    language_by_document_id = language_by_document_id or {}
    buckets = {"zh": [], "en": [], "other": []}
    for document in documents:
        language = language_by_document_id.get(
            document.document_id, _language_bucket(document.text)
        )
        if language not in buckets:
            raise ValueError(f"unsupported held-out generation language bucket: {language!r}")
        buckets[language].append(document)
    rng = random.Random(seed)
    for values in buckets.values():
        values.sort(key=lambda item: item.document_id)
        rng.shuffle(values)
    selected = []
    # Reserve the required bilingual evaluation coverage before optional
    # "other" samples can consume slots and make a valid corpus fail the gate.
    for language in ("zh", "en"):
        for _ in range(min_per_language):
            if buckets[language] and len(selected) < samples:
                selected.append(buckets[language].pop())
    order = [key for key in ("zh", "en", "other") if buckets[key]]
    while len(selected) < samples and any(buckets[key] for key in order):
        for key in order:
            if buckets[key] and len(selected) < samples:
                selected.append(buckets[key].pop())
    return selected


def _decode_with_utf8_status(tokenizer, token_ids):
    """Decode model output and explicitly report malformed UTF-8 byte sequences."""
    try:
        return tokenizer.decode(token_ids, errors="strict"), True
    except UnicodeDecodeError:
        return tokenizer.decode(token_ids, errors="replace"), False


def _token_ids_to_utf8_bytes(tokenizer, token_ids):
    """Recover the exact generated byte stream without replacement decoding."""
    pieces = getattr(tokenizer, "_pieces", None)
    if pieces is not None:
        return b"".join(pieces[int(token)] for token in token_ids if int(token) >= 4)
    if isinstance(tokenizer, ByteTokenizer):
        return bytes(int(token) - 4 for token in token_ids if int(token) >= 4)
    raise TypeError("UTF-8 byte diagnostics require a byte-backed tokenizer")


def _utf8_diagnostic(tokenizer, token_ids, *, termination_reason: str):
    """Separate terminal codepoint truncation from malformed interior bytes."""
    raw = _token_ids_to_utf8_bytes(tokenizer, token_ids)
    try:
        raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        terminal = exc.reason == "unexpected end of data" and exc.end == len(raw)
        return {
            "valid": False,
            "byte_length": len(raw),
            "error_kind": (
                "terminal_incomplete_codepoint" if terminal
                else "malformed_interior_utf8"
            ),
            "error_reason": exc.reason,
            "error_start_byte": exc.start,
            "error_end_byte": exc.end,
            "at_output_boundary": terminal,
            "termination_reason": termination_reason,
        }
    return {
        "valid": True,
        "byte_length": len(raw),
        "error_kind": None,
        "error_reason": None,
        "error_start_byte": None,
        "error_end_byte": None,
        "at_output_boundary": False,
        "termination_reason": termination_reason,
    }


def _invalid_special_token_ids(tokenizer, token_ids):
    forbidden = {
        value for value in (
            getattr(tokenizer, "PAD", None),
            getattr(tokenizer, "BOS", None),
            getattr(tokenizer, "UNK", None),
        )
        if value is not None
    }
    return [int(token) for token in token_ids if int(token) in forbidden]




def _generation_output_gate_failures(summary):
    """Return hard machine-validity failures without scoring language quality."""
    checks = (
        ("greedy_malformed_interior_utf8_sample_count", "greedy outputs contain malformed interior UTF-8"),
        ("sampled_malformed_interior_utf8_sample_count", "sampled outputs contain malformed interior UTF-8"),
        ("greedy_terminal_incomplete_eos_sample_count", "greedy outputs ended by EOS inside a UTF-8 codepoint"),
        ("sampled_terminal_incomplete_eos_sample_count", "sampled outputs ended by EOS inside a UTF-8 codepoint"),
        ("greedy_invalid_special_token_sample_count", "greedy outputs contain forbidden special tokens"),
        ("sampled_invalid_special_token_sample_count", "sampled outputs contain forbidden special tokens"),
        ("greedy_empty_output_sample_count", "greedy outputs contain empty continuations"),
        ("sampled_empty_output_sample_count", "sampled outputs contain empty continuations"),
    )
    failures = []
    for key, message in checks:
        value = summary.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key} must be a non-negative integer")
        if value:
            failures.append(f"{message} ({value} samples)")
    return failures


def _normalize_generated_tokens(token_ids, *, eos_token_id, max_new_tokens: int):
    """Separate visible continuation tokens from EOS/padding and length stopping."""
    values = [int(value) for value in token_ids]
    eos_position = (
        values.index(eos_token_id)
        if eos_token_id is not None and eos_token_id in values else None
    )
    if eos_position is not None:
        body = values[:eos_position]
        reason = "eos"
    else:
        body = values
        reason = "max_new_tokens" if len(values) >= max_new_tokens else "other"
    return {
        "token_ids": body,
        "raw_token_count": len(values),
        "generated_token_count": len(body),
        "termination_reason": reason,
        "terminated_by_eos": eos_position is not None,
        "immediate_eos": eos_position == 0,
        "eos_position": eos_position,
    }


def _termination_summary(rows, prefix: str):
    """Summarize EOS termination separately from max-length truncation."""
    states = [row[f"{prefix}_termination"] for row in rows]
    count = len(states)
    eos_states = [state for state in states if state["terminated_by_eos"]]
    positions = {}
    for state in eos_states:
        key = str(state["eos_position"])
        positions[key] = positions.get(key, 0) + 1
    reasons = {key: sum(state["termination_reason"] == key for state in states)
               for key in ("eos", "max_new_tokens", "other")}
    return {
        "eos_termination_rate": len(eos_states) / count if count else 0.0,
        "immediate_eos_rate": sum(state["immediate_eos"] for state in states) / count if count else 0.0,
        "max_length_truncation_rate": reasons["max_new_tokens"] / count if count else 0.0,
        "mean_tokens_before_eos": (
            sum(state["generated_token_count"] for state in eos_states) / len(eos_states)
            if eos_states else None
        ),
        "eos_position_distribution": positions,
        "termination_reason_counts": reasons,
        "raw_generated_token_count": sum(state["raw_token_count"] for state in states),
        "generated_token_count_before_eos": sum(state["generated_token_count"] for state in states),
    }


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


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--min-samples-per-language", type=int, default=2)
    parser.add_argument("--min-expected-continuation-tokens", type=int, default=32)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--prompt-tokens", type=int, default=48)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--sampling-temperature", type=float, default=0.8)
    parser.add_argument("--sampling-top-k", type=int, default=50)
    parser.add_argument("--sampling-top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--context-mode", choices=("auto", "none", "all", "verified"), default="auto",
        help="auto matches checkpoint training context; other modes are evaluation interventions",
    )
    parser.add_argument(
        "--allow-invalid-outputs", action="store_true",
        help="diagnostic mode: save and return success even when generated UTF-8, "
             "special-token, or empty-output hard gates fail",
    )
    return parser



def _validate_checkpoint_corpus_manifest(
    checkpoint_corpus, documents, train_documents, validation_documents,
    *, seed, validation_fraction,
):
    if not isinstance(checkpoint_corpus, dict):
        raise ValueError("checkpoint is missing its training corpus/split manifest")
    if checkpoint_corpus.get("corpus_fingerprint_schema") != CORPUS_FINGERPRINT_SCHEMA:
        raise ValueError("checkpoint corpus fingerprint schema is missing or unsupported")
    if checkpoint_corpus.get("split_algorithm") != TEXT_SPLIT_ALGORITHM:
        raise ValueError("checkpoint train/validation split algorithm is missing or unsupported")
    actual_fingerprint = corpus_fingerprint(documents)
    if checkpoint_corpus.get("corpus_fingerprint") != actual_fingerprint:
        raise ValueError("evaluation corpus fingerprint does not match the checkpoint training corpus")
    if checkpoint_corpus.get("seed") != seed:
        raise ValueError("evaluation split seed does not match the checkpoint training split")
    stored_fraction = checkpoint_corpus.get("validation_fraction")
    if (
        isinstance(stored_fraction, bool)
        or not isinstance(stored_fraction, (int, float))
        or not math.isfinite(float(stored_fraction))
        or not math.isclose(float(stored_fraction), validation_fraction, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError("evaluation validation fraction does not match the checkpoint training split")
    if checkpoint_corpus.get("train_document_ids_sha256") != document_ids_fingerprint(train_documents):
        raise ValueError("evaluation train split membership does not match the checkpoint")
    if checkpoint_corpus.get("validation_document_ids_sha256") != document_ids_fingerprint(validation_documents):
        raise ValueError("evaluation validation split membership does not match the checkpoint")
    if checkpoint_corpus.get("train_document_order_sha256") != ordered_document_ids_fingerprint(train_documents):
        raise ValueError("evaluation training document order does not match the checkpoint")
    if checkpoint_corpus.get("validation_document_order_sha256") != ordered_document_ids_fingerprint(validation_documents):
        raise ValueError("evaluation validation document order does not match the checkpoint")
    return actual_fingerprint



def _validate_checkpoint_context_manifest(checkpoint_corpus, documents):
    """Fail closed if cognitive-context mode/budget metadata is absent or inconsistent."""
    enabled = checkpoint_corpus.get("cognitive_context_enabled")
    if not isinstance(enabled, bool):
        raise ValueError("checkpoint cognitive_context_enabled must be a boolean")
    budget = checkpoint_corpus.get("max_context_tokens")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("checkpoint max_context_tokens must be a non-negative integer")
    if enabled and budget <= 0:
        raise ValueError("context-enabled checkpoint must declare a positive context token budget")
    if not enabled and budget != 0:
        raise ValueError("context-disabled checkpoint must declare a zero context token budget")

    expected_documents = sum(bool(document.context) for document in documents)
    expected_items = sum(len(document.context) for document in documents)
    for field, expected in (
        ("context_document_count", expected_documents),
        ("context_item_count", expected_items),
    ):
        value = checkpoint_corpus.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value != expected:
            raise ValueError(f"checkpoint {field} does not match the evaluation corpus")
    expected_channels = sorted({
        item.channel for document in documents for item in document.context
    })
    if checkpoint_corpus.get("context_channels") != expected_channels:
        raise ValueError("checkpoint context_channels do not match the evaluation corpus")
    return enabled, budget


def _validate_prompt_window(prompt_tokens: int, model_max_seq_len: int) -> None:
    if prompt_tokens > model_max_seq_len:
        raise ValueError(
            f"prompt_tokens ({prompt_tokens}) exceeds checkpoint max_seq_len "
            f"({model_max_seq_len}); evaluation prompts must not be silently truncated"
        )

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if min(args.samples, args.min_samples_per_language, args.prompt_tokens, args.max_new_tokens, args.min_expected_continuation_tokens) <= 0:
        parser.error("sample and token counts must be positive")
    if 2 * args.min_samples_per_language > args.samples:
        parser.error("samples must be at least twice min-samples-per-language")
    if args.min_expected_continuation_tokens > args.max_new_tokens:
        parser.error("min-expected-continuation-tokens cannot exceed max-new-tokens")
    if not math.isfinite(args.validation_fraction) or not 0.0 < args.validation_fraction < 1.0:
        parser.error("validation-fraction must be finite and between 0 and 1")
    if (
        not math.isfinite(args.sampling_temperature)
        or args.sampling_temperature <= 0
        or args.sampling_top_k <= 0
        or not math.isfinite(args.sampling_top_p)
        or not 0 < args.sampling_top_p <= 1
    ):
        parser.error("sampling temperature/top-k/top-p must be finite and positive, with top-p <= 1")

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_config"), dict):
        raise ValueError("checkpoint is missing native model configuration")
    model_config_data = payload["model_config"]
    del payload
    config = NativeTransformerConfig(**model_config_data)
    del model_config_data
    _validate_prompt_window(args.prompt_tokens, config.max_seq_len)
    model = build_model(config)
    restored = load_native_checkpoint(args.checkpoint, model, map_location="cpu")
    tokenizer_metadata = restored.get("tokenizer_metadata")
    if not isinstance(tokenizer_metadata, dict):
        raise ValueError("checkpoint is missing tokenizer/corpus metadata")
    tokenizer = _tokenizer_from_metadata(tokenizer_metadata)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("checkpoint tokenizer/model vocabulary mismatch")
    checkpoint_manifest = _checkpoint_identity_manifest(
        args.checkpoint, restored, tokenizer
    )
    model.eval()

    documents = load_text_documents(args.data)
    train_documents, validation = split_text_documents(
        documents, validation_fraction=args.validation_fraction, seed=args.seed
    )
    corpus_manifest = tokenizer_metadata.get("corpus")
    actual_corpus_fingerprint = _validate_checkpoint_corpus_manifest(
        corpus_manifest, documents, train_documents, validation,
        seed=args.seed, validation_fraction=args.validation_fraction,
    )
    trained_with_context, max_context_tokens = _validate_checkpoint_context_manifest(
        corpus_manifest, documents,
    )
    context_mode = args.context_mode
    if context_mode == "auto":
        context_mode = "all" if trained_with_context else "none"
    if context_mode != "none" and not trained_with_context:
        raise ValueError("context interventions require a checkpoint trained with cognitive context")
    if not validation:
        raise ValueError("held-out validation partition is empty")
    rows = []
    eligible_validation = []
    context_target_leakage_document_ids = []
    for document in validation:
        prefixes = _heldout_generation_prefixes(
            document, tokenizer, prompt_tokens=args.prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            min_expected_continuation_tokens=args.min_expected_continuation_tokens,
        )
        if prefixes is None:
            continue
        _, expected = prefixes
        if _context_contains_expected_continuation(
            document, tokenizer, expected,
            max_context_tokens=max_context_tokens,
        ):
            context_target_leakage_document_ids.append(document.document_id)
            continue
        eligible_validation.append(document)
    generation_language_by_document_id = {
        document.document_id: _generation_language_bucket(
            document, tokenizer, prompt_tokens=args.prompt_tokens,
            max_new_tokens=args.max_new_tokens,
        )
        for document in eligible_validation
    }
    selected_documents = _select_stratified_documents(
        eligible_validation, samples=args.samples, seed=args.seed,
        language_by_document_id=generation_language_by_document_id,
        min_per_language=args.min_samples_per_language,
    )
    for document in selected_documents:
        prefixes = _heldout_generation_prefixes(
            document, tokenizer, prompt_tokens=args.prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            min_expected_continuation_tokens=args.min_expected_continuation_tokens,
        )
        if prefixes is None:
            continue
        prompt, expected = prefixes
        input_ids = torch.tensor([prompt], dtype=torch.long)
        context_kwargs = _generation_context_kwargs(
            document, tokenizer, max_context_tokens=max_context_tokens, mode=context_mode,
        )
        context_length = context_kwargs.get("context_input_ids", input_ids[:, :0]).shape[1]
        if len(prompt) + context_length > config.max_seq_len:
            raise ValueError("held-out prompt plus cognitive context exceeds checkpoint sequence window")
        greedy_raw = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.EOS,
            **context_kwargs,
        )[0, len(prompt):].tolist()
        torch.manual_seed(args.seed + len(rows) + 1)
        sampled_raw = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.EOS,
            temperature=args.sampling_temperature,
            top_k=args.sampling_top_k,
            top_p=args.sampling_top_p,
            **context_kwargs,
        )[0, len(prompt):].tolist()
        greedy_termination = _normalize_generated_tokens(
            greedy_raw, eos_token_id=tokenizer.EOS, max_new_tokens=args.max_new_tokens,
        )
        sampled_termination = _normalize_generated_tokens(
            sampled_raw, eos_token_id=tokenizer.EOS, max_new_tokens=args.max_new_tokens,
        )
        greedy = greedy_termination["token_ids"]
        sampled = sampled_termination["token_ids"]
        greedy_text, greedy_utf8_valid = _decode_with_utf8_status(tokenizer, greedy)
        sampled_text, sampled_utf8_valid = _decode_with_utf8_status(tokenizer, sampled)
        greedy_utf8_diagnostic = _utf8_diagnostic(
            tokenizer, greedy, termination_reason=greedy_termination["termination_reason"],
        )
        sampled_utf8_diagnostic = _utf8_diagnostic(
            tokenizer, sampled, termination_reason=sampled_termination["termination_reason"],
        )
        greedy_invalid_specials = _invalid_special_token_ids(tokenizer, greedy)
        sampled_invalid_specials = _invalid_special_token_ids(tokenizer, sampled)
        rows.append({
            "document_id": document.document_id,
            "language_bucket": generation_language_by_document_id[document.document_id],
            "prompt": tokenizer.decode(prompt),
            "expected_continuation": tokenizer.decode(expected),
            "greedy_continuation": greedy_text,
            "sampled_continuation": sampled_text,
            "greedy_utf8_valid": greedy_utf8_valid,
            "greedy_utf8_diagnostic": greedy_utf8_diagnostic,
            "sampled_utf8_valid": sampled_utf8_valid,
            "sampled_utf8_diagnostic": sampled_utf8_diagnostic,
            "greedy_invalid_special_token_ids": greedy_invalid_specials,
            "sampled_invalid_special_token_ids": sampled_invalid_specials,
            "greedy_output_valid": greedy_utf8_valid and not greedy_invalid_specials and bool(greedy_text.strip()),
            "sampled_output_valid": sampled_utf8_valid and not sampled_invalid_specials and bool(sampled_text.strip()),
            "prompt_token_count": len(prompt),
            "context_mode": context_mode,
            "context_token_count": context_length,
            "expected_token_count": len(expected),
            "greedy_token_count": len(greedy),
            "sampled_token_count": len(sampled),
            "greedy_raw_token_count": len(greedy_raw),
            "sampled_raw_token_count": len(sampled_raw),
            "greedy_raw_token_ids": greedy_raw,
            "sampled_raw_token_ids": sampled_raw,
            "greedy_termination": greedy_termination,
            "sampled_termination": sampled_termination,
            "greedy_metrics": _generation_metrics(greedy),
            "sampled_metrics": _generation_metrics(sampled),
            "sampling_config": {
                "temperature": args.sampling_temperature,
                "top_k": args.sampling_top_k,
                "top_p": args.sampling_top_p,
                "seed": args.seed + len(rows) + 1,
            },
        })
    if not rows:
        raise ValueError("no held-out document was long enough for generation")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(rows) < args.samples:
        raise RuntimeError(
            f"held-out generation produced {len(rows)} valid samples; "
            f"required {args.samples}. Excluded {len(context_target_leakage_document_ids)} "
            "documents whose conditioning context contains the held-out target. "
            "Increase clean validation data or reduce prompt length."
        )
    sample_counts = {
        language: sum(1 for row in rows if row["language_bucket"] == language)
        for language in ("zh", "en", "other")
    }
    for language in ("zh", "en"):
        if sample_counts[language] < args.min_samples_per_language:
            raise RuntimeError(
                f"held-out generation produced {sample_counts[language]} {language} samples; "
                f"required at least {args.min_samples_per_language}"
            )

    summary = {
        "record_type": "evaluation_summary",
        "checkpoint_manifest": checkpoint_manifest,
        "corpus_fingerprint": actual_corpus_fingerprint,
        "context_mode": context_mode,
        "trained_with_cognitive_context": trained_with_context,
        "split_seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "min_expected_continuation_tokens": args.min_expected_continuation_tokens,
        "sample_count": len(rows),
        "context_target_leakage_excluded_document_count": len(context_target_leakage_document_ids),
        "sample_count_by_language": sample_counts,
        "greedy_utf8_valid_fraction": sum(
            1 for row in rows if row["greedy_utf8_valid"]
        ) / len(rows),
        "sampled_utf8_valid_fraction": sum(
            1 for row in rows if row["sampled_utf8_valid"]
        ) / len(rows),
        "greedy_invalid_utf8_sample_count": sum(
            1 for row in rows if not row["greedy_utf8_valid"]
        ),
        "sampled_invalid_utf8_sample_count": sum(
            1 for row in rows if not row["sampled_utf8_valid"]
        ),
        "greedy_terminal_incomplete_utf8_sample_count": sum(
            row["greedy_utf8_diagnostic"]["error_kind"] == "terminal_incomplete_codepoint"
            for row in rows
        ),
        "sampled_terminal_incomplete_utf8_sample_count": sum(
            row["sampled_utf8_diagnostic"]["error_kind"] == "terminal_incomplete_codepoint"
            for row in rows
        ),
        "greedy_malformed_interior_utf8_sample_count": sum(
            row["greedy_utf8_diagnostic"]["error_kind"] == "malformed_interior_utf8"
            for row in rows
        ),
        "sampled_malformed_interior_utf8_sample_count": sum(
            row["sampled_utf8_diagnostic"]["error_kind"] == "malformed_interior_utf8"
            for row in rows
        ),
        "greedy_terminal_incomplete_eos_sample_count": sum(
            row["greedy_utf8_diagnostic"]["error_kind"] == "terminal_incomplete_codepoint"
            and row["greedy_termination"]["termination_reason"] == "eos"
            for row in rows
        ),
        "sampled_terminal_incomplete_eos_sample_count": sum(
            row["sampled_utf8_diagnostic"]["error_kind"] == "terminal_incomplete_codepoint"
            and row["sampled_termination"]["termination_reason"] == "eos"
            for row in rows
        ),
        "greedy_invalid_special_token_sample_count": sum(
            1 for row in rows if row["greedy_invalid_special_token_ids"]
        ),
        "sampled_invalid_special_token_sample_count": sum(
            1 for row in rows if row["sampled_invalid_special_token_ids"]
        ),
        "greedy_empty_output_sample_count": sum(
            1 for row in rows if not row["greedy_continuation"].strip()
        ),
        "sampled_empty_output_sample_count": sum(
            1 for row in rows if not row["sampled_continuation"].strip()
        ),
        "greedy_output_valid_fraction": sum(
            1 for row in rows if row["greedy_output_valid"]
        ) / len(rows),
        "sampled_output_valid_fraction": sum(
            1 for row in rows if row["sampled_output_valid"]
        ) / len(rows),
        "mean_greedy_repeated_ngram_ratio": sum(
            row["greedy_metrics"]["repeated_ngram_ratio"] for row in rows
        ) / len(rows),
        "mean_sampled_repeated_ngram_ratio": sum(
            row["sampled_metrics"]["repeated_ngram_ratio"] for row in rows
        ) / len(rows),
        "greedy_termination": _termination_summary(rows, "greedy"),
        "sampled_termination": _termination_summary(rows, "sampled"),
        "human_readability_review": "REQUIRED_NOT_AUTOMATICALLY_PASSED",
    }
    output.write_text(
        json.dumps(summary, ensure_ascii=False) + "\n"
        + "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps({**summary, "output": str(output)}, ensure_ascii=False, indent=2))
    gate_failures = _generation_output_gate_failures(summary)
    if gate_failures and not args.allow_invalid_outputs:
        raise RuntimeError(
            "generation output hard gate failed; review artifact was saved to "
            f"{output}: " + "; ".join(gate_failures)
            + ". Use --allow-invalid-outputs only for diagnostic collection."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
