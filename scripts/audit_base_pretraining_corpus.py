"""Fail-closed scale and coverage audit for an ADGI 48-layer base corpus."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from adgi.native_data import load_text_documents, split_text_documents, corpus_fingerprint
from adgi.native_pretrain import _build_tokenizer_corpus
from adgi.native_tokenizer import ByteBPETokenizer
from adgi.native_transformer import NativeTransformerConfig, build_model


@lru_cache(maxsize=8)
def _parameter_count(vocab_size: int, max_seq_len: int) -> int:
    config = NativeTransformerConfig.adgi_48l_profile(
        vocab_size=vocab_size, max_seq_len=max_seq_len
    )
    model = build_model(config)
    return sum(parameter.numel() for parameter in model.parameters())


def _language_bucket(value: str | None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip().lower().replace("_", "-")
    if value == "zh" or value.startswith("zh-"):
        return "zh"
    if value == "en" or value.startswith("en-"):
        return "en"
    return value.split("-", 1)[0]


def build_audit_report(
    data_path: str | Path,
    *,
    max_seq_len: int = 4096,
    vocab_size: int = 512,
    tokenizer_sample_bytes: int = 1_000_000,
    minimum_tokens_per_parameter: float = 20.0,
    minimum_source_count: int = 3,
    minimum_domain_count: int = 3,
    minimum_language_share: float = 0.05,
    required_languages: tuple[str, ...] = ("zh", "en"),
    seed: int = 17,
    validation_fraction: float = 0.1,
) -> dict:
    if not math.isfinite(minimum_tokens_per_parameter) or minimum_tokens_per_parameter < 0:
        raise ValueError("minimum_tokens_per_parameter must be finite and non-negative")
    if minimum_source_count < 1 or minimum_domain_count < 1:
        raise ValueError("minimum source/domain counts must be positive")
    if not math.isfinite(minimum_language_share) or not 0 <= minimum_language_share <= 1:
        raise ValueError("minimum_language_share must be in [0, 1]")
    required = tuple(sorted({_language_bucket(item) for item in required_languages if _language_bucket(item)}))
    if not required:
        raise ValueError("at least one required language must be supplied")

    documents = load_text_documents(data_path)
    train_documents, validation_documents = split_text_documents(
        documents, validation_fraction=validation_fraction, seed=seed
    )
    tokenizer_samples = _build_tokenizer_corpus(
        train_documents, include_context=False, max_bytes=tokenizer_sample_bytes
    )
    tokenizer = ByteBPETokenizer.train(tokenizer_samples, vocab_size=vocab_size)

    train_tokens_by_language: Counter[str] = Counter()
    train_tokens = 0
    for document in train_documents:
        count = max(0, len(tokenizer.encode(document.text, add_bos=True, add_eos=True)) - 1)
        train_tokens += count
        bucket = _language_bucket(document.language)
        if bucket:
            train_tokens_by_language[bucket] += count

    validation_tokens = sum(
        max(0, len(tokenizer.encode(document.text, add_bos=True, add_eos=True)) - 1)
        for document in validation_documents
    )
    parameter_count = _parameter_count(tokenizer.vocab_size, max_seq_len)
    ratio = train_tokens / parameter_count if parameter_count else 0.0
    required_token_floor = math.ceil(parameter_count * minimum_tokens_per_parameter)

    source_ids = {doc.source_id for doc in train_documents if doc.source_id}
    domains = {doc.domain.strip().lower() for doc in train_documents if doc.domain}
    missing_source_ids = sum(not doc.source_id for doc in train_documents)
    missing_languages = sum(not _language_bucket(doc.language) for doc in train_documents)
    missing_domains = sum(not doc.domain for doc in train_documents)
    language_shares = {
        language: (
            train_tokens_by_language[language] / train_tokens
            if train_tokens else 0.0
        )
        for language in required
    }

    blockers: list[str] = []
    if train_tokens < required_token_floor:
        blockers.append(
            f"training token budget {train_tokens} is below required floor "
            f"{required_token_floor} ({minimum_tokens_per_parameter:g} tokens/parameter)"
        )
    if len(source_ids) < minimum_source_count or missing_source_ids:
        blockers.append(
            f"source coverage requires at least {minimum_source_count} distinct source_id values "
            f"and no missing source_id; found {len(source_ids)} distinct and {missing_source_ids} missing"
        )
    if len(domains) < minimum_domain_count or missing_domains:
        blockers.append(
            f"domain coverage requires at least {minimum_domain_count} distinct domains "
            f"and no missing domain; found {len(domains)} distinct and {missing_domains} missing"
        )
    if missing_languages:
        blockers.append(f"{missing_languages} training documents have no language label")
    for language, share in language_shares.items():
        if share < minimum_language_share:
            blockers.append(
                f"required language {language} has {share:.4%} of training tokens; "
                f"minimum is {minimum_language_share:.4%}"
            )

    return {
        "schema": "adgi-base-pretraining-corpus-audit-v1",
        "readiness": "READY_FOR_RIGHTS_GATED_PRETRAINING" if not blockers else "BLOCKED",
        "corpus_fingerprint": corpus_fingerprint(documents),
        "profile": "adgi_48l",
        "objective": "causal_next_token_cross_entropy_v1",
        "model": {
            "layers": 48,
            "parameter_count": parameter_count,
            "vocab_size": tokenizer.vocab_size,
            "max_seq_len": max_seq_len,
        },
        "data": {
            "document_count": len(documents),
            "train_document_count": len(train_documents),
            "validation_document_count": len(validation_documents),
            "train_token_count": train_tokens,
            "validation_token_count": validation_tokens,
            "required_train_token_floor": required_token_floor,
            "train_tokens_per_parameter": ratio,
            "tokenizer_sample_bytes": tokenizer_sample_bytes,
            "tokenizer_sampling_policy": "stratified_round_robin_language_domain_source_deterministic_window_v1",
            "distinct_train_source_count": len(source_ids),
            "distinct_train_domain_count": len(domains),
            "missing_train_source_id_count": missing_source_ids,
            "missing_train_language_count": missing_languages,
            "missing_train_domain_count": missing_domains,
            "required_language_token_shares": language_shares,
        },
        "screening_policy": {
            "minimum_tokens_per_parameter": minimum_tokens_per_parameter,
            "minimum_source_count": minimum_source_count,
            "minimum_domain_count": minimum_domain_count,
            "minimum_language_share": minimum_language_share,
            "required_languages": list(required),
            "token_ratio_note": (
                "The 20-token/parameter default is a compute-scaling screening heuristic, "
                "not a universal sufficiency theorem or a substitute for held-out evaluation."
            ),
        },
        "rights_gate": (
            "NOT_EVALUATED_BY_THIS_AUDIT; native_pretrain must still validate the exact "
            "reviewer-supplied per-document rights manifest before training."
        ),
        "blockers": blockers,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=1_000_000)
    parser.add_argument("--minimum-tokens-per-parameter", type=float, default=20.0)
    parser.add_argument("--minimum-source-count", type=int, default=3)
    parser.add_argument("--minimum-domain-count", type=int, default=3)
    parser.add_argument("--minimum-language-share", type=float, default=0.05)
    parser.add_argument("--required-languages", default="zh,en")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_audit_report(
        args.data,
        max_seq_len=args.max_seq_len,
        vocab_size=args.vocab_size,
        tokenizer_sample_bytes=args.tokenizer_sample_bytes,
        minimum_tokens_per_parameter=args.minimum_tokens_per_parameter,
        minimum_source_count=args.minimum_source_count,
        minimum_domain_count=args.minimum_domain_count,
        minimum_language_share=args.minimum_language_share,
        required_languages=tuple(args.required_languages.split(",")),
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["readiness"] == "READY_FOR_RIGHTS_GATED_PRETRAINING" else 2


if __name__ == "__main__":
    raise SystemExit(main())
