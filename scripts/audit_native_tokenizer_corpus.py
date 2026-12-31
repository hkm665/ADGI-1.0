"""Audit corpus coverage and the legacy tokenizer sample without training a model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

from adgi.native_data import _language_bucket, load_text_documents, split_text_documents
from adgi.native_pretrain import _build_tokenizer_corpus
from adgi.native_tokenizer import ByteBPETokenizer


def percentile(values, fraction):
    if not values:
        return 0
    ordered = sorted(values)
    return int(ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))])


def script_bucket(char):
    name = unicodedata.name(char, "")
    markers = (
        ("CJK UNIFIED IDEOGRAPH", "CJK"), ("IDEOGRAPHIC", "CJK"),
        ("LATIN", "LATIN"), ("CYRILLIC", "CYRILLIC"), ("ARABIC", "ARABIC"),
        ("HANGUL", "HANGUL"), ("HIRAGANA", "HIRAGANA"), ("KATAKANA", "KATAKANA"),
        ("HEBREW", "HEBREW"), ("THAI", "THAI"), ("GREEK", "GREEK"),
        ("DEVANAGARI", "DEVANAGARI"), ("BENGALI", "BENGALI"), ("TAMIL", "TAMIL"),
        ("TELUGU", "TELUGU"), ("ARMENIAN", "ARMENIAN"), ("GEORGIAN", "GEORGIAN"),
        ("ETHIOPIC", "ETHIOPIC"),
    )
    for marker, bucket in markers:
        if marker in name:
            return bucket
    category = unicodedata.category(char)
    if category.startswith("L"):
        return "OTHER_LETTERS"
    if category.startswith("N"):
        return "NUMBERS"
    if category.startswith("P"):
        return "PUNCTUATION"
    if category.startswith("S"):
        return "SYMBOLS"
    if category.startswith("Z") or char.isspace():
        return "WHITESPACE"
    if category.startswith("M"):
        return "COMBINING_MARKS"
    return "OTHER_OR_UNASSIGNED"


def text_stats(texts):
    scripts, script_bytes, categories = Counter(), Counter(), Counter()
    chars, languages, language_bytes = Counter(), Counter(), Counter()
    lengths = []
    whitespace_runs = 0
    codepoints = 0
    for text in texts:
        raw = text.encode("utf-8")
        lengths.append(len(raw))
        whitespace_runs += len(text.split())
        for char in text:
            codepoints += 1
            nbytes = len(char.encode("utf-8"))
            scripts[script_bucket(char)] += 1
            script_bytes[script_bucket(char)] += nbytes
            categories[unicodedata.category(char)] += 1
            chars[char] += 1
            languages[_language_bucket(char)] += 1
            language_bytes[_language_bucket(char)] += nbytes
    unique = len(chars)
    hapax = sum(1 for count in chars.values() if count == 1)
    return {
        "document_count": len(texts),
        "utf8_bytes": sum(lengths),
        "unicode_codepoints": codepoints,
        "unique_codepoints": unique,
        "hapax_codepoints": hapax,
        "hapax_share_of_unique": round(hapax / unique, 6) if unique else 0.0,
        "whitespace_delimited_runs_not_linguistic_words": whitespace_runs,
        "document_utf8_bytes": {
            "min": min(lengths, default=0), "p50": percentile(lengths, .50),
            "p90": percentile(lengths, .90), "p95": percentile(lengths, .95),
            "p99": percentile(lengths, .99), "max": max(lengths, default=0),
        },
        "script_codepoints": dict(sorted(scripts.items())),
        "script_utf8_bytes": dict(sorted(script_bytes.items())),
        "unicode_categories": dict(sorted(categories.items())),
        "coarse_character_bucket_codepoints": dict(sorted(languages.items())),
        "coarse_character_bucket_utf8_bytes": dict(sorted(language_bytes.items())),
    }


def shares(counts, total):
    return {key: round(value / total, 6) for key, value in sorted(counts.items())} if total else {}


def audit_corpus(data, *, sample_bytes, seed, validation_fraction, diagnostic_vocab_size, source_manifest_path=None):
    documents = load_text_documents(data)
    train, validation = split_text_documents(
        documents, validation_fraction=validation_fraction, seed=seed
    )
    all_texts = [item.text for item in documents]
    train_texts = [item.text for item in train]
    validation_texts = [item.text for item in validation]
    all_stats = text_stats(all_texts)
    train_stats = text_stats(train_texts)
    validation_stats = text_stats(validation_texts)

    samples = _build_tokenizer_corpus(
        train, include_context=False, max_bytes=sample_bytes, seed=seed
    )
    sample_stats = text_stats(samples)
    train_shares = shares(train_stats["coarse_character_bucket_utf8_bytes"], train_stats["utf8_bytes"])
    sample_shares = shares(sample_stats["coarse_character_bucket_utf8_bytes"], sample_stats["utf8_bytes"])
    languages = sorted(set(train_shares) | set(sample_shares))
    deviations = {
        language: round(sample_shares.get(language, 0.0) - train_shares.get(language, 0.0), 6)
        for language in languages
    }

    tokenizer = ByteBPETokenizer.train(samples, vocab_size=diagnostic_vocab_size)

    def token_metrics(texts):
        # The current encoder applies every merge over a document. Use a
        # deterministic hash-selected sample here rather than making this
        # audit perform an unbounded full-corpus tokenization pass.
        selected = sorted(
            texts,
            key=lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )[:32]
        token_count = 0
        byte_tokens = 0
        for text in selected:
            ids = tokenizer.encode(text)
            token_count += len(ids)
            byte_tokens += sum(1 for token_id in ids if 4 <= token_id < 260)
        byte_count = sum(len(text.encode("utf-8")) for text in selected)
        return {
            "documents_sampled": len(selected),
            "utf8_bytes_sampled": byte_count,
            "tokens_including_bos": token_count,
            "tokens_per_utf8_byte": round(token_count / byte_count, 6) if byte_count else 0.0,
            "base_byte_token_count": byte_tokens,
            "base_byte_token_share": round(byte_tokens / token_count, 6) if token_count else 0.0,
            "sampling": "lowest_32_sha256_of_document_text",
        }

    source_manifest = None
    if source_manifest_path:
        source_manifest = json.loads(Path(source_manifest_path).read_text(encoding="utf-8"))
    extensions = Counter(Path(item.source).suffix.lower() or "[no extension]" for item in documents)
    dialogue_marked = sum(
        1 for item in documents
        if "User:\n" in item.text and "Assistant:\n" in item.text
    )
    tokenizer_hash = hashlib.sha256(
        json.dumps(tokenizer.to_metadata(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "schema": "adgi-native-tokenizer-corpus-audit-v1",
        "status": "corpus_diagnostics_only_no_model_training",
        "split": {
            "algorithm": "native_data.split_text_documents",
            "seed": seed,
            "validation_fraction": validation_fraction,
            "train_documents": len(train),
            "validation_documents": len(validation),
        },
        "source_inventory": {
            "source_path": str(data),
            "document_count": len(documents),
            "source_extensions": dict(sorted(extensions.items())),
            "dialogue_transcript_marker_documents": dialogue_marked,
            "all": all_stats,
            "train": train_stats,
            "validation": validation_stats,
        },
        "tokenizer_sample": {
            "strategy": "native_pretrain._build_tokenizer_corpus",
            "seed": seed,
            "requested_utf8_bytes": sample_bytes,
            "sampling_mode": "full_training_partition" if sample_bytes == 0 else "byte_proportional_sample",
            "actual_utf8_bytes": sample_stats["utf8_bytes"],
            "share_of_training_bytes": round(sample_stats["utf8_bytes"] / train_stats["utf8_bytes"], 6)
            if train_stats["utf8_bytes"] else 0.0,
            "sample_count": len(samples),
            "stats": sample_stats,
            "coarse_character_bucket_byte_share_train": train_shares,
            "coarse_character_bucket_byte_share_sample": sample_shares,
            "sample_minus_train_share": deviations,
        },
        "legacy_tokenizer_diagnostic": {
            "purpose": "Historical small-vocabulary control only; not a capability baseline or recommended vocabulary size.",
            "requested_vocab_size": diagnostic_vocab_size,
            "actual_vocab_size": tokenizer.vocab_size,
            "train": token_metrics(train_texts),
            "validation": token_metrics(validation_texts),
            "tokenizer_metadata_sha256": tokenizer_hash,
        },
        "source_rights_manifest": source_manifest,
        "limitations": [
            "This describes only the supplied corpus; it does not establish production rights or model capability.",
            "The character-bucket proxy labels CJK ideographs as zh, ASCII Latin letters as en, and all other characters—including punctuation, whitespace, digits, symbols and non-CJK scripts—as other; it is not language identification.",
            "Whitespace-delimited runs are not linguistic word counts, especially for Chinese and Japanese.",
            "The legacy BPE diagnostic does not compare alternative algorithms or larger vocabulary capacities.",
            "File extensions and dialogue markers do not establish broad genre coverage.",
        ],
    }


def markdown_report(report):
    inv = report["source_inventory"]
    sample = report["tokenizer_sample"]
    legacy = report["legacy_tokenizer_diagnostic"]
    lines = [
        "# ADGI Native Tokenizer Corpus Coverage Audit",
        "",
        "Status: " + report["status"],
        "",
        "## Corpus inventory",
        "",
        "- Documents: " + str(inv["document_count"]),
        "- Train / validation documents: " + str(report["split"]["train_documents"]) + " / " + str(report["split"]["validation_documents"]),
        "- UTF-8 bytes: " + str(inv["all"]["utf8_bytes"]),
        "- Unicode codepoints: " + str(inv["all"]["unicode_codepoints"]),
        "- Unique / hapax codepoints: " + str(inv["all"]["unique_codepoints"]) + " / " + str(inv["all"]["hapax_codepoints"]),
        "- Dialogue-marker documents: " + str(inv["dialogue_transcript_marker_documents"]),
        "",
        "## Script distribution (codepoints)",
        "",
    ]
    for key, value in inv["all"]["script_codepoints"].items():
        lines.append("- " + key + ": " + str(value))
    lines += [
        "",
        "## Tokenizer sample",
        "",
        "- Sampling mode: " + sample["sampling_mode"],
        "- Requested / actual sample bytes (0 means full training partition): " + str(sample["requested_utf8_bytes"]) + " / " + str(sample["actual_utf8_bytes"]),
        "- Share of training bytes sampled: " + str(sample["share_of_training_bytes"]),
        "- Train coarse character-bucket byte share: " + json.dumps(sample["coarse_character_bucket_byte_share_train"], ensure_ascii=False),
        "- Sample coarse character-bucket byte share: " + json.dumps(sample["coarse_character_bucket_byte_share_sample"], ensure_ascii=False),
        "- Sample minus train share: " + json.dumps(sample["sample_minus_train_share"], ensure_ascii=False),
        "",
        "## Legacy BPE diagnostic (not a capability baseline)",
        "",
        "- Requested / actual vocabulary: " + str(legacy["requested_vocab_size"]) + " / " + str(legacy["actual_vocab_size"]),
        "- Train tokens per byte: " + str(legacy["train"]["tokens_per_utf8_byte"]),
        "- Validation tokens per byte: " + str(legacy["validation"]["tokens_per_utf8_byte"]),
        "- Validation base-byte-token share: " + str(legacy["validation"]["base_byte_token_share"]),
        "",
        "## Limitations",
        "",
    ]
    lines.extend("- " + item for item in report["limitations"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-markdown", required=True)
    parser.add_argument("--tokenizer-sample-bytes", type=int, required=True)
    parser.add_argument("--legacy-diagnostic-vocab-size", type=int, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--source-manifest")
    args = parser.parse_args(argv)
    if args.tokenizer_sample_bytes < 0:
        parser.error("--tokenizer-sample-bytes must be non-negative; zero means use the full training partition")
    if args.legacy_diagnostic_vocab_size < ByteBPETokenizer.BASE_VOCAB_SIZE:
        parser.error("--legacy-diagnostic-vocab-size must be at least 260")
    report = audit_corpus(
        args.data, sample_bytes=args.tokenizer_sample_bytes, seed=args.seed,
        validation_fraction=args.validation_fraction,
        diagnostic_vocab_size=args.legacy_diagnostic_vocab_size,
        source_manifest_path=args.source_manifest,
    )
    json_path, markdown_path = Path(args.output_json), Path(args.output_markdown)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "documents": report["source_inventory"]["document_count"],
        "train_documents": report["split"]["train_documents"],
        "validation_documents": report["split"]["validation_documents"],
        "actual_sample_bytes": report["tokenizer_sample"]["actual_utf8_bytes"],
        "legacy_actual_vocab_size": report["legacy_tokenizer_diagnostic"]["actual_vocab_size"],
        "output_json": str(json_path),
        "output_markdown": str(markdown_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
