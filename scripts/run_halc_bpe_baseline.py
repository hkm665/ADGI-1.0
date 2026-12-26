#!/usr/bin/env python3
"""Measure standard BPE baselines on ADGI's held-out Chinese corpus.

Tokenizers are trained on the training partition only. The holdout partition is
used only for measurement. This is a tokenizer baseline, not a model-quality
evaluation and not evidence that HALC beats BPE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Callable
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.halc import HALCTokenizer, mine_ngram_entries


def _load_corpus(path: Path, evaluation_split: str = "test") -> tuple[list[str], list[str], str, dict | None]:
    raw = path.read_bytes()
    if path.suffix.lower() == ".jsonl":
        from scripts.audit_tokenizer_corpus import audit, load_rows
        rows = load_rows(path)
        audit_report = audit(rows)
        if audit_report["duplicate_cluster_count"] or audit_report["cross_split_leakage_clusters"] or audit_report["source_family_leakage"]:
            raise ValueError("JSONL corpus must be deduplicated and source-family isolated before tokenizer training")
        training = [row["text"] for row in rows if row["split"] == "train"]
        holdout = [row["text"] for row in rows if row["split"] == evaluation_split]
        if not training or not holdout:
            raise ValueError(f"JSONL corpus must contain train and {evaluation_split} partitions")
        return training, holdout, hashlib.sha256(raw).hexdigest(), {
            "status": "audited",
            "evaluation_split": evaluation_split,
            "input_by_split": audit_report["input_by_split"],
            "deduplicated_by_split": audit_report["deduplicated_by_split"],
            "source_families_by_split": audit_report["source_families_by_split"],
            "license_values": audit_report["license_values"],
        }
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("dataset root must be a JSON object")
    training = payload.get("training")
    holdout = payload.get("holdout")
    if not isinstance(training, list) or not isinstance(holdout, list):
        raise ValueError("dataset must contain training and holdout arrays")

    def texts(rows: list[object], name: str) -> list[str]:
        result = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"{name}[{index}] must contain a string text field")
            text = row["text"]
            if not text:
                raise ValueError(f"{name}[{index}].text must not be empty")
            result.append(text)
        if not result:
            raise ValueError(f"{name} partition is empty")
        return result

    return texts(training, "training"), texts(holdout, "holdout"), hashlib.sha256(raw).hexdigest(), None


def _cjk_count(text: str) -> int:
    count = 0
    for char in text:
        code = ord(char)
        if (
            0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x2FA1F
        ):
            count += 1
    return count


def _summarize(texts: list[str], encode: Callable[[str], list[int]], decode: Callable[[list[int]], str],
               repeats: int) -> dict:
    token_lengths: list[int] = []
    total_tokens = 0
    exact_round_trip = True
    for text in texts:
        ids = encode(text)
        total_tokens += len(ids)
        token_lengths.append(len(ids))
        exact_round_trip = decode(ids) == text and exact_round_trip

    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        for text in texts:
            encode(text)
        timings.append(time.perf_counter() - start)

    utf8_bytes = sum(len(text.encode("utf-8")) for text in texts)
    unicode_chars = sum(len(text) for text in texts)
    cjk_chars = sum(_cjk_count(text) for text in texts)
    median_seconds = statistics.median(timings)
    return {
        "records": len(texts),
        "utf8_bytes": utf8_bytes,
        "unicode_characters": unicode_chars,
        "cjk_characters": cjk_chars,
        "token_count": total_tokens,
        "bytes_per_token": utf8_bytes / total_tokens if total_tokens else None,
        "tokens_per_unicode_character": total_tokens / unicode_chars if unicode_chars else None,
        "tokens_per_cjk_character": total_tokens / cjk_chars if cjk_chars else None,
        "median_encode_seconds": median_seconds,
        "records_per_second": len(texts) / median_seconds if median_seconds else None,
        "exact_round_trip": exact_round_trip,
        "token_length_p50": statistics.median(token_lengths),
        "token_length_p95": sorted(token_lengths)[max(0, int(0.95 * (len(token_lengths) - 1)))],
    }




def _train_character_fallback(train_texts: list[str], test_texts: list[str], repeats: int) -> dict:
    """Unicode-codepoint baseline; unseen codepoints use the fixed UTF-8 byte IDs."""
    vocabulary = sorted({char for text in train_texts for char in text})
    char_to_id = {char: 256 + index for index, char in enumerate(vocabulary)}
    id_to_char = {value: key for key, value in char_to_id.items()}

    def encode(text: str) -> list[int]:
        output: list[int] = []
        for char in text:
            if char in char_to_id:
                output.append(char_to_id[char])
            else:
                output.extend(char.encode("utf-8"))
        return output

    def decode(ids: list[int]) -> str:
        output: list[str] = []
        pending = bytearray()
        for token_id in ids:
            if 0 <= token_id < 256:
                pending.append(token_id)
                continue
            if pending:
                output.append(bytes(pending).decode("utf-8", errors="strict"))
                pending.clear()
            if token_id not in id_to_char:
                raise ValueError(f"unknown character token id: {token_id}")
            output.append(id_to_char[token_id])
        if pending:
            output.append(bytes(pending).decode("utf-8", errors="strict"))
        return "".join(output)

    result = _summarize(test_texts, encode, decode, repeats)
    result.update({
        "backend": "Unicode codepoint vocabulary + fixed UTF-8 byte fallback",
        "requested_vocab_size": None,
        "actual_vocab_size": 256 + len(vocabulary),
        "target_vocab_reached": None,
        "character_types": len(vocabulary),
        "train_seconds": 0.0,
    })
    return result


def _train_halc(train_texts: list[str], test_texts: list[str], vocab_size: int,
                repeats: int) -> dict:
    start = time.perf_counter()
    entries = mine_ngram_entries(
        train_texts,
        min_frequency=2,
        max_chars=8,
        max_entries=max(0, vocab_size - 260),
    )
    tokenizer = HALCTokenizer(entries, allow_unreviewed=True)
    train_seconds = time.perf_counter() - start
    result = _summarize(
        test_texts,
        lambda text: tokenizer.encode(text, add_bos=False, add_eos=False),
        tokenizer.decode,
        repeats,
    )
    metadata_bytes = len(json.dumps(
        tokenizer.to_metadata(), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8"))
    result.update({
        "backend": "HALC non-overlapping n-gram dictionary + byte fallback",
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.vocab_size,
        "target_vocab_reached": tokenizer.vocab_size == vocab_size,
        "dictionary_entries": len(tokenizer.entries),
        "dictionary_metadata_bytes": metadata_bytes,
        "dictionary_sha256": tokenizer.dictionary_sha256,
        "train_seconds": train_seconds,
    })
    return result


def _train_adgi_byte_bpe(train_texts: list[str], test_texts: list[str], vocab_size: int,
                         repeats: int) -> dict:
    start = time.perf_counter()
    tokenizer = ByteBPETokenizer.train(train_texts, vocab_size=vocab_size, min_frequency=2)
    train_seconds = time.perf_counter() - start
    result = _summarize(
        test_texts,
        lambda text: tokenizer.encode(text, add_bos=False, add_eos=False),
        tokenizer.decode,
        repeats,
    )
    result.update({
        "backend": "ADGI native ByteBPETokenizer",
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.vocab_size,
        "target_vocab_reached": tokenizer.vocab_size == vocab_size,
        "train_seconds": train_seconds,
    })
    return result


def _train_tokenizers_bpe(train_texts: list[str], test_texts: list[str], vocab_size: int,
                          repeats: int) -> dict:
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise RuntimeError("install tokenizers<1.0 to run the standard Rust ByteLevel BPE baseline") from exc

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["[UNK]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    start = time.perf_counter()
    tokenizer.train_from_iterator(iter(train_texts), trainer=trainer, length=len(train_texts))
    train_seconds = time.perf_counter() - start

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=True)

    result = _summarize(test_texts, encode, decode, repeats)
    result.update({
        "backend": "Hugging Face tokenizers ByteLevel BPE (Rust)",
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
        "target_vocab_reached": tokenizer.get_vocab_size(with_added_tokens=True) == vocab_size,
        "train_seconds": train_seconds,
    })
    return result


def _train_sentencepiece_bpe(train_texts: list[str], test_texts: list[str], vocab_size: int,
                             repeats: int) -> dict:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("install sentencepiece to run the SentencePiece BPE cross-check") from exc

    with tempfile.TemporaryDirectory(prefix="adgi-halc-bpe-") as directory:
        prefix = str(Path(directory) / "spm-bpe")
        start = time.perf_counter()
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(train_texts),
            model_prefix=prefix,
            model_type="bpe",
            vocab_size=vocab_size,
            character_coverage=1.0,
            byte_fallback=True,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            add_dummy_prefix=False,
            hard_vocab_limit=False,
            pad_id=-1,
            bos_id=-1,
            eos_id=-1,
            unk_id=0,
            unk_piece="[UNK]",
            minloglevel=2,
        )
        train_seconds = time.perf_counter() - start
        processor = spm.SentencePieceProcessor(model_file=prefix + ".model")

        def encode(text: str) -> list[int]:
            return processor.encode(text, out_type=int)

        def decode(ids: list[int]) -> str:
            return processor.decode(ids)

        result = _summarize(test_texts, encode, decode, repeats)
        result.update({
            "backend": "SentencePiece BPE with byte fallback",
            "requested_vocab_size": vocab_size,
            "actual_vocab_size": processor.get_piece_size(),
            "target_vocab_reached": processor.get_piece_size() == vocab_size,
            "train_seconds": train_seconds,
        })
        return result


def _matched_vocab_comparisons(results: list[dict]) -> list[dict]:
    """Return one exact actual-vocabulary HALC/HF-BPE pair per vocabulary size."""
    def grouped(prefix: str) -> dict[int, list[dict]]:
        groups: dict[int, list[dict]] = {}
        for row in results:
            if row["backend"].startswith(prefix):
                groups.setdefault(row["actual_vocab_size"], []).append(row)
        return groups

    halc_by_actual = grouped("HALC ")
    hf_by_actual: dict[int, list[dict]] = {}
    for row in results:
        if row["backend"] == "Hugging Face tokenizers ByteLevel BPE (Rust)":
            hf_by_actual.setdefault(row["actual_vocab_size"], []).append(row)

    def preferred(rows: list[dict]) -> dict:
        return min(rows, key=lambda row: (
            row["requested_vocab_size"] != row["actual_vocab_size"],
            abs(row["requested_vocab_size"] - row["actual_vocab_size"]),
            row["requested_vocab_size"],
        ))

    comparisons = []
    for actual_size in sorted(set(halc_by_actual) & set(hf_by_actual)):
        halc = preferred(halc_by_actual[actual_size])
        hf = preferred(hf_by_actual[actual_size])
        comparisons.append({
            "actual_vocab_size": actual_size,
            "halc_requested_vocab_size": halc["requested_vocab_size"],
            "hf_bpe_requested_vocab_size": hf["requested_vocab_size"],
            "hf_bpe_target_reached": hf.get("target_vocab_reached"),
            "halc_holdout_tokens": halc["token_count"],
            "hf_bpe_holdout_tokens": hf["token_count"],
            "halc_token_delta_percent_vs_hf_bpe": (
                100.0 * (halc["token_count"] / hf["token_count"] - 1.0)
                if hf["token_count"] else None
            ),
            "both_exact_round_trip": halc["exact_round_trip"] and hf["exact_round_trip"],
        })
    return comparisons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json"),
    )
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[2048, 32000, 44000])
    parser.add_argument("--self-vocab-size", type=int, default=30500,
                        help="requested ADGI word/phrase dictionary size (train partition only)")
    parser.add_argument("--matched-vocab-sizes", type=int, nargs="*", default=[2351],
                        help="run HALC and HF ByteLevel BPE at identical requested sizes")
    parser.add_argument("--evaluation-split", choices=["validation", "test"], default="test",
                        help="held-out split to measure when --dataset is provenance-qualified JSONL")
    parser.add_argument("--provenance-approved", action="store_true",
                        help="confirm external source/license review for a JSONL corpus")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("artifacts/halc_bpe_baseline.json"))
    args = parser.parse_args()
    if (any(size < 300 for size in args.vocab_sizes) or args.self_vocab_size < 260
            or any(size < 260 for size in args.matched_vocab_sizes) or args.repeats < 1):
        parser.error("vocabulary sizes must be >= 260 and --repeats must be >= 1")

    if args.dataset.suffix.lower() == ".jsonl" and not args.provenance_approved:
        parser.error("JSONL corpus requires --provenance-approved after external source/license review")
    train_texts, holdout_texts, source_sha256, corpus_audit = _load_corpus(
        args.dataset, evaluation_split=args.evaluation_split,
    )
    train_summary = {
        "records": len(train_texts),
        "utf8_bytes": sum(len(text.encode("utf-8")) for text in train_texts),
        "unicode_characters": sum(len(text) for text in train_texts),
        "cjk_characters": sum(_cjk_count(text) for text in train_texts),
    }
    holdout_summary = {
        "records": len(holdout_texts),
        "utf8_bytes": sum(len(text.encode("utf-8")) for text in holdout_texts),
        "unicode_characters": sum(len(text) for text in holdout_texts),
        "cjk_characters": sum(_cjk_count(text) for text in holdout_texts),
    }

    report = {
        "schema_version": "adgi.halc.bpe_baseline.v1",
        "status": "diagnostic_only",
        "scope": "synthetic-corpus tokenizer pipeline sanity check; not a real-corpus baseline or neural capability evaluation",
        "source": {
            "dataset_path": str(args.dataset),
            "dataset_sha256": source_sha256,
            "dataset_provenance": "programmatically_generated_not_human_annotated",
            "real_corpus_eligibility": corpus_audit is not None and args.provenance_approved,
            "provenance_approved_by_operator": args.provenance_approved,
            "corpus_dedup_audit": corpus_audit,
            "required_real_corpus_manifest": "adgi-text-corpus-manifest-v2",
            "training_partition": train_summary,
            "holdout_partition": holdout_summary,
            "holdout_used_for_tokenizer_training": False,
        },
        "configuration": {
            "requested_vocab_sizes": args.vocab_sizes,
            "self_vocab_size": args.self_vocab_size,
            "matched_vocab_sizes": args.matched_vocab_sizes,
            "min_frequency": 2,
            "round_trip_required": True,
            "normalization": "none / identity",
            "byte_fallback": True,
            "repeats": args.repeats,
        },
        "environment": {"python": platform.python_version()},
        "results": [],
        "interpretation_limits": [
            "The source dataset is a Chinese construction/slot-grounding corpus, not broad natural-language pretraining data.",
            "A tokenizer-only token reduction does not prove lower training FLOPs or improved semantic learning.",
            "If actual vocabulary size is below requested 32k or 44k, the corpus does not support that full-size comparison.",
            "The ADGI self-vocabulary arm is a literal n-gram dictionary with byte fallback; it is not evidence of semantic or model-quality gains.",
            "No HALC semantic-template or semantic-sharing implementation is measured by this experiment.",
        ],
    }

    report["results"].append(_train_character_fallback(
        train_texts, holdout_texts, args.repeats,
    ))
    report["results"].append({
        "backend": "ADGI fixed UTF-8 byte tokenizer",
        "requested_vocab_size": 260,
        "actual_vocab_size": 260,
        "target_vocab_reached": True,
        **_summarize(
            holdout_texts,
            lambda text: list(text.encode("utf-8")),
            lambda ids: bytes(ids).decode("utf-8", errors="strict"),
            args.repeats,
        ),
        "train_seconds": 0.0,
    })
    report["results"].append(_train_halc(
        train_texts, holdout_texts, args.self_vocab_size, args.repeats,
    ))
    trained_hf_sizes = set()
    for vocab_size in args.vocab_sizes:
        if vocab_size == 2048:
            report["results"].append(_train_adgi_byte_bpe(
                train_texts, holdout_texts, vocab_size, args.repeats,
            ))
        report["results"].append(_train_tokenizers_bpe(
            train_texts, holdout_texts, vocab_size, args.repeats,
        ))
        trained_hf_sizes.add(vocab_size)
        if vocab_size == 2048:
            report["results"].append(_train_sentencepiece_bpe(
                train_texts, holdout_texts, vocab_size, args.repeats,
            ))

    # Matched-size HALC/HF pairs isolate vocabulary capacity from tokenizer
    # algorithm. Keep requested and actual sizes separate: a pair is valid only
    # when both backends really produce the same number of IDs.
    for vocab_size in args.matched_vocab_sizes:
        report["results"].append(_train_halc(
            train_texts, holdout_texts, vocab_size, args.repeats,
        ))
        if vocab_size not in trained_hf_sizes:
            report["results"].append(_train_tokenizers_bpe(
                train_texts, holdout_texts, vocab_size, args.repeats,
            ))
            trained_hf_sizes.add(vocab_size)

    report["matched_vocab_comparisons"] = _matched_vocab_comparisons(report["results"])

    report["all_round_trips_exact"] = all(row["exact_round_trip"] for row in report["results"])
    target_rows = [row for row in report["results"] if row["target_vocab_reached"] is not None]
    report["all_targets_reached"] = all(row["target_vocab_reached"] for row in target_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_round_trips_exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
