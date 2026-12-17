#!/usr/bin/env python3
"""Fair HALC vs standard SentencePiece BPE benchmark on explicit corpus splits.

Input files may be UTF-8 plain text (one document per non-empty line) or JSONL
with a string field named "text". The tokenizer is trained on --train only.
Validation/test splits are never used for vocabulary mining or BPE training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path

from adgi.halc import HALCTokenizer, mine_ngram_entries


def load_documents(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        docs = []
        for line_no, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            value = record.get("text")
            if not isinstance(value, str):
                raise ValueError(f"{path}:{line_no}: expected string field 'text'")
            if value:
                docs.append(value)
        return docs
    return [line for line in raw.splitlines() if line]


def digest_documents(documents: list[str]) -> str:
    h = hashlib.sha256()
    for doc in documents:
        data = doc.encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def measure(processor, documents: list[str], repeats: int) -> dict:
    counts = []
    durations = []
    round_trip = True
    total_bytes = sum(len(doc.encode("utf-8")) for doc in documents)
    for _ in range(repeats):
        start = time.perf_counter()
        encoded = [processor.encode(doc) for doc in documents]
        durations.append(time.perf_counter() - start)
        counts = [len(ids) for ids in encoded]
        if _ == 0:
            round_trip = all(processor.decode(ids) == doc for ids, doc in zip(encoded, documents))
    token_count = sum(counts)
    median_seconds = statistics.median(durations)
    return {
        "documents": len(documents),
        "utf8_bytes": total_bytes,
        "token_count": token_count,
        "tokens_per_utf8_byte": token_count / total_bytes if total_bytes else 0.0,
        "utf8_bytes_per_token": total_bytes / token_count if token_count else 0.0,
        "median_encode_seconds": median_seconds,
        "median_encode_bytes_per_second": total_bytes / median_seconds if median_seconds else None,
        "exact_round_trip": round_trip,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--halc-vocab-size", type=int, default=32000)
    parser.add_argument("--standard-bpe-vocab-size", type=int, default=32000)
    parser.add_argument("--min-frequency", type=int, default=3)
    parser.add_argument("--max-chars", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.halc_vocab_size < 260 or args.standard_bpe_vocab_size < 260:
        parser.error("vocabulary sizes must be >= 260")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    train = load_documents(args.train)
    validation = load_documents(args.validation)
    test = load_documents(args.test)
    if not train or not validation or not test:
        parser.error("train, validation, and test splits must all be non-empty")

    # HALC candidates are mined from train only. Actual HALC vocab can be lower
    # than requested; a matched-vocabulary SentencePiece BPE is trained below.
    start = time.perf_counter()
    entries = mine_ngram_entries(
        train,
        min_frequency=args.min_frequency,
        max_chars=args.max_chars,
        max_entries=args.halc_vocab_size - 260,
    )
    halc_train_seconds = time.perf_counter() - start
    halc = HALCTokenizer(entries)

    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise SystemExit(
            "SentencePiece is required for the standard BPE baseline. "
            "Install with: pip install 'sentencepiece>=0.2.0'"
        ) from exc

    with tempfile.TemporaryDirectory(prefix="adgi-halc-bpe-") as directory:
        root = Path(directory)
        train_path = root / "train.txt"
        train_path.write_text("\n".join(train), encoding="utf-8", newline="")
        models = {}
        for label, requested in (
            ("standard_bpe_32k", args.standard_bpe_vocab_size),
            ("standard_bpe_matched_to_halc", halc.vocab_size),
        ):
            prefix = str(root / label)
            start = time.perf_counter()
            spm.SentencePieceTrainer.train(
                input=str(train_path),
                model_prefix=prefix,
                model_type="bpe",
                vocab_size=requested,
                character_coverage=1.0,
                byte_fallback=True,
                normalization_rule_name="identity",
                remove_extra_whitespaces=False,
                add_dummy_prefix=False,
                hard_vocab_limit=False,
                pad_id=0,
                bos_id=1,
                eos_id=2,
                unk_id=3,
                minloglevel=2,
            )
            train_seconds = time.perf_counter() - start
            processor = spm.SentencePieceProcessor(model_file=prefix + ".model")
            models[label] = {
                "processor": processor,
                "requested_vocab_size": requested,
                "actual_vocab_size": processor.get_piece_size(),
                "train_seconds": train_seconds,
                "model_bytes": Path(prefix + ".model").stat().st_size,
            }

        results = {
            "HALC": {
                "requested_vocab_size": args.halc_vocab_size,
                "actual_vocab_size": halc.vocab_size,
                "dictionary_entries": len(halc.entries),
                "dictionary_metadata_bytes": len(json.dumps(
                    halc.to_metadata(), ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")),
                "candidate_mining_seconds": halc_train_seconds,
                "dictionary_sha256": halc.dictionary_sha256,
                "validation": measure(lambda doc: halc.encode(doc, add_bos=False), validation, args.repeats),
                "test": measure(lambda doc: halc.encode(doc, add_bos=False), test, args.repeats),
            }
        }
        for label, model in models.items():
            processor = model["processor"]
            results[label] = {
                "requested_vocab_size": model["requested_vocab_size"],
                "actual_vocab_size": model["actual_vocab_size"],
                "training_seconds": model["train_seconds"],
                "model_file_bytes": model["model_bytes"],
                "validation": measure(lambda doc: processor.encode(doc, out_type=int), validation, args.repeats),
                "test": measure(lambda doc: processor.encode(doc, out_type=int), test, args.repeats),
            }

    report = {
        "schema": "adgi-halc-standard-bpe-comparison-v1",
        "scope": "tokenizer-only benchmark; no model training or quality claim",
        "environment": {"sentencepiece": spm.__version__},
        "splits": {
            "train": {"documents": len(train), "utf8_bytes": sum(len(x.encode("utf-8")) for x in train), "sha256": digest_documents(train)},
            "validation": {"documents": len(validation), "utf8_bytes": sum(len(x.encode("utf-8")) for x in validation), "sha256": digest_documents(validation)},
            "test": {"documents": len(test), "utf8_bytes": sum(len(x.encode("utf-8")) for x in test), "sha256": digest_documents(test)},
        },
        "settings": {
            "halc_vocab_size_requested": args.halc_vocab_size,
            "standard_bpe_vocab_size_requested": args.standard_bpe_vocab_size,
            "min_frequency": args.min_frequency,
            "max_chars": args.max_chars,
            "repeats": args.repeats,
            "dictionary_mining_split": "train_only",
            "bpe_training_split": "train_only",
        },
        "results": results,
        "all_round_trips_exact": all(
            item[split]["exact_round_trip"]
            for item in results.values()
            for split in ("validation", "test")
        ),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_round_trips_exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
