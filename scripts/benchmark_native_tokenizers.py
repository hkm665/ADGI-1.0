#!/usr/bin/env python3
"""Compare ADGI's byte-BPE tokenizer with optional SentencePiece byte fallback.

This is a measurement harness, not a production dependency or a tokenizer
selection decision. Both backends must round-trip the exact UTF-8 test text.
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

from adgi.native_tokenizer import ByteBPETokenizer


DEFAULT_SAMPLES = (
    "人工智能系统需要理解上下文、因果关系、时间变化和证据来源。用户纠正旧信息后，系统必须保留修订历史。",
    "The system must preserve source provenance, exact offsets, causal dependencies, and corrections across long conversations.",
    "def train_step(model, batch, optimizer):\n    optimizer.zero_grad(set_to_none=True)\n    loss = model(**batch).loss\n    loss.backward()\n    optimizer.step()\n    return float(loss.detach())",
    '{"tenant":"acme","document_id":"doc-00017","timestamp":"2026-12-17T10:00:00Z","confidence":0.97,"active":true}',
    "| module | input | output | validation |\n|---|---|---|---|\n| tokenizer | UTF-8 bytes | token IDs | exact round-trip |",
    "JSON arrays: [1, 2, 3]; SQL: SELECT id, COUNT(*) FROM events GROUP BY id; C++: std::vector<int> values;",
    "空格  保留\t制表符\n换行符\r\nCRLF；标点，。！？；数字 1234567890；路径 /usr/local/bin/python。",
)


def make_corpus(documents: int) -> list[str]:
    return [
        DEFAULT_SAMPLES[index % len(DEFAULT_SAMPLES)]
        + f"\nrecord={index:05d}; id={index % 37}; value={index * 17}\n"
        for index in range(documents)
    ]


def median_encode(encode, text: str, repeats: int) -> tuple[list[int], float]:
    timings = []
    ids = None
    for _ in range(repeats):
        start = time.perf_counter()
        ids = encode(text)
        timings.append(time.perf_counter() - start)
    assert ids is not None
    return ids, statistics.median(timings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=500)
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.documents < 20 or args.repeats < 1:
        parser.error("--documents must be >= 20 and --repeats must be >= 1")

    corpus = make_corpus(args.documents)
    train_text = "\n".join(corpus)
    test_text = "\n".join(corpus[: max(10, args.documents // 5)])
    train_bytes = len(train_text.encode("utf-8"))
    test_bytes = len(test_text.encode("utf-8"))
    report = {
        "scope": "synthetic reproducibility/performance control; not representative production corpus",
        "environment": {"python": platform.python_version()},
        "corpus": {
            "documents": len(corpus),
            "train_utf8_bytes": train_bytes,
            "test_utf8_bytes": test_bytes,
            "sha256": hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
            "domains": ["Chinese", "English", "Python", "JSON", "tables", "SQL/C++", "whitespace/numbers"],
        },
        "repeats": args.repeats,
        "results": [],
    }

    try:
        import sentencepiece as spm
    except ImportError:
        spm = None
        report["sentencepiece"] = "not installed; optional backend skipped"
    else:
        report["environment"]["sentencepiece"] = spm.__version__

    for vocab_size in args.vocab_sizes:
        start = time.perf_counter()
        custom = ByteBPETokenizer.train(corpus, vocab_size=vocab_size, min_frequency=2)
        custom_train_seconds = time.perf_counter() - start
        custom_ids, custom_encode_seconds = median_encode(
            lambda value: custom.encode(value, add_bos=False, add_eos=False),
            test_text,
            args.repeats,
        )
        custom_decoded = custom.decode(custom_ids)
        report["results"].append({
            "backend": "ADGI ByteBPETokenizer",
            "requested_vocab_size": vocab_size,
            "actual_vocab_size": custom.vocab_size,
            "train_seconds": custom_train_seconds,
            "median_encode_seconds": custom_encode_seconds,
            "encode_bytes_per_second": test_bytes / custom_encode_seconds,
            "token_count": len(custom_ids),
            "bytes_per_token": test_bytes / len(custom_ids),
            "exact_round_trip": custom_decoded == test_text,
        })

        if spm is None:
            continue
        with tempfile.TemporaryDirectory(prefix="adgi-tokenizer-bench-") as directory:
            root = Path(directory)
            source_path = root / "corpus.txt"
            source_path.write_text(train_text, encoding="utf-8", newline="")
            model_prefix = str(root / "sentencepiece")
            start = time.perf_counter()
            spm.SentencePieceTrainer.train(
                input=str(source_path),
                model_prefix=model_prefix,
                model_type="unigram",
                vocab_size=vocab_size,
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
            sp_train_seconds = time.perf_counter() - start
            processor = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
            sp_ids, sp_encode_seconds = median_encode(
                lambda value: processor.encode(value, out_type=int),
                test_text,
                args.repeats,
            )
            report["results"].append({
                "backend": "SentencePiece Unigram byte_fallback",
                "requested_vocab_size": vocab_size,
                "actual_vocab_size": processor.get_piece_size(),
                "train_seconds": sp_train_seconds,
                "median_encode_seconds": sp_encode_seconds,
                "encode_bytes_per_second": test_bytes / sp_encode_seconds,
                "token_count": len(sp_ids),
                "bytes_per_token": test_bytes / len(sp_ids),
                "exact_round_trip": processor.decode(sp_ids) == test_text,
            })

    report["all_round_trips_exact"] = all(item["exact_round_trip"] for item in report["results"])
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_round_trips_exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
