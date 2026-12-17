#!/usr/bin/env python3
"""Compare HALC literal n-gram coding with ADGI byte-BPE on a text corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adgi.halc import HALCTokenizer, mine_ngram_entries  # noqa: E402
from adgi.native_tokenizer import ByteBPETokenizer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path, help="UTF-8 text file; one document per line")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--min-frequency", type=int, default=3)
    parser.add_argument("--max-chars", type=int, default=8)
    args = parser.parse_args()
    documents = args.corpus.read_text(encoding="utf-8").splitlines()
    if not any(documents):
        parser.error("corpus must contain at least one non-empty document")
    bpe = ByteBPETokenizer.train(documents, vocab_size=args.vocab_size)
    entries = mine_ngram_entries(
        documents,
        min_frequency=args.min_frequency,
        max_chars=args.max_chars,
        max_entries=max(0, args.vocab_size - 260),
    )
    halc = HALCTokenizer(entries)
    total_bytes = sum(len(doc.encode("utf-8")) for doc in documents)
    bpe_tokens = sum(len(bpe.encode(doc, add_bos=False)) for doc in documents)
    halc_tokens = sum(len(halc.encode(doc, add_bos=False)) for doc in documents)
    exact_bpe = all(bpe.decode(bpe.encode(doc, add_bos=False)) == doc for doc in documents)
    exact_halc = all(halc.decode(halc.encode(doc, add_bos=False)) == doc for doc in documents)
    report = {
        "corpus_documents": len(documents),
        "corpus_utf8_bytes": total_bytes,
        "requested_vocab_size": args.vocab_size,
        "bpe_actual_vocab_size": bpe.vocab_size,
        "halc_actual_vocab_size": halc.vocab_size,
        "halc_dictionary_entries": len(entries),
        "bpe_token_count": bpe_tokens,
        "halc_token_count": halc_tokens,
        "halc_token_reduction_vs_bpe": (1 - halc_tokens / bpe_tokens) if bpe_tokens else 0.0,
        "bpe_exact_round_trip": exact_bpe,
        "halc_exact_round_trip": exact_halc,
        "halc_dictionary_sha256": halc.dictionary_sha256,
        "limitations": [
            "HALC v0.1 entries are literal lexical units, not semantic equivalence classes.",
            "Token-count reduction does not establish physical storage compression or model-quality gains.",
            "Run on provenance-qualified, deduplicated, held-out corpora before making general claims.",
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if exact_bpe and exact_halc else 2


if __name__ == "__main__":
    raise SystemExit(main())
