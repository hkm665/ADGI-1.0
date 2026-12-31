#!/usr/bin/env python3
"""Bounded OASST1 tokenizer→embedding→Transformer pilot.

Uses tree-isolated, PII-filtered OASST1 documents prepared by
prepare_oasst1_causal_corpus.py. This is a small integration diagnostic,
not a full pretraining run or a production eligibility decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from adgi.native_tokenizer import ByteBPETokenizer
from adgi.open_growth_tokenizer import BoundaryAwarePhraseTokenizer, _lexical_spans
from scripts.experiment_tokenizer_embedding_transformer import _run_one, _target_token_count


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_tree_split(documents_path: Path, *, max_bytes: int = 120):
    if max_bytes < 16 or max_bytes > 126:
        raise ValueError("max_bytes must be in [16, 126] for the 128-position diagnostic model")
    rows = []
    seen_ids = set()
    seen_texts = set()
    for line_number, line in enumerate(documents_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        doc_id, text = row.get("id"), row.get("text")
        if not isinstance(doc_id, str) or not doc_id or doc_id in seen_ids:
            raise ValueError(f"invalid or duplicate tree id on line {line_number}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"empty tree text on line {line_number}")
        seen_ids.add(doc_id)
        clipped = text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
        if not clipped.strip():
            continue
        fingerprint = hashlib.sha256(clipped.encode("utf-8")).hexdigest()
        if fingerprint in seen_texts:
            continue
        seen_texts.add(fingerprint)
        rank = hashlib.sha256(("adgi-oasst1-embedding-v1\0" + doc_id).encode("utf-8")).digest()
        bucket = int.from_bytes(rank[:4], "big") % 10
        split = "train" if bucket < 7 else ("validation" if bucket < 9 else "growth")
        rows.append((rank, doc_id, clipped, split))

    rows.sort(key=lambda item: (item[0], item[1]))
    split_docs = {
        name: [text for _rank, _doc_id, text, split in rows if split == name]
        for name in ("train", "validation", "growth")
    }
    split_ids = {
        name: sorted(doc_id for _rank, doc_id, _text, split in rows if split == name)
        for name in ("train", "validation", "growth")
    }
    if min(len(split_docs[name]) for name in split_docs) < 5:
        raise ValueError(f"tree-level split too small: { {k: len(v) for k, v in split_docs.items()} }")
    return split_docs, split_ids, len(rows)


def run(*, documents_path: Path, manifest_path: Path, seed: int, steps: int,
        phrase_units: int, max_new_tokens: int, max_mining_work: int,
        max_bytes: int, tokenizer_fit_docs: int, tokenizer_fit_bytes: int):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source") != "OpenAssistant/oasst1":
        raise ValueError("source manifest is not the pinned OpenAssistant OASST1 corpus")
    if manifest.get("training_eligibility") != "INTERNAL_RESEARCH_PILOT_ONLY":
        raise ValueError("OASST1 source eligibility is not the expected internal pilot state")
    if manifest.get("production_training_eligibility") != "NOT_APPROVED":
        raise ValueError("unexpected production eligibility state")

    corpora, split_ids, selected_count = _load_tree_split(documents_path, max_bytes=max_bytes)
    train, validation, growth = corpora["train"], corpora["validation"], corpora["growth"]
    if tokenizer_fit_docs < 2 or tokenizer_fit_docs > len(train):
        raise ValueError("tokenizer_fit_docs must be between 2 and the train tree count")
    if tokenizer_fit_bytes < 16 or tokenizer_fit_bytes > max_bytes:
        raise ValueError("tokenizer_fit_bytes must be in [16, max_bytes]")
    tokenizer_fit = [
        text.encode("utf-8")[:tokenizer_fit_bytes].decode("utf-8", errors="ignore")
        for text in train[:tokenizer_fit_docs]
    ]
    tokenizer_fit = [text for text in tokenizer_fit if text.strip()]
    if len(tokenizer_fit) < 2:
        raise ValueError("tokenizer fitting sample has fewer than two non-empty documents")
    bapl = BoundaryAwarePhraseTokenizer.train(
        tokenizer_fit, max_mining_work=max_mining_work,
        max_new_tokens=max_new_tokens, max_phrase_units=phrase_units,
    )
    bpe = ByteBPETokenizer.train(tokenizer_fit, vocab_size=bapl.vocab_size, min_frequency=2)
    if bapl.vocab_size != bpe.vocab_size:
        raise AssertionError("BAPL and byte-BPE initial vocabularies are not matched")
    if _target_token_count(bapl, train) <= 0 or _target_token_count(bpe, train) <= 0:
        raise AssertionError("both tokenizers must produce positive training targets")

    results = [
        _run_one("BAPL", bapl, train, validation, growth, seed=seed, steps=steps, device="cpu"),
        _run_one("byte-BPE", bpe, train, validation, growth, seed=seed, steps=steps, device="cpu"),
    ]
    return {
        "schema": "adgi-oasst1-tokenizer-embedding-pilot-v1",
        "source": "OpenAssistant/oasst1",
        "source_revision": manifest["source_revision"],
        "source_archive_sha256": manifest["source_archive_sha256"],
        "source_manifest_sha256": _sha256_file(manifest_path),
        "documents_sha256": manifest["documents_sha256"],
        "selected_tree_count": selected_count,
        "max_document_utf8_bytes": max_bytes,
        "split_tree_counts": {key: len(value) for key, value in split_ids.items()},
        "split_tree_ids_sha256": {
            key: hashlib.sha256("\n".join(value).encode("utf-8")).hexdigest()
            for key, value in split_ids.items()
        },
        "seed": seed,
        "steps": steps,
        "bapl_max_phrase_units": phrase_units,
        "bapl_max_new_tokens": max_new_tokens,
        "max_mining_work": max_mining_work,
        "tokenizer_fit_examples": len(tokenizer_fit),
        "tokenizer_fit_utf8_bytes": sum(len(x.encode("utf-8")) for x in tokenizer_fit),
        "tokenizer_fit_bytes_per_document_cap": tokenizer_fit_bytes,
        "tokenizer_fit_tree_ids_sha256": hashlib.sha256(
            "\\n".join(split_ids["train"][:tokenizer_fit_docs]).encode("utf-8")
        ).hexdigest(),
        "synthetic_only": False,
        "pretrained_weights_used": False,
        "initial_vocab_matched": True,
        "initial_bapl_phrases": [
            {
                "text": phrase.decode("utf-8", errors="replace"),
                "utf8_bytes": len(phrase),
                "lexical_units": len(_lexical_spans(phrase.decode("utf-8"))),
            }
            for phrase in bapl.phrases
        ],
        "model_config": {"layers": 2, "d_model": 64, "heads": 4, "d_ff": 128, "max_seq_len": 128},
        "train_examples": len(train),
        "validation_examples": len(validation),
        "growth_examples": len(growth),
        "train_source_utf8_bytes": sum(len(x.encode("utf-8")) for x in train),
        "validation_source_utf8_bytes": sum(len(x.encode("utf-8")) for x in validation),
        "results": results,
        "limitations": [
            "bounded tree-isolated OASST1 excerpt pilot; not full-corpus pretraining",
            "each conversation tree is assigned to exactly one split before byte clipping",
            "documents are clipped to at most 120 UTF-8 bytes for the 128-position integration model",
            "two-layer width-64 model is an integration diagnostic, not the 12-16 layer language baseline",
            "fixed 16-step updates and small selected tree count do not establish dialogue quality or generalization",
            "production_training_eligibility remains NOT_APPROVED",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--phrase-units", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-mining-work", type=int, default=1_000_000)
    parser.add_argument("--max-bytes", type=int, default=120)
    parser.add_argument("--tokenizer-fit-docs", type=int, default=4)
    parser.add_argument("--tokenizer-fit-bytes", type=int, default=64)
    args = parser.parse_args()
    if args.seed < 0 or args.steps < 1 or args.max_new_tokens < 1 or args.max_mining_work < 1:
        parser.error("seed must be non-negative; steps and mining limits must be positive")
    result = run(
        documents_path=args.documents, manifest_path=args.manifest,
        seed=args.seed, steps=args.steps, phrase_units=args.phrase_units,
        max_new_tokens=args.max_new_tokens, max_mining_work=args.max_mining_work,
        max_bytes=args.max_bytes, tokenizer_fit_docs=args.tokenizer_fit_docs,
        tokenizer_fit_bytes=args.tokenizer_fit_bytes,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
