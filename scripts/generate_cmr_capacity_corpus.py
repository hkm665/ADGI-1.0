"""Generate the synthetic controlled-recall corpus used by the CMR capacity sweep.

Every document plants a small set of key/value facts near the beginning, fills a
long body that never repeats those keys, and closes with a query whose answer can
only be produced by carrying the fact across the body. That makes inter-chunk
memory the only path to a low late-context loss.

This corpus is deliberately synthetic and deliberately boring. It exists to make
the capacity sweep runnable and to give it a machine-checkable answer. It says
nothing about natural-language ability, and it must never be described as, merged
into, or reported as a natural-text pretraining corpus.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

FILLER_SENTENCES = (
    "The maintenance crew logged the routine inspection without recording any keys.",
    "Sections describe ordinary procedure and deliberately omit every identifier.",
    "Archive notes repeat standard practice and avoid restating the recorded values.",
    "Operators rotate through the checklist and leave the identifier block untouched.",
    "The archive continues unchanged across the intervening sections.",
    "Each paragraph is filler by construction and carries no answer-bearing content.",
)


def _key(rng: random.Random) -> str:
    return "".join(rng.choice(ALPHABET) for _ in range(6))


def _value(rng: random.Random) -> str:
    return f"{rng.randrange(0, 10000):04d}"


def _build_heads(doc_index: int, length: int, rng: random.Random) -> tuple[str, str, str]:
    """Return (head, tail, answer) for one document."""
    facts = [(f"KEY-{_key(rng)}", _value(rng)) for _ in range(8)]
    head_lines = [
        f"DOC synthetic-controlled-recall length-{length} index-{doc_index:03d}",
        "IDENTIFIER BLOCK",
    ]
    head_lines += [f"{key} = {value}" for key, value in facts]
    head_lines.append("END IDENTIFIER BLOCK")
    head_lines.append("")
    queried_key, queried_value = facts[doc_index % len(facts)]
    tail = (
        "\nQUERY\n"
        f"Without rereading the identifier block, state the recorded value of {queried_key}.\n"
        f"ANSWER: {queried_key} = {queried_value}\n"
    )
    return "\n".join(head_lines) + "\n", tail, queried_value


def build_document(doc_index: int, length: int, seed: int) -> dict:
    if length <= 2:
        raise ValueError("length must exceed the two special tokens")
    rng = random.Random(seed * 1_000_003 + length * 101 + doc_index)
    head, tail, answer = _build_heads(doc_index, length, rng)
    target_bytes = length - 2  # byte tokenizer: one token per UTF-8 byte, plus BOS/EOS
    body_budget = target_bytes - len(head.encode("utf-8")) - len(tail.encode("utf-8"))
    if body_budget < 0:
        raise ValueError(f"length {length} is too small for the fixed sections")

    body_parts: list[str] = []
    used = 0
    cursor = rng.randrange(len(FILLER_SENTENCES))
    while True:
        sentence = FILLER_SENTENCES[cursor % len(FILLER_SENTENCES)]
        piece = sentence + " "
        if used + len(piece.encode("utf-8")) > body_budget:
            break
        body_parts.append(piece)
        used += len(piece.encode("utf-8"))
        cursor += 1
    remainder = body_budget - used
    if remainder:
        filler = "the archive continues unchanged and records nothing further "
        pad = (filler * (remainder // len(filler) + 2)).encode("utf-8")[:remainder]
        body_parts.append(pad.decode("utf-8"))

    text = head + "".join(body_parts) + tail
    encoded = text.encode("utf-8")
    if len(encoded) != target_bytes:
        raise AssertionError(
            f"document {doc_index} at length {length} encoded to {len(encoded)} bytes, "
            f"expected {target_bytes}"
        )
    return {
        "id": f"synth-recall-{length}-{doc_index:03d}",
        "text": text,
        "license_status": "internal_owned",
        "license_ref": "synthetic:scripts/generate_cmr_capacity_corpus.py",
        "acquisition_ref": "synthetic://cmr-capacity-controlled-recall/v1",
        "split_family_id": f"synth-recall-{length}-{doc_index:03d}",
        "language": "en",
        "domain": "synthetic-controlled-recall",
        "synthetic_controlled_recall": True,
        "expected_answer": answer,
        "natural_language_generalization": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--lengths", default="1024,4096,16384,65536")
    parser.add_argument("--documents-per-length", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args(argv)

    if args.documents_per_length < 4:
        raise SystemExit("each length corpus needs at least four documents for a split")
    lengths = [int(item) for item in args.lengths.split(",") if item.strip()]
    root = Path(args.output_root)
    written: list[dict] = []
    for length in lengths:
        directory = root / str(length)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "corpus.jsonl"
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for index in range(args.documents_per_length):
                record = build_document(index, length, args.seed)
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
                handle.write("\n")
        written.append({"length": length, "path": str(target), "documents": args.documents_per_length})
        print(f"wrote {args.documents_per_length} documents to {target}")
    print(json.dumps({"seed": args.seed, "corpora": written}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
