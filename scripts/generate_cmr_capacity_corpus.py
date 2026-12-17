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


def plan_corpus_documents(
    length_tokens: int,
    training_token_budget: int,
    target_tokens_per_step: int,
    validation_fraction: float,
    budget_tolerance: float = 0.01,
) -> dict:
    """Match the capacity sweep's exact whole-document optimizer/token budget."""
    if length_tokens < 2 or training_token_budget <= 0 or target_tokens_per_step <= 0:
        raise ValueError("length and training budgets must be positive")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if not 0.0 <= budget_tolerance < 1.0:
        raise ValueError("budget_tolerance must be in [0, 1)")
    targets_per_document = length_tokens - 1
    documents_per_step = max(1, round(target_tokens_per_step / targets_per_document))
    actual_tokens_per_step = documents_per_step * targets_per_document
    ideal_documents = training_token_budget / targets_per_document
    optimizer_steps = max(1, round(ideal_documents / documents_per_step))
    training_documents = optimizer_steps * documents_per_step
    actual_training_tokens = training_documents * targets_per_document
    if abs(actual_training_tokens - training_token_budget) / training_token_budget > budget_tolerance:
        raise ValueError(
            f"{length_tokens}-token arm cannot meet training-token budget within "
            f"{budget_tolerance:.1%}: planned {actual_training_tokens}, "
            f"requested {training_token_budget}"
        )
    if abs(actual_tokens_per_step - target_tokens_per_step) / target_tokens_per_step > budget_tolerance:
        raise ValueError(
            f"{length_tokens}-token arm cannot meet per-step token budget within "
            f"{budget_tolerance:.1%}: planned {actual_tokens_per_step}, "
            f"requested {target_tokens_per_step}"
        )

    # split_text_documents holds each independent family together and selects
    # round(total_documents * validation_fraction) groups for held-out.
    estimated_total = max(training_documents + 1, round(training_documents / (1.0 - validation_fraction)))
    search_start = max(training_documents + 1, estimated_total - 4)
    search_end = estimated_total + 5
    total_documents = next(
        (count for count in range(search_start, search_end)
         if count - round(count * validation_fraction) == training_documents),
        None,
    )
    if total_documents is None:
        raise ValueError(
            "cannot construct an exact train/held-out document count for this validation fraction"
        )
    return {
        "documents_per_step": documents_per_step,
        "optimizer_steps_per_epoch": optimizer_steps,
        "training_documents": training_documents,
        "heldout_documents": total_documents - training_documents,
        "total_documents": total_documents,
        "target_tokens_per_step": actual_tokens_per_step,
        "training_target_tokens_per_epoch": actual_training_tokens,
        "requested_training_target_tokens": training_token_budget,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--lengths", default="1024,4096,16384,65536")
    parser.add_argument(
        "--documents-per-length", type=int,
        help="fixed document count per length (overrides the matched-budget auto planner)",
    )
    parser.add_argument("--training-token-budget", type=int, default=1_048_576)
    parser.add_argument("--target-tokens-per-step", type=int, default=65_536)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--budget-tolerance", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args(argv)

    if args.documents_per_length is not None and args.documents_per_length < 4:
        raise SystemExit("each length corpus needs at least four documents for a split")
    lengths = [int(item) for item in args.lengths.split(",") if item.strip()]
    if not lengths or any(length <= 2 for length in lengths) or len(set(lengths)) != len(lengths):
        raise SystemExit("lengths must be unique integers greater than two")
    root = Path(args.output_root)
    written: list[dict] = []
    for length in lengths:
        if args.documents_per_length is None:
            plan = plan_corpus_documents(
                length, args.training_token_budget, args.target_tokens_per_step,
                args.validation_fraction, args.budget_tolerance,
            )
            document_count = plan["total_documents"]
        else:
            plan = None
            document_count = args.documents_per_length
        directory = root / str(length)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "corpus.jsonl"
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for index in range(document_count):
                record = build_document(index, length, args.seed)
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
                handle.write("\n")
        entry = {"length": length, "path": str(target), "documents": document_count}
        if plan is not None:
            entry["training_plan"] = plan
        written.append(entry)
        print(f"wrote {document_count} documents to {target}")
    print(json.dumps({"seed": args.seed, "corpora": written}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
