#!/usr/bin/env python3
"""Research-only BPE over HALC first-layer token IDs.

This is a lossless second-stage pair-merging tokenizer. It merges atomic
first-layer IDs, not UTF-8 bytes and not the textual spelling of codewords.
It is an experiment, not a production tokenizer or semantic representation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adgi.halc import HALCTokenizer, mine_ngram_entries
from scripts.run_halc_bpe_baseline import _load_corpus, _train_tokenizers_bpe


def _remove_pair(pair_positions: dict[tuple[int, int], set[int]],
                  pair: tuple[int, int], left_index: int) -> None:
    positions = pair_positions.get(pair)
    if positions is not None:
        positions.discard(left_index)
        if not positions:
            pair_positions.pop(pair, None)


def _add_pair(pair_positions: dict[tuple[int, int], set[int]],
              pair: tuple[int, int], left_index: int) -> None:
    pair_positions.setdefault(pair, set()).add(left_index)


def train_pair_bpe(sequences: list[list[int]], *, base_vocab_size: int,
                   max_merges: int, min_frequency: int = 2) -> list[tuple[int, int, int]]:
    """Learn deterministic adjacent-pair merges with linked nodes and a lazy heap.

    Pair counts include overlapping adjacent occurrences; applying a selected
    merge is left-to-right and non-overlapping, matching conventional BPE.
    """
    import heapq

    if isinstance(base_vocab_size, bool) or not isinstance(base_vocab_size, int) or base_vocab_size < 1:
        raise ValueError("base_vocab_size must be a positive integer")
    if isinstance(max_merges, bool) or not isinstance(max_merges, int) or max_merges < 0:
        raise ValueError("max_merges must be a non-negative integer")
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 2:
        raise ValueError("min_frequency must be an integer >= 2")

    values: list[int] = []
    previous: list[int] = []
    following: list[int] = []
    alive: list[bool] = []
    pair_positions: dict[tuple[int, int], set[int]] = {}
    for sequence in sequences:
        if any(isinstance(token, bool) or not isinstance(token, int)
               or token < 0 or token >= base_vocab_size for token in sequence):
            raise ValueError("training sequences must contain base-vocabulary integer IDs")
        local: list[int] = []
        for token in sequence:
            index = len(values)
            values.append(token)
            previous.append(index - 1 if local else -1)
            following.append(-1)
            alive.append(True)
            if local:
                following[local[-1]] = index
            local.append(index)
        for left, right in zip(local, local[1:]):
            _add_pair(pair_positions, (values[left], values[right]), left)

    versions: dict[tuple[int, int], int] = {}
    heap: list[tuple[int, int, int, int]] = []

    def refresh(pair: tuple[int, int]) -> None:
        version = versions.get(pair, 0) + 1
        versions[pair] = version
        count = len(pair_positions.get(pair, ()))
        if count >= min_frequency:
            heapq.heappush(heap, (-count, pair[0], pair[1], version))

    for pair in list(pair_positions):
        refresh(pair)

    merges: list[tuple[int, int, int]] = []
    next_id = base_vocab_size
    while len(merges) < max_merges:
        selected = None
        while heap:
            negative_count, left_value, right_value, version = heapq.heappop(heap)
            pair = (left_value, right_value)
            if versions.get(pair) == version and len(pair_positions.get(pair, ())) == -negative_count:
                selected = pair
                break
        if selected is None:
            break

        merged_id = next_id
        next_id += 1
        changed_pairs: set[tuple[int, int]] = set()
        for left_index in sorted(pair_positions.get(selected, ())):
            if not alive[left_index]:
                continue
            right_index = following[left_index]
            if right_index < 0 or not alive[right_index]:
                continue
            if (values[left_index], values[right_index]) != selected:
                continue

            before = previous[left_index]
            after = following[right_index]
            if before >= 0:
                old_pair = (values[before], values[left_index])
                _remove_pair(pair_positions, old_pair, before)
                changed_pairs.add(old_pair)
            _remove_pair(pair_positions, selected, left_index)
            changed_pairs.add(selected)
            if after >= 0:
                old_pair = (values[right_index], values[after])
                _remove_pair(pair_positions, old_pair, right_index)
                changed_pairs.add(old_pair)

            values[left_index] = merged_id
            following[left_index] = after
            if after >= 0:
                previous[after] = left_index
            alive[right_index] = False
            previous[right_index] = -1
            following[right_index] = -1

            if before >= 0:
                new_pair = (values[before], merged_id)
                _add_pair(pair_positions, new_pair, before)
                changed_pairs.add(new_pair)
            if after >= 0:
                new_pair = (merged_id, values[after])
                _add_pair(pair_positions, new_pair, left_index)
                changed_pairs.add(new_pair)

        merges.append((selected[0], selected[1], merged_id))
        for pair in changed_pairs:
            refresh(pair)
    return merges


def apply_merges(sequence: list[int], merges: list[tuple[int, int, int]]) -> list[int]:
    """Apply ordered BPE merges in near-linear linked-list passes."""
    values = list(sequence)
    previous = [index - 1 for index in range(len(values))]
    following = [index + 1 for index in range(len(values))]
    if following:
        following[-1] = -1
    alive = [True] * len(values)
    pair_positions: dict[tuple[int, int], set[int]] = {}
    for left_index in range(len(values) - 1):
        _add_pair(pair_positions, (values[left_index], values[left_index + 1]), left_index)

    for left_value, right_value, merged_id in merges:
        pair = (left_value, right_value)
        changed_pairs: set[tuple[int, int]] = set()
        for left_index in sorted(pair_positions.get(pair, ())):
            if not alive[left_index]:
                continue
            right_index = following[left_index]
            if right_index < 0 or not alive[right_index]:
                continue
            if (values[left_index], values[right_index]) != pair:
                continue
            before = previous[left_index]
            after = following[right_index]
            if before >= 0:
                old_pair = (values[before], values[left_index])
                _remove_pair(pair_positions, old_pair, before)
                changed_pairs.add(old_pair)
            _remove_pair(pair_positions, pair, left_index)
            changed_pairs.add(pair)
            if after >= 0:
                old_pair = (values[right_index], values[after])
                _remove_pair(pair_positions, old_pair, right_index)
                changed_pairs.add(old_pair)
            values[left_index] = merged_id
            following[left_index] = after
            if after >= 0:
                previous[after] = left_index
            alive[right_index] = False
            previous[right_index] = -1
            following[right_index] = -1
            if before >= 0:
                new_pair = (values[before], merged_id)
                _add_pair(pair_positions, new_pair, before)
                changed_pairs.add(new_pair)
            if after >= 0:
                new_pair = (merged_id, values[after])
                _add_pair(pair_positions, new_pair, left_index)
                changed_pairs.add(new_pair)

    result: list[int] = []
    head = next((index for index, is_alive in enumerate(alive) if is_alive and previous[index] < 0), -1)
    while head >= 0:
        result.append(values[head])
        head = following[head]
    return result


def expand_merges(ids: list[int], merges: list[tuple[int, int, int]]) -> list[int]:
    """Expand merge IDs iteratively so deep merge chains cannot hit recursion limits."""
    expansions = {merged: (left, right) for left, right, merged in merges}
    result: list[int] = []
    for token_id in ids:
        stack = [token_id]
        while stack:
            current = stack.pop()
            pair = expansions.get(current)
            if pair is None:
                result.append(current)
            else:
                # Push right first so the left expansion is emitted first.
                stack.append(pair[1])
                stack.append(pair[0])
    return result


def run_probe(dataset: Path, *, first_layer_vocab_size: int = 2048,
              total_vocab_size: int = 4096, min_frequency: int = 2,
              max_merges: int | None = None, repeats: int = 1) -> dict:
    # HALCTokenizer reserves IDs 0-3 for special tokens and 4-259 for the
    # 256-byte fallback alphabet. Validate the complete namespace before
    # reading or materializing a potentially large corpus.
    if (
        isinstance(first_layer_vocab_size, bool)
        or not isinstance(first_layer_vocab_size, int)
        or first_layer_vocab_size < 260
    ):
        raise ValueError("first_layer_vocab_size must be an integer >= 260")
    if (
        isinstance(total_vocab_size, bool)
        or not isinstance(total_vocab_size, int)
        or total_vocab_size < first_layer_vocab_size
    ):
        raise ValueError("total_vocab_size must be an integer >= first_layer_vocab_size")
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 2:
        raise ValueError("min_frequency must be an integer >= 2")
    if max_merges is not None and (
        isinstance(max_merges, bool) or not isinstance(max_merges, int) or max_merges < 0
    ):
        raise ValueError("max_merges must be a non-negative integer when supplied")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    train_texts, holdout_texts, source_digest, corpus_audit = _load_corpus(dataset)
    entries = mine_ngram_entries(
        train_texts, min_frequency=min_frequency, max_chars=8,
        max_entries=max(0, first_layer_vocab_size - 260),
    )
    first = HALCTokenizer(entries, allow_unreviewed=True)
    train_sequences = [first.encode(text, add_bos=False, add_eos=False) for text in train_texts]
    holdout_sequences = [first.encode(text, add_bos=False, add_eos=False) for text in holdout_texts]
    merge_budget = total_vocab_size - first.vocab_size
    if max_merges is not None:
        merge_budget = min(merge_budget, max_merges)
    start = time.perf_counter()
    merges = train_pair_bpe(
        train_sequences, base_vocab_size=first.vocab_size,
        max_merges=merge_budget, min_frequency=min_frequency,
    )
    train_seconds = time.perf_counter() - start

    byte_tokens = sum(len(text.encode("utf-8")) for text in holdout_texts)
    first_tokens = 0
    second_tokens = 0
    exact_round_trip = True
    second_sequences: list[list[int]] = []
    for text, first_ids in zip(holdout_texts, holdout_sequences):
        second_ids = apply_merges(first_ids, merges)
        expanded = expand_merges(second_ids, merges)
        exact_round_trip = exact_round_trip and expanded == first_ids
        exact_round_trip = exact_round_trip and first.decode(expanded) == text
        first_tokens += len(first_ids)
        second_tokens += len(second_ids)
        second_sequences.append(second_ids)

    standard_bpe = _train_tokenizers_bpe(train_texts, holdout_texts, 32000, repeats)
    return {
        "schema": "adgi-codeword-bpe-probe-v0.1",
        "status": "diagnostic_only_not_a_100mb_quality_comparison",
        "dataset_sha256": source_digest,
        "corpus_audit": corpus_audit,
        "training_utf8_bytes": sum(len(text.encode("utf-8")) for text in train_texts),
        "holdout_utf8_bytes": byte_tokens,
        "first_layer": {
            "actual_vocab_size": first.vocab_size,
            "token_count": first_tokens,
            "dictionary_sha256": first.dictionary_sha256,
        },
        "second_layer_bpe_on_codeword_ids": {
            "merge_count": len(merges),
            "actual_total_vocab_size": first.vocab_size + len(merges),
            "token_count": second_tokens,
            "train_seconds": train_seconds,
            "exact_round_trip": exact_round_trip,
            "merge_table_sha256": hashlib.sha256(
                json.dumps(merges, separators=(",", ":")).encode("ascii")
            ).hexdigest(),
        },
        "required_four_way_metrics": {
            "T_byte_utf8": byte_tokens,
            "T_codeword_first_layer": first_tokens,
            "T_bpe32k_raw_text": standard_bpe["token_count"],
            "T_bpe_on_codeword": second_tokens,
            "raw_text_bpe_actual_vocab_size": standard_bpe["actual_vocab_size"],
            "raw_text_bpe_reached_32k": standard_bpe["target_vocab_reached"],
        },
        "limitations": [
            "The second BPE merges HALC dense first-layer Token IDs as atomic symbol surrogates; this is not yet the production fixed-length-codeword wire stream.",
            "The second BPE does not merge raw UTF-8 bytes or the textual display spelling of codewords.",
            "All statistics and merges are learned from training text only; holdout is measurement only.",
            "The experiment is lossless lexical tokenization, not semantic understanding.",
            "The first-layer HALC vocabulary is mined diagnostically and is not a reviewed production vocabulary.",
            "A small synthetic corpus cannot support tokenizer superiority claims; the project gate is >=100 MB of qualified, deduplicated, licensed training text, and that gate is necessary but not sufficient.",
            "The four token counts are not physical storage compression ratios; dictionary, merge table, framing and index costs must be reported separately.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=Path("examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json"))
    parser.add_argument("--first-layer-vocab-size", type=int, default=2048)
    parser.add_argument("--total-vocab-size", type=int, default=4096)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-merges", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/codeword_bpe_probe.json"))
    args = parser.parse_args()
    try:
        report = run_probe(
            args.dataset, first_layer_vocab_size=args.first_layer_vocab_size,
            total_vocab_size=args.total_vocab_size, min_frequency=args.min_frequency,
            max_merges=args.max_merges, repeats=args.repeats,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
