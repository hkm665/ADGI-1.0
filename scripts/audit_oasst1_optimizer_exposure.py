#!/usr/bin/env python3
"""Audit real Native pair-aware DataLoader exposure at optimizer-update boundaries.

This is a data-pipeline audit only: it does not instantiate a model, compute gradients,
or update weights. Point --source at the approved OASST1 JSONL export on the runner.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
import sys

# Running a script by path puts scripts/ rather than the repository root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adgi.native_data import build_text_dataloaders


def gini(values):
    values = sorted(float(value) for value in values if value > 0)
    if not values:
        return 0.0
    total = sum(values)
    n = len(values)
    return (2.0 * sum((i + 1) * value for i, value in enumerate(values))
            / (n * total) - (n + 1) / n)


def count_distribution(counter, *, value_name):
    values = sorted(int(value) for value in counter.values())
    if not values:
        return {"unique_dialogues": 0, "total": 0, "min": 0, "p50": 0,
                "p90": 0, "p95": 0, "p99": 0, "max": 0, "top_20": []}
    def percentile(fraction):
        index = max(0, math.ceil(len(values) * fraction) - 1)
        return values[index]
    return {
        "unique_dialogues": len(values),
        "total": sum(values),
        "min": values[0],
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": values[-1],
        "top_20": [
            {"dialogue_id": key, value_name: value}
            for key, value in sorted(counter.items(), key=lambda item: (-item[1], str(item[0])))[:20]
        ],
    }


def concentration(counter):
    values = sorted(counter.values(), reverse=True)
    total = sum(values)
    if not total:
        return {"unique_dialogues": 0, "gini": 0.0, "top_1pct_share": 0.0,
                "top_10pct_share": 0.0, "top_20": []}
    def share(fraction):
        count = max(1, math.ceil(len(values) * fraction))
        return sum(values[:count]) / total
    return {
        "unique_dialogues": len(counter),
        "gini": gini(values),
        "top_1pct_share": share(0.01),
        "top_10pct_share": share(0.10),
        "top_20": [{"dialogue_id": key, "supervised_tokens": value}
                   for key, value in sorted(counter.items(), key=lambda item: (-item[1], str(item[0])))[:20]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="OASST1 message-span JSONL")
    parser.add_argument("--output", required=True, help="Output JSON report path")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--dialogue-history-cap", type=int, default=256)
    parser.add_argument("--dialogue-continuation-context-cap", type=int, default=128)
    parser.add_argument("--language-sampling", choices=("none", "token_balanced"),
                        default="none")
    args = parser.parse_args()
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps must be >= 1")

    train_loader, validation_loader, manifest = build_text_dataloaders(
        args.source,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        pair_aware_dialogue=True,
        dialogue_history_cap=args.dialogue_history_cap,
        dialogue_continuation_context_cap=args.dialogue_continuation_context_cap,
        language_sampling=args.language_sampling,
    )

    all_dialogue_tokens = Counter()
    dialogue_window_counts = Counter()
    dialogue_turns = {}
    window_target_counts = Counter()
    user_original_token_counts = Counter()
    user_retained_token_counts = Counter()
    user_truncated_windows = 0
    windows_with_long_user = 0
    dialogue_update_presence = Counter()
    update_rows = []
    pending = Counter()
    pending_batches = 0
    batch_count = 0
    supervised_tokens = 0
    update_index = 0

    def close_update(partial):
        nonlocal update_index, pending, pending_batches
        if not pending:
            return
        update_index += 1
        tokens = sum(pending.values())
        update_rows.append({
            "update": update_index,
            "microbatch_count": pending_batches,
            "partial_accumulation": partial,
            "supervised_target_tokens": tokens,
            "dialogue_count": len(pending),
            "top_10_dialogue_token_share": (
                sum(v for _, v in pending.most_common(
                    max(1, math.ceil(len(pending) * 0.10)))) / tokens
            ),
        })
        dialogue_update_presence.update({dialogue_id: 1 for dialogue_id in pending})
        pending = Counter()
        pending_batches = 0

    for batch in train_loader:
        batch_count += 1
        provenance = batch.get("data_provenance")
        if not isinstance(provenance, (list, tuple)):
            raise ValueError(f"batch {batch_count}: missing data_provenance")
        shifted_targets = int((batch["labels"][:, 1:] != -100).sum().item())
        batch_sources = Counter()
        for item in provenance:
            dialogue_id = item.get("dialogue_id")
            count = item.get("supervised_target_tokens")
            if not isinstance(dialogue_id, str) or not dialogue_id:
                raise ValueError(f"batch {batch_count}: invalid dialogue_id")
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError(f"batch {batch_count}: invalid supervised_target_tokens")
            turn_index = item.get("turn_index")
            if isinstance(turn_index, bool) or not isinstance(turn_index, int) or turn_index < 0:
                raise ValueError(f"batch {batch_count}: invalid turn_index")
            user_original = item.get("user_tokens_original")
            user_retained = item.get("user_tokens_retained")
            user_truncated = item.get("user_truncated")
            for name, value in (("user_tokens_original", user_original),
                                ("user_tokens_retained", user_retained)):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"batch {batch_count}: invalid {name}")
            if not isinstance(user_truncated, bool) or user_retained > user_original:
                raise ValueError(f"batch {batch_count}: invalid user truncation metadata")
            window_target_counts[count] += 1
            user_original_token_counts[user_original] += 1
            user_retained_token_counts[user_retained] += 1
            user_truncated_windows += int(user_truncated)
            windows_with_long_user += int(user_original > args.max_seq_len // 2)
            batch_sources[dialogue_id] += count
            dialogue_window_counts[dialogue_id] += 1
            dialogue_turns.setdefault(dialogue_id, set()).add(turn_index)
        if sum(batch_sources.values()) != shifted_targets:
            raise ValueError(
                f"batch {batch_count}: provenance={sum(batch_sources.values())} "
                f"but shifted labels={shifted_targets}"
            )
        all_dialogue_tokens.update(batch_sources)
        pending.update(batch_sources)
        pending_batches += 1
        supervised_tokens += shifted_targets
        if pending_batches == args.gradient_accumulation_steps:
            close_update(False)
    if pending:
        close_update(True)

    validation_docs = len(validation_loader.dataset)
    dialogue_structure_rows = [
        {
            "dialogue_id": dialogue_id,
            "window_count": windows,
            "assistant_turn_count": len(dialogue_turns.get(dialogue_id, set())),
            "supervised_target_tokens": all_dialogue_tokens[dialogue_id],
            "tokens_per_window": all_dialogue_tokens[dialogue_id] / windows,
            "windows_per_assistant_turn": (
                windows / len(dialogue_turns[dialogue_id])
                if dialogue_turns.get(dialogue_id) else 0.0
            ),
        }
        for dialogue_id, windows in dialogue_window_counts.items()
    ]
    dialogue_structure_rows.sort(
        key=lambda row: (-row["window_count"], row["dialogue_id"])
    )
    report = {
        "schema": "adgi-native-optimizer-exposure-audit-v1",
        "audit_type": "data_loader_and_accumulation_simulation_no_training",
        "source": str(Path(args.source)),
        "config": {
            "batch_size": args.batch_size,
            "max_seq_len": args.max_seq_len,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "dialogue_history_cap": args.dialogue_history_cap,
            "dialogue_continuation_context_cap": args.dialogue_continuation_context_cap,
            "language_sampling": args.language_sampling,
        },
        "manifest": manifest,
        "counts": {
            "train_windows": len(train_loader.dataset),
            "validation_windows": validation_docs,
            "train_batches": batch_count,
            "optimizer_updates_simulated": update_index,
            "partial_accumulation_updates": sum(
                1 for row in update_rows if row["partial_accumulation"]),
            "supervised_target_tokens": supervised_tokens,
            "update_rows": len(update_rows),
        },
        "dialogue_exposure": concentration(all_dialogue_tokens),
        "dialogue_window_exposure": count_distribution(
            dialogue_window_counts, value_name="window_count"
        ),
        "window_target_token_distribution": {
            "windows": sum(window_target_counts.values()),
            "target_tokens": sum(count * frequency for count, frequency in window_target_counts.items()),
            "min": min(window_target_counts) if window_target_counts else 0,
            "p50": next((count for count in sorted(window_target_counts)
                         if sum(freq for value, freq in window_target_counts.items() if value <= count)
                         >= math.ceil(sum(window_target_counts.values()) * 0.50)), 0),
            "p90": next((count for count in sorted(window_target_counts)
                         if sum(freq for value, freq in window_target_counts.items() if value <= count)
                         >= math.ceil(sum(window_target_counts.values()) * 0.90)), 0),
            "p99": next((count for count in sorted(window_target_counts)
                         if sum(freq for value, freq in window_target_counts.items() if value <= count)
                         >= math.ceil(sum(window_target_counts.values()) * 0.99)), 0),
            "max": max(window_target_counts) if window_target_counts else 0,
            "windows_at_most_1": sum(freq for count, freq in window_target_counts.items() if count <= 1),
            "windows_at_most_4": sum(freq for count, freq in window_target_counts.items() if count <= 4),
            "windows_at_most_16": sum(freq for count, freq in window_target_counts.items() if count <= 16),
            "windows_at_most_64": sum(freq for count, freq in window_target_counts.items() if count <= 64),
        },
        "user_context_window_diagnostics": {
            "windows_with_truncated_user": user_truncated_windows,
            "windows_with_user_over_half_seq_len": windows_with_long_user,
            "original_user_tokens": count_distribution(
                user_original_token_counts, value_name="window_count"
            ),
            "retained_user_tokens": count_distribution(
                user_retained_token_counts, value_name="window_count"
            ),
        },
        "dialogue_structure": {
            "assistant_turn_count_distribution": count_distribution(
                {key: len(value) for key, value in dialogue_turns.items()},
                value_name="assistant_turn_count",
            ),
            "top_20_by_window_count": dialogue_structure_rows[:20],
        },
        "dialogue_update_presence": concentration(dialogue_update_presence),
        "per_update": update_rows,
        "limitations": [
            "No model forward/backward, optimizer step, or weight update was executed.",
            "Token attribution is exposure accounting, not per-dialogue gradient attribution.",
            "One DataLoader epoch is audited; multi-epoch replay requires separate aggregation.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
