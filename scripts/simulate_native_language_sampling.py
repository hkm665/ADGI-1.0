#!/usr/bin/env python3
"""Simulate one full-coverage bilingual sampler epoch without training a model."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from adgi.native_data import build_text_dataloaders, load_text_documents, split_text_documents
from adgi.native_pretrain import _build_tokenizer_corpus
from adgi.native_tokenizer import ByteBPETokenizer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Prepared JSONL corpus directory/file")
    parser.add_argument("--output", required=True, help="Simulation JSON output path")
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tokenizer-vocab-size", type=int, default=1024)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=200000)
    args = parser.parse_args(argv)

    documents = load_text_documents(args.data)
    train_documents, _ = split_text_documents(
        documents, validation_fraction=args.validation_fraction, seed=args.seed
    )
    tokenizer_samples = _build_tokenizer_corpus(
        train_documents,
        include_context=False,
        max_bytes=args.tokenizer_sample_bytes,
        seed=args.seed,
    )
    tokenizer = ByteBPETokenizer.train(
        tokenizer_samples, vocab_size=args.tokenizer_vocab_size
    )
    train_loader, _validation_loader, manifest = build_text_dataloaders(
        args.data,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        tokenizer=tokenizer,
        language_sampling="token_balanced",
    )
    sampler = train_loader.sampler
    if sampler is None or not hasattr(sampler, "epoch_stats"):
        raise RuntimeError("token_balanced mode did not construct the expected sampler")

    indices = list(sampler)
    stats = sampler.epoch_stats()
    multiplicity = Counter(indices)
    dataset = train_loader.dataset
    contributions = dataset.language_token_contributions
    repeated_indices = [index for index, count in multiplicity.items() if count > 1]
    unique_zh_blocks = sum(item["zh"] > 0 for item in contributions)
    unique_en_blocks = sum(item["en"] > 0 for item in contributions)
    repeated_zh_blocks = sum(contributions[index]["zh"] > 0 for index in repeated_indices)
    repeated_en_blocks = sum(contributions[index]["en"] > 0 for index in repeated_indices)
    replay_by_block_label = Counter()
    for index, count in multiplicity.items():
        if count > 1:
            replay_by_block_label[dataset.language_labels[index]] += count - 1

    actual = stats["sampled_actual_language_token_contributions"]
    ratio = stats["zh_en_actual_token_contribution_balance_ratio"]
    minimum_replayed_zh_blocks = max(1, math.ceil(unique_zh_blocks * 0.25))
    maximum_allowed_block_multiplicity = max(
        16, math.ceil(4 * len(indices) / max(1, len(dataset)))
    )
    replay_diversity_met = (
        repeated_zh_blocks >= minimum_replayed_zh_blocks
        and max(multiplicity.values(), default=0) <= maximum_allowed_block_multiplicity
    )
    result = {
        "schema": "adgi-native-language-sampler-simulation-v1",
        "training_performed": False,
        "corpus_manifest": manifest,
        "sampler_stats": stats,
        "diversity_and_replay": {
            "dataset_blocks": len(dataset),
            "sampled_draws": len(indices),
            "replay_draws": len(indices) - len(dataset),
            "unique_blocks_replayed": len(repeated_indices),
            "max_replay_multiplicity": max(multiplicity.values(), default=0),
            "unique_blocks_with_zh_contribution": unique_zh_blocks,
            "unique_blocks_with_en_contribution": unique_en_blocks,
            "replayed_blocks_with_zh_contribution": repeated_zh_blocks,
            "replayed_blocks_with_en_contribution": repeated_en_blocks,
            "extra_replays_by_majority_block_label": dict(sorted(replay_by_block_label.items())),
        },
        "acceptance": {
            "actual_zh_en_contribution_ratio": ratio,
            "minimum_target_ratio": 0.95,
            "actual_zh_contribution": actual["zh"],
            "actual_en_contribution": actual["en"],
            "all_unique_blocks_covered": sum(stats["sampled_unique_block_count_by_language"].values()) == len(dataset),
            "ratio_target_met": ratio is not None and ratio >= 0.95,
            "minimum_replayed_zh_blocks": minimum_replayed_zh_blocks,
            "maximum_allowed_block_multiplicity": maximum_allowed_block_multiplicity,
            "replay_diversity_met": replay_diversity_met,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["diversity_and_replay"], ensure_ascii=False, indent=2))
    print(json.dumps(result["acceptance"], ensure_ascii=False, indent=2))
    if not result["acceptance"]["all_unique_blocks_covered"]:
        raise SystemExit("sampler simulation did not cover every unique training block")
    if not result["acceptance"]["ratio_target_met"]:
        raise SystemExit("sampler simulation did not meet the 0.95 actual contribution target")
    if not result["acceptance"]["replay_diversity_met"]:
        raise SystemExit("sampler replay concentration failed the diversity acceptance gate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
