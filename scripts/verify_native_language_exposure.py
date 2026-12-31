#!/usr/bin/env python3
"""Fail-closed verification of realized bilingual target-token exposure."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping


def verify_language_exposure_report(
    report: Mapping[str, Any],
    *,
    min_balance_ratio: float = 0.90,
    max_balance_ratio: float = 1.10,
) -> dict[str, Any]:
    if not isinstance(report, Mapping):
        raise TypeError("training report must be a mapping")
    if not (math.isfinite(min_balance_ratio) and math.isfinite(max_balance_ratio)):
        raise ValueError("balance thresholds must be finite")
    if not 0 < min_balance_ratio <= 1 <= max_balance_ratio:
        raise ValueError("balance thresholds must bracket 1.0")

    if report.get("status") != "training_completed":
        raise ValueError("training did not complete")
    corpus = report.get("corpus")
    if not isinstance(corpus, Mapping):
        raise ValueError("training report is missing corpus manifest")
    if corpus.get("language_sampling") != "token_balanced":
        raise ValueError("corpus manifest does not declare token_balanced sampling")

    history = report.get("history")
    completed_epochs = report.get("completed_epochs")
    if (
        isinstance(completed_epochs, bool)
        or not isinstance(completed_epochs, int)
        or completed_epochs <= 0
        or not isinstance(history, list)
        or len(history) != completed_epochs
    ):
        raise ValueError("training history does not cover every completed epoch")

    epoch_results = []
    for expected_epoch, record in enumerate(history, start=1):
        if not isinstance(record, Mapping) or record.get("epoch") != expected_epoch:
            raise ValueError(f"training history is missing epoch {expected_epoch}")
        exposure = record.get("data_exposure")
        if not isinstance(exposure, Mapping):
            raise ValueError(f"epoch {expected_epoch} is missing realized data_exposure")
        if exposure.get("sampler") != "token_balanced":
            raise ValueError(f"epoch {expected_epoch} did not use the token-balanced sampler")
        if exposure.get("expected_zh_en_target_token_balance") is not True:
            raise ValueError(f"epoch {expected_epoch} did not declare bilingual balance")

        if exposure.get("language_exposure_measurement") != "per_token_utf8_byte_attribution_v1":
            raise ValueError(
                f"epoch {expected_epoch} uses a proxy-only language exposure measurement"
            )
        actual = exposure.get("sampled_actual_language_token_contributions")
        if not isinstance(actual, Mapping):
            raise ValueError(f"epoch {expected_epoch} is missing actual per-token language contributions")
        for language in ("zh", "en", "other"):
            amount = actual.get(language)
            if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0:
                raise ValueError(f"epoch {expected_epoch} has invalid actual {language} token contribution")
        zh_tokens, en_tokens = float(actual["zh"]), float(actual["en"])
        if zh_tokens <= 0 or en_tokens <= 0:
            raise ValueError(f"epoch {expected_epoch} has no actual zh/en token contribution")
        ratio = min(zh_tokens, en_tokens) / max(zh_tokens, en_tokens)
        declared_ratio = exposure.get("zh_en_actual_token_contribution_balance_ratio")
        if (
            isinstance(declared_ratio, bool)
            or not isinstance(declared_ratio, (int, float))
            or not math.isfinite(declared_ratio)
            or not math.isclose(float(declared_ratio), ratio, rel_tol=1e-7, abs_tol=1e-7)
        ):
            raise ValueError(f"epoch {expected_epoch} declared actual-language ratio does not match its contributions")
        if not min_balance_ratio <= ratio <= max_balance_ratio:
            raise ValueError(
                f"epoch {expected_epoch} actual zh/en token-contribution ratio {ratio:.6f} "
                f"is outside [{min_balance_ratio:.2f}, {max_balance_ratio:.2f}]"
            )

        dataset_blocks = exposure.get("dataset_block_count_by_language")
        unique_blocks = exposure.get("sampled_unique_block_count_by_language")
        sampled_tokens = exposure.get("sampled_target_tokens_by_block_label_proxy")
        if not all(isinstance(value, Mapping) for value in (dataset_blocks, unique_blocks, sampled_tokens)):
            raise ValueError(f"epoch {expected_epoch} is missing block/token exposure counts")
        for language in ("zh", "en"):
            if dataset_blocks.get(language, 0) <= 0:
                raise ValueError(f"epoch {expected_epoch} has no {language} training blocks")
            if unique_blocks.get(language) != dataset_blocks.get(language):
                raise ValueError(
                    f"epoch {expected_epoch} did not cover every unique {language} block"
                )
            if sampled_tokens.get(language, 0) <= 0:
                raise ValueError(f"epoch {expected_epoch} has no sampled {language} target tokens")

        epoch_results.append({
            "epoch": expected_epoch,
            "zh_en_actual_token_contribution_balance_ratio": float(ratio),
            "sampled_actual_language_token_contributions": dict(actual),
            "samples_drawn": exposure.get("samples_drawn"),
            "dataset_block_count_by_language": dict(dataset_blocks),
            "sampled_unique_block_count_by_language": dict(unique_blocks),
            "sampled_target_tokens_by_block_label_proxy": dict(sampled_tokens),
        })

    return {
        "status": "bilingual_exposure_verified",
        "completed_epochs": completed_epochs,
        "balance_ratio_bounds": [min_balance_ratio, max_balance_ratio],
        "epochs": epoch_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, help="native_pretrain JSON training report")
    parser.add_argument("--min-balance-ratio", type=float, default=0.90)
    parser.add_argument("--max-balance-ratio", type=float, default=1.10)
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    result = verify_language_exposure_report(
        report,
        min_balance_ratio=args.min_balance_ratio,
        max_balance_ratio=args.max_balance_ratio,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
