"""Exposure accounting for dialogue-window sampling policies.

This is an audit utility only. It does not change the training sampler.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence


def audit_dialogue_window_exposure(windows: Sequence[dict]) -> dict:
    """Compare per-window, per-target-token, and equal-dialogue exposure.

    The token-weighted view matches the native trainer's target-token
    normalization within a gradient-accumulation group. Equal-dialogue
    exposure is a counterfactual reference policy, not the current trainer.
    """
    if not isinstance(windows, (list, tuple)) or not windows:
        raise ValueError("windows must be a non-empty sequence")
    grouped: dict[str, dict[str, int]] = defaultdict(
        lambda: {"windows": 0, "target_tokens": 0}
    )
    for index, row in enumerate(windows):
        if not isinstance(row, dict):
            raise TypeError(f"window {index} must be a dict")
        dialogue_ids = row.get("dialogue_id")
        target_counts = row.get("supervised_target_tokens")
        if not isinstance(dialogue_ids, (list, tuple)) or len(dialogue_ids) != 1:
            raise ValueError(f"window {index} must contain one dialogue_id")
        if not isinstance(dialogue_ids[0], str) or not dialogue_ids[0].strip():
            raise ValueError(f"window {index} has an invalid dialogue_id")
        if not isinstance(target_counts, (list, tuple)) or len(target_counts) != 1:
            raise ValueError(f"window {index} must contain one supervised_target_tokens")
        count = target_counts[0]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"window {index} target token count must be positive")
        labels = row.get("labels")
        if not isinstance(labels, (list, tuple)) or sum(
            label != -100 for label in labels[1:]
        ) != count:
            raise ValueError(f"window {index} target count disagrees with shifted labels")
        item = grouped[dialogue_ids[0]]
        item["windows"] += 1
        item["target_tokens"] += count

    dialogue_count = len(grouped)
    total_windows = sum(item["windows"] for item in grouped.values())
    total_targets = sum(item["target_tokens"] for item in grouped.values())
    rows = []
    for dialogue_id in sorted(grouped):
        item = grouped[dialogue_id]
        rows.append({
            "dialogue_id": dialogue_id,
            "windows": item["windows"],
            "target_tokens": item["target_tokens"],
            "window_sampling_share": item["windows"] / total_windows,
            "target_token_share": item["target_tokens"] / total_targets,
            "equal_dialogue_share": 1.0 / dialogue_count,
            "windows_per_dialogue": item["windows"],
        })
    window_shares = [row["window_sampling_share"] for row in rows]
    token_shares = [row["target_token_share"] for row in rows]
    return {
        "dialogue_count": dialogue_count,
        "window_count": total_windows,
        "supervised_target_tokens": total_targets,
        "dialogues": rows,
        "max_to_min_window_share_ratio": max(window_shares) / min(window_shares),
        "max_to_min_target_token_share_ratio": max(token_shares) / min(token_shares),
        "target_token_effective_dialogue_count": 1.0 / sum(x * x for x in token_shares),
        "equal_dialogue_effective_count": float(dialogue_count),
        "interpretation": (
            "Token shares describe target-token exposure, not optimizer-step "
            "frequency. Equal-dialogue shares are a counterfactual sampler."
        ),
    }
