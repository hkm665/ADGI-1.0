"""Leakage-aware source-to-target transfer matrix for semantic-frame SFT.

This benchmark planner separates task-family generalization from lexical and
semantic-skeleton generalization. It is a split/evaluation contract, not a
model, trainer, or claim of transfer capability.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import defaultdict
from typing import Any, Mapping, Sequence


_REQUIRED = (
    "id", "task_family_id", "scenario_family_id", "template_family_id",
    "semantic_skeleton_id", "lexical_family_id", "text",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _normalized_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


_RESERVED_CONTEXT_KEYS = {
    "target", "gold", "gold_label", "expected", "expected_semantic_frame",
    "answer_key", "reference_answer",
}


def _reject_nested_gold_context(value: Any, path: str = "context") -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if isinstance(key, str) and key.casefold() in _RESERVED_CONTEXT_KEYS:
                raise ValueError(f"{path} contains reserved evaluator/gold field: {key}")
            _reject_nested_gold_context(nested, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _reject_nested_gold_context(nested, f"{path}[{index}]")


def _validate_examples(examples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(examples, Sequence) or isinstance(examples, (str, bytes)) or not examples:
        raise ValueError("transfer examples must be a non-empty sequence")
    rows = []
    ids = set()
    for index, item in enumerate(examples):
        if not isinstance(item, Mapping):
            raise ValueError(f"examples[{index}] must be an object")
        row = dict(item)
        for key in _REQUIRED:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"examples[{index}].{key} must be a non-empty string")
            row[key] = row[key].strip()
        if row["id"] in ids:
            raise ValueError("transfer example IDs must be unique")
        ids.add(row["id"])
        if not isinstance(row.get("target"), Mapping) or not row["target"]:
            raise ValueError(f"examples[{index}].target must be a non-empty object")
        row["target"] = dict(row["target"])
        # The planner must not become an execution-authority training path.
        forbidden = {"capability", "capability_id", "handler", "execute",
                     "execution_result", "side_effect"}
        if forbidden.intersection(row["target"]):
            raise ValueError(f"examples[{index}].target contains execution authority")
        if "context" in row and not isinstance(row["context"], Mapping):
            raise ValueError(f"examples[{index}].context must be an object")
        row["context"] = dict(row.get("context", {}))
        _reject_nested_gold_context(row["context"])
        rows.append(row)
    return rows


class _UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def _leakage_components(rows: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """Join rows sharing scenario/template family, normalized text or target."""
    uf = _UnionFind(len(rows))
    seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        identities = (
            ("scenario", row["scenario_family_id"]),
            ("template", row["template_family_id"]),
            ("text", _normalized_text(row["text"])),
            ("target", _canonical(row["target"])),
        )
        for kind, value in identities:
            key = (kind, value)
            if key in seen:
                uf.union(index, seen[key])
            else:
                seen[key] = index
    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        components[uf.find(index)].append(index)
    return list(components.values())


def build_semantic_transfer_matrix(
    examples: Sequence[Mapping[str, Any]],
    *,
    source_task_families: Sequence[str],
    validation_fraction: float = 0.2,
    seed: int = 17,
) -> dict[str, Any]:
    """Build source-train, source-anchor and unseen-task transfer partitions.

    Target cells are determined only from source-train support:
      - known_structure_new_lexicon
      - new_structure_known_lexicon
      - new_structure_new_lexicon
      - known_structure_known_lexicon (held-out task family, both factors seen)
    """
    rows = _validate_examples(examples)
    if not isinstance(source_task_families, Sequence) or isinstance(source_task_families, (str, bytes)):
        raise ValueError("source_task_families must be a sequence")
    source = {value.strip() for value in source_task_families
              if isinstance(value, str) and value.strip()}
    if not source:
        raise ValueError("at least one source task family is required")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    observed_tasks = {row["task_family_id"] for row in rows}
    if not source <= observed_tasks:
        raise ValueError("source_task_families contains unknown task families")
    target_tasks = observed_tasks - source
    if not target_tasks:
        raise ValueError("at least one unseen target task family is required")

    components = _leakage_components(rows)
    component_by_index = {}
    for component_id, indices in enumerate(components):
        task_families = {rows[i]["task_family_id"] for i in indices}
        if len(task_families) > 1:
            raise ValueError(
                "a leakage component crosses task families; split source/target "
                "task families are not independent"
            )
        for index in indices:
            component_by_index[index] = component_id

    source_components = sorted({
        component_by_index[i] for i, row in enumerate(rows)
        if row["task_family_id"] in source
    })
    if len(source_components) < 2:
        raise ValueError("at least two independent source leakage components are required")
    ranked = sorted(
        source_components,
        key=lambda component_id: hashlib.sha256(
            f"{seed}\0{component_id}\0{rows[components[component_id][0]]['id']}".encode()
        ).digest(),
    )
    holdout_count = max(1, min(len(ranked) - 1, round(len(ranked) * validation_fraction)))
    anchor_components = set(ranked[:holdout_count])
    train_components = set(ranked[holdout_count:])

    source_train = [rows[i] for i in range(len(rows))
                    if rows[i]["task_family_id"] in source
                    and component_by_index[i] in train_components]
    source_anchor = [rows[i] for i in range(len(rows))
                     if rows[i]["task_family_id"] in source
                     and component_by_index[i] in anchor_components]
    if not source_train or not source_anchor:
        raise AssertionError("source split unexpectedly produced an empty partition")

    source_skeletons = {row["semantic_skeleton_id"] for row in source_train}
    source_lexicons = {row["lexical_family_id"] for row in source_train}
    target_eval = []
    for row in rows:
        if row["task_family_id"] not in target_tasks:
            continue
        known_structure = row["semantic_skeleton_id"] in source_skeletons
        known_lexicon = row["lexical_family_id"] in source_lexicons
        if known_structure and known_lexicon:
            cell = "known_structure_known_lexicon"
        elif known_structure:
            cell = "known_structure_new_lexicon"
        elif known_lexicon:
            cell = "new_structure_known_lexicon"
        else:
            cell = "new_structure_new_lexicon"
        target_eval.append({**row, "transfer_cell": cell})

    if not target_eval:
        raise ValueError("target task families produced no evaluation examples")
    train_ids = {row["id"] for row in source_train}
    anchor_ids = {row["id"] for row in source_anchor}
    target_ids = {row["id"] for row in target_eval}
    if train_ids & anchor_ids or train_ids & target_ids or anchor_ids & target_ids:
        raise AssertionError("example ID leakage across transfer partitions")

    # Record family identities so the split can be audited without exposing gold labels.
    manifest = {
        "schema": "adgi-semantic-transfer-matrix-v1",
        "source_dataset_sha256": _digest("\n".join(
            _canonical({k: v for k, v in row.items()}) for row in rows
        )),
        "seed": seed,
        "source_task_families": sorted(source),
        "target_task_families": sorted(target_tasks),
        "source_train_ids": sorted(train_ids),
        "source_anchor_eval_ids": sorted(anchor_ids),
        "target_eval_ids": sorted(target_ids),
        "target_cells": {
            cell: sorted(row["id"] for row in target_eval if row["transfer_cell"] == cell)
            for cell in (
                "known_structure_known_lexicon",
                "known_structure_new_lexicon",
                "new_structure_known_lexicon",
                "new_structure_new_lexicon",
            )
        },
        "leakage_policy": [
            "scenario_family_id and template_family_id are indivisible",
            "NFKC-normalized text duplicates are joined",
            "canonical target duplicates are joined",
            "source and target task families cannot share a leakage component",
            "semantic skeleton and lexical family IDs are transfer factors, not split keys",
        ],
        "gold_labels_in_manifest": False,
    }
    # Keep the model-facing view physically separate from evaluator-side gold.
    target_eval_inputs = [
        {
            "id": row["id"],
            "text": row["text"],
            "context": row["context"],
        }
        for row in target_eval
    ]
    return {
        "manifest": manifest,
        "source_train": source_train,
        "source_anchor_eval": source_anchor,
        "target_eval_inputs": target_eval_inputs,
        "target_eval": target_eval,
    }


def _leaf_values(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        result = {}
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else str(key)
            result.update(_leaf_values(value[key], path))
        return result
    if isinstance(value, list):
        result = {}
        for index, item in enumerate(value):
            path = f"{prefix}[{index}]"
            result.update(_leaf_values(item, path))
        return result
    return {prefix: value}


def score_semantic_transfer_predictions(
    target_eval: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score model predictions against evaluator-side gold targets by transfer cell."""
    expected = {row["id"]: row for row in target_eval}
    if len(expected) != len(target_eval):
        raise ValueError("target evaluation IDs must be unique")
    observed = {}
    for item in predictions:
        if not isinstance(item, Mapping) or not isinstance(item.get("id"), str):
            raise ValueError("each prediction requires a string id")
        if item["id"] in observed:
            raise ValueError("prediction IDs must be unique")
        if item["id"] not in expected:
            raise ValueError("prediction contains an unknown target evaluation ID")
        if not isinstance(item.get("prediction"), Mapping):
            raise ValueError("prediction value must be an object")
        observed[item["id"]] = dict(item["prediction"])
    missing = sorted(set(expected) - set(observed))
    if missing:
        raise ValueError(f"missing predictions for target IDs: {missing}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example_id, row in expected.items():
        gold = dict(row["target"])
        predicted = observed[example_id]
        gold_leaves, predicted_leaves = _leaf_values(gold), _leaf_values(predicted)
        all_paths = set(gold_leaves) | set(predicted_leaves)
        correct_fields = sum(
            path in gold_leaves and path in predicted_leaves
            and _canonical(gold_leaves[path]) == _canonical(predicted_leaves[path])
            for path in all_paths
        )
        grouped[row["transfer_cell"]].append({
            "exact_match": _canonical(gold) == _canonical(predicted),
            "correct_fields": correct_fields,
            "field_count": len(all_paths),
        })

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(items)
        return {
            "example_count": count,
            "exact_match": sum(item["exact_match"] for item in items) / count if count else None,
            "field_accuracy": (
                sum(item["correct_fields"] for item in items)
                / sum(item["field_count"] for item in items)
                if count and sum(item["field_count"] for item in items) else None
            ),
        }

    return {
        "schema": "adgi-semantic-transfer-score-v1",
        "overall": summarize([item for group in grouped.values() for item in group]),
        "by_transfer_cell": {
            cell: summarize(items) for cell, items in sorted(grouped.items())
        },
        "missing_prediction_count": 0,
        "gold_labels_used_only_by_evaluator": True,
        "limitations": [
            "Exact semantic-frame and leaf-field metrics do not measure natural-language answer quality.",
            "Transfer validity is bounded by the curator-supplied task, skeleton and lexical family taxonomy.",
            "A held-out score is not evidence of continual learning or retention unless old-task performance is measured before and after training.",
        ],
    }
