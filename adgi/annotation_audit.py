"""Read-only annotation dataset audit for leakage, structure and coverage."""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Any
from .nested_structure import validate_tree_example, NestedStructureError


class AnnotationAuditError(ValueError):
    pass


def audit_annotation_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(dataset, dict):
        raise AnnotationAuditError("dataset must be an object")
    split_names = [name for name in ("training", "validation", "holdout") if name in dataset]
    if "training" not in split_names or "holdout" not in split_names:
        raise AnnotationAuditError("dataset must include training and holdout splits")
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    id_locations: dict[str, list[str]] = defaultdict(list)
    text_locations: dict[str, list[str]] = defaultdict(list)
    invalid: list[dict[str, Any]] = []
    duplicate_spans = 0
    label_counts = Counter()
    construction_counts = Counter()
    construction_labels: dict[str, Counter] = defaultdict(Counter)
    skeleton_counts = Counter()
    train_chars: set[str] = set()
    holdout_chars: set[str] = set()
    holdout_char_count = 0
    holdout_oov_char_count = 0
    total_chars = 0
    total_spans = 0
    nested_examples = 0
    flat_examples = 0
    for split in split_names:
        rows = dataset.get(split)
        if not isinstance(rows, list):
            raise AnnotationAuditError(f"{split} must be a list")
        rows_by_split[split] = rows
        for index, row in enumerate(rows):
            location = f"{split}[{index}]"
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                invalid.append({"location": location, "issue": "missing_or_invalid_id"})
                continue
            if not isinstance(row.get("text"), str) or not row["text"]:
                invalid.append({"location": location, "id": row["id"], "issue": "missing_or_empty_text"})
                continue
            id_locations[row["id"]].append(split)
            text_locations[row["text"]].append(split)
            total_chars += len(row["text"])
            if split == "training": train_chars.update(row["text"])
            if split == "holdout":
                holdout_chars.update(row["text"])
                holdout_char_count += len(row["text"])
            construction = str(row.get("construction", row.get("structure", "unspecified")))
            construction_counts[(split, construction)] += 1
            skeleton = row.get("skeleton_id")
            if skeleton is not None:
                if not isinstance(skeleton, str) or not skeleton.strip():
                    invalid.append({"location": location, "id": row["id"], "issue": "invalid_skeleton_id"})
                else:
                    skeleton_counts[(split, skeleton)] += 1
            if isinstance(row.get("nodes"), list):
                try:
                    tree = validate_tree_example(row)
                    nested_examples += 1 if any(node["parent_id"] is not None for node in tree["nodes"]) else 0
                    flat_examples += 0 if any(node["parent_id"] is not None for node in tree["nodes"]) else 1
                    for node in tree["nodes"]:
                        label_counts[(split, node["label"])] += 1
                        construction_labels[(split, construction)][node["label"]] += 1
                        total_spans += 1
                except NestedStructureError as exc:
                    invalid.append({"location": location, "id": row["id"], "issue": "invalid_nested_tree", "detail": str(exc)})
                continue
            spans = row.get("spans")
            if not isinstance(spans, list):
                invalid.append({"location": location, "id": row["id"], "issue": "spans_must_be_list"})
                continue
            occupied = set(); seen = set()
            for span_index, span in enumerate(spans):
                if not isinstance(span, dict):
                    invalid.append({"location": location, "id": row["id"], "span_index": span_index, "issue": "span_must_be_object"})
                    continue
                start, end, label = span.get("start"), span.get("end"), span.get("label")
                if type(start) is not int or type(end) is not int or start < 0 or end <= start or end > len(row["text"]) or not isinstance(label, str) or not label.strip():
                    invalid.append({"location": location, "id": row["id"], "span_index": span_index, "issue": "invalid_span_boundary_or_label"})
                    continue
                key = (start, end, label)
                if key in seen: duplicate_spans += 1
                seen.add(key)
                if any(position in occupied for position in range(start, end)):
                    invalid.append({"location": location, "id": row["id"], "span_index": span_index, "issue": "overlapping_flat_spans"})
                occupied.update(range(start, end))
                label_counts[(split, label)] += 1
                construction_labels[(split, construction)][label] += 1
                total_spans += 1
            flat_examples += 1
    duplicate_ids = {key: values for key, values in id_locations.items() if len(values) > 1}
    duplicate_texts_within_split = {key: values for key, values in text_locations.items() if len(values) > 1 and len(set(values)) == 1}
    cross_split_texts = {key: values for key, values in text_locations.items() if len(set(values)) > 1}
    train_labels = {label for (split, label), count in label_counts.items() if split == "training" and count}
    hold_labels = {label for (split, label), count in label_counts.items() if split == "holdout" and count}
    holdout_only_labels = sorted(hold_labels - train_labels)
    holdout_oov_char_count = sum(ch not in train_chars for row in rows_by_split.get("holdout", []) if isinstance(row, dict) and isinstance(row.get("text"), str) for ch in row["text"])
    fixed_ids = dataset.get("fixed_oov_ids", [])
    fixed_oov_issues = []
    if not isinstance(fixed_ids, list) or any(not isinstance(item, str) for item in fixed_ids) or len(set(fixed_ids)) != len(fixed_ids):
        fixed_oov_issues.append("fixed_oov_ids_must_be_unique_string_list")
        fixed_ids = []
    holdout_by_id = {row.get("id"): row for row in rows_by_split.get("holdout", []) if isinstance(row, dict)}
    missing_fixed = sorted(set(fixed_ids) - set(holdout_by_id))
    if missing_fixed: fixed_oov_issues.append("fixed_oov_ids_missing_from_holdout")
    fixed_skeletons = {holdout_by_id[item].get("skeleton_id") for item in fixed_ids if item in holdout_by_id}
    train_skeletons = {row.get("skeleton_id") for row in rows_by_split.get("training", []) if isinstance(row, dict)}
    leaked_fixed = sorted(str(item) for item in fixed_skeletons & train_skeletons if item is not None)
    if any(holdout_by_id[item].get("skeleton_id") is None for item in fixed_ids if item in holdout_by_id):
        fixed_oov_issues.append("fixed_oov_rows_require_skeleton_id")
    if leaked_fixed: fixed_oov_issues.append("fixed_oov_skeletons_overlap_training")
    minimum_unique = dataset.get("min_fixed_oov_unique_skeletons", 1)
    if type(minimum_unique) is not int or minimum_unique < 1:
        fixed_oov_issues.append("min_fixed_oov_unique_skeletons_must_be_positive_integer")
    elif fixed_ids and len({item for item in fixed_skeletons if item is not None}) < minimum_unique:
        fixed_oov_issues.append("fixed_oov_unique_skeleton_count_below_minimum")
    provenance = str(dataset.get("provenance", "unspecified"))
    provenance_lower = provenance.lower()
    explicitly_synthetic = any(token in provenance_lower for token in ("programmatically generated", "synthetic", "not human-annotated", "not human annotated"))
    human_annotation_status = "explicitly_not_human_annotated" if explicitly_synthetic else ("declared_human_annotated" if "human" in provenance_lower and "annotated" in provenance_lower else "unknown")
    cross_split_ids = {key: values for key, values in duplicate_ids.items() if len(set(values)) > 1}
    blocking = bool(invalid or duplicate_ids or duplicate_texts_within_split or cross_split_texts or duplicate_spans or fixed_oov_issues or explicitly_synthetic)
    release_readiness = "blocked" if blocking else "conditional_review_required"
    split_summary = {split: {"examples": len(rows),
                             "unique_ids": len({row.get("id") for row in rows if isinstance(row, dict)}),
                             "label_counts": {label: count for (sp, label), count in label_counts.items() if sp == split},
                             "construction_counts": {construction: count for (sp, construction), count in construction_counts.items() if sp == split},
                             "label_counts_by_construction": {construction: dict(counts) for (sp, construction), counts in construction_labels.items() if sp == split},
                             "unique_skeletons": len({row.get("skeleton_id") for row in rows if isinstance(row, dict) and row.get("skeleton_id")})}
                     for split, rows in rows_by_split.items()}
    return {"schema_version": 1, "status": "audit_completed", "release_readiness": release_readiness,
            "provenance": provenance, "human_annotation_status": human_annotation_status,
            "split_summary": split_summary,
            "totals": {"examples": sum(len(rows) for rows in rows_by_split.values()), "characters": total_chars,
                       "spans": total_spans, "unique_training_characters": len(train_chars),
                       "holdout_unique_character_oov_rate": sum(ch not in train_chars for ch in holdout_chars) / len(holdout_chars) if holdout_chars else None,
                       "holdout_character_occurrence_oov_rate": holdout_oov_char_count / holdout_char_count if holdout_char_count else None,
                       "nested_examples": nested_examples, "flat_or_unstructured_examples": flat_examples},
            "integrity": {"invalid_annotation_count": len(invalid), "invalid_annotations": invalid[:100],
                          "duplicate_ids": duplicate_ids, "duplicate_texts_within_split_count": len(duplicate_texts_within_split),
                          "cross_split_exact_text_leakage": cross_split_texts,
                          "duplicate_span_count": duplicate_spans, "holdout_only_labels": holdout_only_labels,
                          "fixed_oov_issues": fixed_oov_issues, "fixed_oov_example_count": len(fixed_ids),
                          "fixed_oov_unique_skeletons": len({item for item in fixed_skeletons if item is not None}),
                          "fixed_oov_leaked_skeletons": leaked_fixed},
            "limitations": ["This audit checks annotation structure and split integrity, not whether labels are semantically correct.",
                            "No inter-annotator agreement can be computed unless independent annotator outputs are supplied.",
                            "A declared human-annotation provenance is not independently authenticated.",
                            "High label coverage or low leakage does not establish representativeness or real-world generalization."]}
