"""Document-disjoint evaluation of ADGI context prototypes on labeled contexts.

Input is JSONL, one occurrence per line:
{
  "document_id": "doc-001",
  "expression": "bank",
  "code": 1073741834,
  "sense_id": "financial_institution",
  "context_text": "She deposited the cheque at the bank.",
  "context_vector": [0.1, 0.2, ...]
}

Vectors must be exported from a frozen parent/context encoder. The evaluator
never trains on validation/test documents. This is a retrieval probe, not
end-to-end language-model evaluation.

Run from repository root:
  python experiments/adgi_model_output/evaluate_context_prototypes_jsonl.py \
    --input path/to/occurrences.jsonl --output context-prototype-results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from adgi.natural_language_model_interface import ContextPrototypeBank


REQUIRED_FIELDS = {
    "document_id", "expression", "code", "sense_id", "context_vector"
}


def _normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", value).strip()


def load_jsonl(path: Path) -> List[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"line {line_number}: each JSONL row must be an object")
            missing = REQUIRED_FIELDS - item.keys()
            if missing:
                raise ValueError(f"line {line_number}: missing fields {sorted(missing)}")
            if not isinstance(item["document_id"], str) or not item["document_id"].strip():
                raise ValueError(f"line {line_number}: document_id must be non-empty text")
            if not isinstance(item["expression"], str) or not item["expression"].strip():
                raise ValueError(f"line {line_number}: expression must be non-empty text")
            if not isinstance(item["sense_id"], str) or not item["sense_id"].strip():
                raise ValueError(f"line {line_number}: sense_id must be non-empty text")
            if "language" in item and (
                not isinstance(item["language"], str) or not item["language"].strip()
            ):
                raise ValueError(f"line {line_number}: language must be non-empty text when supplied")
            if isinstance(item["code"], bool) or not isinstance(item["code"], int):
                raise ValueError(f"line {line_number}: code must be an integer ADGI code")
            vector = item["context_vector"]
            if not isinstance(vector, list) or not vector:
                raise ValueError(f"line {line_number}: context_vector must be a non-empty list")
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in vector):
                raise ValueError(f"line {line_number}: context_vector must contain finite numbers")
            if "context_text" in item and not isinstance(item["context_text"], str):
                raise ValueError(f"line {line_number}: context_text must be text when supplied")
            if "split" in item and (
                not isinstance(item["split"], str)
                or item["split"] not in {"train", "validation", "test"}
            ):
                raise ValueError(f"line {line_number}: split must be train, validation, or test")
            records.append(item)
    if not records:
        raise ValueError("input contains no occurrence records")
    dimensions = {len(row["context_vector"]) for row in records}
    if len(dimensions) != 1:
        raise ValueError(f"context-vector dimensions differ: {sorted(dimensions)}")

    code_to_expression: Dict[int, Tuple[str, str]] = {}
    expression_to_code: Dict[Tuple[str, str], int] = {}
    for row in records:
        code = row["code"]
        language = row.get("language", "und").strip().casefold()
        expression = _normalize_text(row["expression"])
        expression_key = (language, expression)
        if code in code_to_expression and code_to_expression[code] != expression_key:
            raise ValueError(f"ADGI code {code} maps to multiple language/expression pairs")
        if expression_key in expression_to_code and expression_to_code[expression_key] != code:
            raise ValueError(f"language/expression pair {expression_key!r} maps to multiple ADGI codes")
        code_to_expression[code] = expression_key
        expression_to_code[expression_key] = code
    return records


def document_split(records: Sequence[dict], seed: int = 17,
                   train_fraction: float = 0.70,
                   validation_fraction: float = 0.15):
    """Split by whole document, honoring an explicit curator-provided split.

    If any row contains 'split', every row must contain it and each document
    must belong to exactly one partition. Otherwise use deterministic hashing.
    """
    document_ids = sorted({row["document_id"] for row in records})
    if len(document_ids) < 3:
        raise ValueError("at least three distinct documents are required for document-disjoint splits")
    explicit = ["split" in row for row in records]
    if any(explicit) and not all(explicit):
        raise ValueError("split must be supplied on every row or on none")

    if all(explicit):
        assignments = {}
        for row in records:
            document_id, split = row["document_id"], row["split"]
            previous = assignments.setdefault(document_id, split)
            if previous != split:
                raise ValueError(
                    f"document {document_id!r} is assigned to multiple splits"
                )
    else:
        if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
            raise ValueError("split fractions must be between zero and one")
        if train_fraction + validation_fraction >= 1:
            raise ValueError("train_fraction + validation_fraction must be below one")
        assignments = {}
        for document_id in document_ids:
            digest = hashlib.sha256(f"{seed}\\0{document_id}".encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:8], "big") / float(2**64)
            if bucket < train_fraction:
                split = "train"
            elif bucket < train_fraction + validation_fraction:
                split = "validation"
            else:
                split = "test"
            assignments[document_id] = split

    split_documents = {
        name: {doc for doc, assigned in assignments.items() if assigned == name}
        for name in ("train", "validation", "test")
    }
    empty = [name for name, docs in split_documents.items() if not docs]
    if empty:
        raise ValueError(
            f"document split has empty partitions {empty}; add documents or adjust split assignments"
        )
    partitions = {
        name: [row for row in records if assignments[row["document_id"]] == name]
        for name in ("train", "validation", "test")
    }

    # Exact normalized sentence duplicates across partitions are direct leakage.
    text_owner = {}
    for split, rows_ in partitions.items():
        for row in rows_:
            sentence = _normalize_text(row.get("context_text", ""))
            if not sentence:
                continue
            previous = text_owner.setdefault(sentence, split)
            if previous != split:
                raise ValueError(
                    "identical normalized context_text occurs across "
                    f"{previous} and {split} partitions"
                )
    return partitions, split_documents


def _similarity(query: torch.Tensor, candidates: torch.Tensor, metric: str):
    if metric == "dot":
        return query @ candidates.T
    if metric == "cosine":
        return F.normalize(query, dim=-1) @ F.normalize(candidates, dim=-1).T
    raise ValueError(f"unknown similarity metric: {metric}")


def _macro_f1(gold: Sequence[str], predicted: Sequence[str]) -> float:
    labels = sorted(set(gold) | set(predicted))
    scores = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        denominator = 2 * tp + fp + fn
        scores.append((2 * tp / denominator) if denominator else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def _evaluate_expression(train_rows: Sequence[dict], test_rows: Sequence[dict],
                         k: int, metric: str, d_model: int):
    code = train_rows[0]["code"]
    if any(row["code"] != code for row in list(train_rows) + list(test_rows)):
        raise ValueError("one expression group contains multiple ADGI codes")
    train_vectors = torch.tensor([row["context_vector"] for row in train_rows], dtype=torch.float32)
    test_vectors = torch.tensor([row["context_vector"] for row in test_rows], dtype=torch.float32)
    bank = ContextPrototypeBank([code], d_model=d_model, max_prototypes=k)
    bank.set_code_prototypes(code, train_vectors)
    prototypes = bank.prototypes[0, bank.prototype_mask[0]].detach().cpu()
    if prototypes.shape[0] == 0:
        raise RuntimeError(f"no prototypes selected for expression code {code}")

    # Assign each prototype a training-only sense label by majority vote among
    # its nearest training occurrences. Ties are broken lexicographically.
    assignment_scores = _similarity(train_vectors, prototypes, "cosine")
    nearest_prototype = assignment_scores.argmax(-1)
    prototype_labels = []
    for index in range(prototypes.shape[0]):
        labels = [
            row["sense_id"] for row, nearest in zip(train_rows, nearest_prototype.tolist())
            if nearest == index
        ]
        if not labels:
            nearest_train = _similarity(prototypes[index:index + 1], train_vectors, "cosine").argmax(-1).item()
            labels = [train_rows[nearest_train]["sense_id"]]
        counts = Counter(labels)
        prototype_labels.append(sorted(counts, key=lambda label: (-counts[label], label))[0])

    predicted_indices = _similarity(test_vectors, prototypes, metric).argmax(-1).tolist()
    gold = [row["sense_id"] for row in test_rows]
    predicted = [prototype_labels[index] for index in predicted_indices]
    majority_counts = Counter(row["sense_id"] for row in train_rows)
    majority_label = sorted(majority_counts, key=lambda label: (-majority_counts[label], label))[0]
    majority_predictions = [majority_label] * len(gold)
    return {
        "code": code,
        "expression": train_rows[0]["expression"],
        "K_requested": k,
        "K_stored": int(prototypes.shape[0]),
        "metric": metric,
        "occurrences_train": len(train_rows),
        "occurrences_test": len(test_rows),
        "accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold),
        "macro_f1": _macro_f1(gold, predicted),
        "majority_baseline_accuracy": sum(a == b for a, b in zip(gold, majority_predictions)) / len(gold),
        "majority_baseline_macro_f1": _macro_f1(gold, majority_predictions),
        "gold_sense_counts": dict(sorted(Counter(gold).items())),
        "predicted_sense_counts": dict(sorted(Counter(predicted).items())),
        "prototype_vector_storage_bytes_fp32": int(prototypes.numel() * 4),
        "similarity_multiply_accumulates_per_query": int(prototypes.shape[0] * d_model),
    }


def evaluate(records: Sequence[dict], seed: int = 17,
             prototype_counts: Iterable[int] = (1, 2, 4)):
    prototype_counts = list(prototype_counts)
    if not prototype_counts or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in prototype_counts):
        raise ValueError("prototype_counts must contain positive integers")
    partitions, split_documents = document_split(records, seed=seed)
    train_by_code: Dict[int, List[dict]] = defaultdict(list)
    test_by_code: Dict[int, List[dict]] = defaultdict(list)
    for row in partitions["train"]:
        train_by_code[row["code"]].append(row)
    for row in partitions["test"]:
        test_by_code[row["code"]].append(row)

    eligible_codes = sorted(set(train_by_code) & set(test_by_code))
    if not eligible_codes:
        raise ValueError("no ADGI expression code occurs in both train and test documents")
    rows = []
    skipped = []
    for code in sorted(set(train_by_code) | set(test_by_code)):
        if code not in train_by_code or code not in test_by_code:
            skipped.append({"code": code, "reason": "missing_train_or_test_occurrences"})
            continue
        train_senses = {row["sense_id"] for row in train_by_code[code]}
        test_senses = {row["sense_id"] for row in test_by_code[code]}
        unseen = sorted(test_senses - train_senses)
        if unseen:
            skipped.append({"code": code, "reason": "test_contains_unseen_senses", "senses": unseen})
            continue
        if len(train_senses) < 2:
            skipped.append({"code": code, "reason": "fewer_than_two_training_senses"})
            continue
        for k in prototype_counts:
            for metric in ("dot", "cosine"):
                rows.append(_evaluate_expression(
                    train_by_code[code], test_by_code[code], int(k), metric,
                    len(train_by_code[code][0]["context_vector"])
                ))
    if not rows:
        raise ValueError("no eligible polysemous expression groups remain after leakage/sense checks")
    aggregate = []
    grouped_results: Dict[Tuple[int, str], List[dict]] = defaultdict(list)
    for result in rows:
        grouped_results[(result["K_requested"], result["metric"])].append(result)
    for (k, metric), group in sorted(grouped_results.items()):
        aggregate.append({
            "K_requested": k,
            "metric": metric,
            "expression_groups": len(group),
            "mean_expression_accuracy": sum(row["accuracy"] for row in group) / len(group),
            "mean_expression_macro_f1": sum(row["macro_f1"] for row in group) / len(group),
            "mean_majority_baseline_accuracy": sum(row["majority_baseline_accuracy"] for row in group) / len(group),
            "mean_majority_baseline_macro_f1": sum(row["majority_baseline_macro_f1"] for row in group) / len(group),
        })
    return {
        "benchmark": "document_disjoint_context_prototype_retrieval_probe",
        "seed": seed,
        "split_document_counts": {name: len(docs) for name, docs in split_documents.items()},
        "split_occurrence_counts": {name: len(rows_) for name, rows_ in partitions.items()},
        "document_leakage": False,
        "split_method": "explicit_document_assignment" if all("split" in row for row in records) else "sha256_document_hash",
        "split_sense_counts": {
            name: {
                str(code): dict(sorted(Counter(row["sense_id"] for row in rows_ if row["code"] == code).items()))
                for code in sorted({row["code"] for row in rows_})
            }
            for name, rows_ in partitions.items()
        },
        "expression_groups_evaluated": len({row["code"] for row in rows}),
        "aggregate_by_K_and_metric": aggregate,
        "results": rows,
        "skipped_expression_groups": skipped,
        "limitations": [
            "Context vectors must be exported by a frozen encoder; this does not evaluate end-to-end ADGI training.",
            "Prototype labels are assigned from training occurrences only; this is a retrieval probe, not a generative language-model metric.",
            "The validation partition is reserved for later hyperparameter selection and is not used in this initial score.",
            "Results are meaningful only when the sense inventory and context annotations are independently reviewed.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    records = load_jsonl(args.input)
    result = evaluate(records, seed=args.seed, prototype_counts=args.k)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
