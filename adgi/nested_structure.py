"""Nested span structure induction with explicit parent-child supervision.

This module is deliberately separate from the flat BIO learner. It accepts a
laminar tree of labelled spans, learns span/parent compatibility scores from
annotated examples, and decodes a maximum-scoring nested forest. It does not
infer syntax trees from flat spans or claim open-domain parsing.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import unicodedata
from typing import Any


class NestedStructureError(ValueError):
    pass


MAX_TEXT_LENGTH = 256


def _char_kind(ch: str) -> str:
    if ch.isdigit(): return "digit"
    if "\u4e00" <= ch <= "\u9fff": return "cjk"
    if ch.isspace(): return "space"
    if unicodedata.category(ch).startswith("P"): return "punct"
    if ch.isascii() and ch.isalpha(): return "latin"
    return "other"


def validate_tree_example(row: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"]:
        raise NestedStructureError("each example requires non-empty text")
    nodes = row.get("nodes")
    if not isinstance(nodes, list):
        raise NestedStructureError("each example requires nodes; flat spans are not accepted as a tree")
    n = len(row["text"])
    if n > MAX_TEXT_LENGTH:
        raise NestedStructureError(f"text length exceeds the nested decoder limit ({MAX_TEXT_LENGTH})")
    by_id: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(nodes):
        if not isinstance(raw, dict): raise NestedStructureError(f"node {index} must be an object")
        node_id = str(raw.get("id", ""))
        label = raw.get("label")
        start, end = raw.get("start"), raw.get("end")
        if not node_id or node_id in by_id: raise NestedStructureError("node IDs must be non-empty and unique")
        if not isinstance(label, str) or not label.strip(): raise NestedStructureError("node label must be non-empty")
        if type(start) is not int or type(end) is not int or start < 0 or end <= start or end > n:
            raise NestedStructureError(f"invalid offsets for node {node_id}")
        parent = raw.get("parent_id")
        if parent is not None: parent = str(parent)
        by_id[node_id] = {"id": node_id, "label": label, "start": start, "end": end, "parent_id": parent}
    for node in by_id.values():
        parent_id = node["parent_id"]
        if parent_id is None: continue
        if parent_id not in by_id: raise NestedStructureError(f"unknown parent_id {parent_id}")
        parent = by_id[parent_id]
        if not (parent["start"] <= node["start"] and node["end"] <= parent["end"]
                and (parent["start"], parent["end"]) != (node["start"], node["end"])):
            raise NestedStructureError("child spans must be strictly contained in parent spans")
    children: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for node in by_id.values(): children[node["parent_id"]].append(node)
    for siblings in children.values():
        siblings.sort(key=lambda x: (x["start"], x["end"], x["label"]))
        for left, right in zip(siblings, siblings[1:]):
            if left["end"] > right["start"]:
                raise NestedStructureError("siblings may not overlap; crossing spans are not a tree")
    # Strictly decreasing containment prevents parent cycles, but verify reachability too.
    for node in by_id.values():
        seen = set(); current = node
        while current["parent_id"] is not None:
            if current["id"] in seen: raise NestedStructureError("parent cycle detected")
            seen.add(current["id"]); current = by_id[current["parent_id"]]
    return {"id": str(row.get("id", "")), "text": row["text"], "nodes": list(by_id.values()),
            "construction": str(row.get("construction", "unspecified"))}


def _node_features(text: str, start: int, end: int, label: str, parent_label: str, parent_span: tuple | None = None) -> list[str]:
    span = text[start:end]
    left = text[start - 1] if start else "<BOS>"
    right = text[end] if end < len(text) else "<EOS>"
    first, last = span[0], span[-1]
    length = end - start
    bucket = "1" if length == 1 else "2" if length == 2 else "3-4" if length <= 4 else "5-8" if length <= 8 else "9+"
    parent_start, parent_end = (parent_span[0], parent_span[1]) if parent_span else (0, len(text))
    parent_length = max(1, parent_end - parent_start)
    rel_start = (start - parent_start) / parent_length
    rel_end = (end - parent_start) / parent_length
    def pos_bucket(value):
        return "edge_start" if value <= 0.05 else "early" if value < 0.35 else "middle" if value < 0.65 else "late" if value < 0.95 else "edge_end"
    relative = [f"rel_start|{pos_bucket(rel_start)}|{label}", f"rel_end|{pos_bucket(rel_end)}|{label}",
                f"starts_with_parent|{int(start == parent_start)}|{label}",
                f"ends_with_parent|{int(end == parent_end)}|{label}",
                f"parent_span_len|{min(parent_length, 16)}|{label}"]
    return [f"bias|{label}", f"parent|{parent_label}|{label}", f"len|{bucket}|{label}",
            f"first|{first}|{label}", f"last|{last}|{label}", f"left|{left}|{label}",
            f"right|{right}|{label}", f"kind_first|{_char_kind(first)}|{label}",
            f"kind_last|{_char_kind(last)}|{label}", f"surface|{span}|{label}",
            f"prefix|{span[:2]}|{label}", f"suffix|{span[-2:]}|{label}",
            f"parent_surface|{parent_label}|{span[:2]}|{label}"] + relative


def _gold_nodes(row: dict[str, Any]) -> list[dict[str, Any]]:
    by_id = {node["id"]: node for node in row["nodes"]}
    out = []
    for node in row["nodes"]:
        parent = by_id.get(node["parent_id"]) if node["parent_id"] is not None else None
        out.append({**node, "parent_label": parent["label"] if parent else "ROOT",
                    "parent_span": (parent["start"], parent["end"], parent["label"]) if parent else None})
    return out


def _decode_tree(text: str, labels: list[str], weights: dict[str, dict[str, float]], max_span_length: int) -> list[dict[str, Any]]:
    n = len(text)
    def score(a: int, b: int, label: str, parent_label: str, parent_span: tuple[int, int]) -> float:
        return sum(weights.get(feature, {}).get(label, 0.0)
                   for feature in _node_features(text, a, b, label, parent_label, parent_span))

    @lru_cache(maxsize=None)
    def forest(a: int, b: int, parent_label: str) -> tuple[float, tuple[tuple[int, int, str, tuple], ...]]:
        # Return best non-overlapping child forest within [a,b); every child is
        # strictly smaller than its parent, so recursion is well-founded.
        @lru_cache(maxsize=None)
        def from_pos(pos: int):
            if pos >= b: return (0.0, ())
            best_score, best_nodes = from_pos(pos + 1)  # leave this character uncovered
            upper = min(b, pos + max_span_length)
            for end in range(pos + 1, upper + 1):
                if parent_label != "ROOT" and pos == a and end == b: continue
                for label in labels:
                    own = score(pos, end, label, parent_label, (a, b))
                    child_score, child_nodes = forest(pos, end, label)
                    tail_score, tail_nodes = from_pos(end)
                    total = own + child_score + tail_score
                    if total > best_score + 1e-12:
                        nested = ((pos, end, label, child_nodes),) + tail_nodes
                        best_score, best_nodes = total, nested
            return best_score, best_nodes
        return from_pos(a)

    _, nested = forest(0, n, "ROOT")
    output: list[dict[str, Any]] = []
    def emit(items, parent_id=None):
        for start, end, label, children in items:
            node_id = f"n{len(output):04d}"
            output.append({"id": node_id, "parent_id": parent_id, "start": start, "end": end,
                           "label": label, "text": text[start:end]})
            emit(children, node_id)
    emit(nested)
    return output


def _signature(nodes: list[dict[str, Any]]) -> set[tuple]:
    by_id = {n["id"]: n for n in nodes}
    result = set()
    for node in nodes:
        parent = by_id.get(node.get("parent_id")) if node.get("parent_id") else None
        parent_key = (parent["start"], parent["end"], parent["label"]) if parent else None
        result.add((node["start"], node["end"], node["label"], parent_key))
    return result


def train_nested_structure_model(dataset: dict[str, Any], *, epochs: int = 12,
                                 max_span_length: int = 16) -> dict[str, Any]:
    if not isinstance(dataset, dict): raise NestedStructureError("dataset must be an object")
    training_raw, holdout_raw = dataset.get("training"), dataset.get("holdout")
    if not isinstance(training_raw, list) or not training_raw: raise NestedStructureError("training must be non-empty")
    if not isinstance(holdout_raw, list): raise NestedStructureError("holdout must be a list (possibly empty)")
    training = [validate_tree_example(row) for row in training_raw]
    holdout = [validate_tree_example(row) for row in holdout_raw]
    train_ids = [r["id"] for r in training]; hold_ids = [r["id"] for r in holdout]
    if len(set(train_ids)) != len(train_ids) or len(set(hold_ids)) != len(hold_ids):
        raise NestedStructureError("example IDs must be unique within each split")
    if set(train_ids) & set(hold_ids): raise NestedStructureError("training and holdout IDs must be disjoint")
    if type(epochs) is not int or not 1 <= epochs <= 100: raise NestedStructureError("epochs must be in 1..100")
    if type(max_span_length) is not int or not 1 <= max_span_length <= 64: raise NestedStructureError("max_span_length must be in 1..64")
    if not any(node["parent_id"] is not None for row in training for node in row["nodes"]):
        raise NestedStructureError("training must contain explicit parent-child edges; flat spans are not nested supervision")
    labels = sorted({node["label"] for row in training for node in row["nodes"]})
    if not labels: raise NestedStructureError("training treebank contains no nodes")
    weights: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    stamps: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    step = 0
    for _ in range(epochs):
        for row in training:
            step += 1
            predicted = _decode_tree(row["text"], labels, weights, max_span_length)
            gold_nodes = _gold_nodes(row)
            pred_nodes = _gold_nodes({"text": row["text"], "nodes": predicted}) if predicted else []
            gold_set, pred_set = _signature(gold_nodes), _signature(pred_nodes)
            if gold_set == pred_set: continue
            gold_by = {(n["start"], n["end"], n["label"], n["parent_span"]): n for n in gold_nodes}
            pred_by = {(n["start"], n["end"], n["label"], n["parent_span"]): n for n in pred_nodes}
            for key, direction in [(k, 1.0) for k in gold_set - pred_set] + [(k, -1.0) for k in pred_set - gold_set]:
                node = gold_by[key] if key in gold_by else pred_by[key]
                for feature in _node_features(row["text"], node["start"], node["end"], node["label"], node["parent_label"], node["parent_span"]):
                    last = stamps[feature][node["label"]]
                    totals[feature][node["label"]] += (step - last) * weights[feature][node["label"]]
                    stamps[feature][node["label"]] = step
                    weights[feature][node["label"]] += direction
    averaged = {}
    for feature, by_label in weights.items():
        averaged[feature] = {}
        for label, value in by_label.items():
            total = totals[feature][label] + (step - stamps[feature][label]) * value
            if total: averaged[feature][label] = total / max(step, 1)
    model = {"schema_version": 1, "method": "supervised nested-span perceptron with laminar interval decoding",
             "labels": labels, "weights": averaged, "epochs": epochs, "max_span_length": max_span_length,
             "training_ids": train_ids, "holdout_ids": hold_ids,
             "training_tree_nodes": sum(len(r["nodes"]) for r in training),
             "training_examples": len(training),
             "supervision": "explicit parent_id treebank; flat BIO spans are not silently promoted to nested trees",
             "claim_scope": "bounded nested span structure induction; not open-domain Chinese syntax parsing"}
    model["fingerprint"] = hashlib.sha256(json.dumps(model, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    cases = []
    for row in holdout:
        predicted = _decode_tree(row["text"], labels, averaged, max_span_length)
        gold_sig = _signature(_gold_nodes(row)); pred_sig = _signature(_gold_nodes({"text": row["text"], "nodes": predicted}) if predicted else [])
        cases.append({"id": row["id"], "text": row["text"], "gold_nodes": len(gold_sig),
                      "predicted_nodes": len(pred_sig), "exact_tree": gold_sig == pred_sig,
                      "true_positive": len(gold_sig & pred_sig), "false_positive": len(pred_sig - gold_sig),
                      "false_negative": len(gold_sig - pred_sig), "predicted": predicted})
    tp = sum(c["true_positive"] for c in cases); fp = sum(c["false_positive"] for c in cases); fn = sum(c["false_negative"] for c in cases)
    precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0
    model["evaluation"] = {"holdout_examples": len(cases), "tree_exact_match": sum(c["exact_tree"] for c in cases) / len(cases) if cases else None,
                           "node_precision": precision, "node_recall": recall,
                           "node_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                           "cases": cases, "holdout_used_for_learning": False}
    model["limitations"] = ["Requires explicit nested parent-child annotation.",
                            "Training labels and span features are finite and data-dependent.",
                            "No POS tagger, pretrained model, or external treebank is used.",
                            "A successful parse of this benchmark does not establish open-domain language understanding."]
    return model


def parse_nested_structure(text: str, model: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(text, str) or not text: raise NestedStructureError("text must be non-empty")
    if len(text) > MAX_TEXT_LENGTH: raise NestedStructureError(f"text length exceeds the nested decoder limit ({MAX_TEXT_LENGTH})")
    if not isinstance(model, dict) or model.get("schema_version") != 1 or not isinstance(model.get("weights"), dict):
        raise NestedStructureError("invalid nested structure model")
    nodes = _decode_tree(text, model.get("labels", []), model["weights"], model.get("max_span_length", 16))
    return {"status": "conditional" if nodes else "unknown", "text": text, "nodes": nodes,
            "structure": "nested_span_tree", "model_fingerprint": model.get("fingerprint"),
            "claim_scope": model.get("claim_scope", "bounded nested span structure induction")}
