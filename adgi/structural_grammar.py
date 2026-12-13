"""Unsupervised repeated-subsequence grammar induction (Re-Pair style).

Learns binary reusable chunks from token sequences only. No spans, labels, POS,
parse trees, or gold structures are accepted during training. Parsing a new
sequence matches induced chunks and composes them into a laminar forest.
This is a bounded compression-based structure learner, not a general parser.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
from typing import Any


class StructuralGrammarError(ValueError):
    pass


def _validate_sequences(rows: Any, field: str) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise StructuralGrammarError(f"{field} must be a non-empty list")
    result = []
    ids = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise StructuralGrammarError(f"{field}[{i}] requires a non-empty string id")
        if row["id"] in ids:
            raise StructuralGrammarError(f"duplicate {field} id: {row['id']}")
        ids.add(row["id"])
        tokens = row.get("tokens")
        if not isinstance(tokens, list) or not tokens or any(not isinstance(t, str) or not t for t in tokens):
            raise StructuralGrammarError(f"{field}[{i}].tokens must be a non-empty list of non-empty strings")
        if len(tokens) > 256:
            raise StructuralGrammarError("sequence exceeds 256 tokens")
        if any(t.startswith("__ADGI_NONTERMINAL_") for t in tokens):
            raise StructuralGrammarError("tokens may not use the reserved induced-nonterminal namespace")
        result.append({"id": row["id"], "tokens": list(tokens)})
    return result


def _expand(symbol: str, rules: dict[str, tuple[str, str]], cache: dict[str, tuple[str, ...]], limit: int, depth: int = 0) -> tuple[str, ...]:
    if depth > 128:
        raise StructuralGrammarError("induced grammar dependency depth exceeds 128")
    if symbol not in rules:
        return (symbol,)
    if symbol in cache:
        return cache[symbol]
    left, right = rules[symbol]
    value = _expand(left, rules, cache, limit, depth + 1) + _expand(right, rules, cache, limit, depth + 1)
    if len(value) > limit:
        raise StructuralGrammarError("induced rule expansion exceeds configured token limit")
    cache[symbol] = value
    return value


def induce_repair_grammar(dataset: dict[str, Any], *, max_rules: int = 256,
                          min_frequency: int = 2, max_expansion_tokens: int = 128) -> dict[str, Any]:
    """Induce repeated binary chunks from raw token sequences; no gold fields read."""
    if not isinstance(dataset, dict):
        raise StructuralGrammarError("dataset must be an object")
    training = _validate_sequences(dataset.get("training"), "training")
    holdout_raw = dataset.get("holdout", [])
    if not isinstance(holdout_raw, list):
        raise StructuralGrammarError("holdout must be a list")
    # Deliberately discard all holdout annotations during induction.
    holdout = _validate_sequences([{"id": r.get("id"), "tokens": r.get("tokens")} for r in holdout_raw], "holdout") if holdout_raw else []
    train_ids = {r["id"] for r in training}
    if train_ids & {r["id"] for r in holdout}:
        raise StructuralGrammarError("training and holdout IDs must be disjoint")
    if type(max_rules) is not int or not 0 <= max_rules <= 4096:
        raise StructuralGrammarError("max_rules must be in 0..4096")
    if type(min_frequency) is not int or min_frequency < 2:
        raise StructuralGrammarError("min_frequency must be >= 2")
    if type(max_expansion_tokens) is not int or not 1 <= max_expansion_tokens <= 4096:
        raise StructuralGrammarError("max_expansion_tokens must be in 1..4096")

    sequences: list[list[str]] = [list(row["tokens"]) for row in training]
    rules: dict[str, tuple[str, str]] = {}
    rule_stats = []
    while len(rules) < max_rules:
        counts: Counter[tuple[str, str]] = Counter()
        for seq in sequences:
            counts.update(zip(seq, seq[1:]))
        if not counts:
            break
        best_count = max(counts.values())
        if best_count < min_frequency:
            break
        # Stable tie break independent of dict/hash iteration order.
        top_pairs = {p for p, count in counts.items() if count == best_count}
        pair = next((p for seq in sequences for p in zip(seq, seq[1:]) if p in top_pairs))
        name = f"__ADGI_NONTERMINAL_{len(rules) + 1:04d}__"
        rules[name] = pair
        replaced = 0
        updated = []
        for seq in sequences:
            out = []
            i = 0
            while i < len(seq):
                if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                    out.append(name); i += 2; replaced += 1
                else:
                    out.append(seq[i]); i += 1
            updated.append(out)
        sequences = updated
        rule_stats.append({"rule": name, "pair": list(pair), "frequency": best_count, "replacements": replaced})

    expansions: dict[str, tuple[str, ...]] = {}
    for name in rules:
        _expand(name, rules, expansions, max_expansion_tokens)
    model = {"schema_version": 1, "method": "Re-Pair-style unsupervised repeated-digram grammar induction",
             "rules": {k: list(v) for k, v in rules.items()},
             "rule_stats": rule_stats, "expansions": {k: list(v) for k, v in expansions.items()},
             "training_ids": [r["id"] for r in training], "training_examples": len(training),
             "holdout_ids": [r["id"] for r in holdout], "holdout_used_for_learning": False,
             "training_supervision": "raw token sequences only; span/label/tree fields are ignored",
             "claim_scope": "reusable repeated-subsequence discovery and bounded compositional chunk parsing",
             "limitations": ["Learns repeated surface chunks, not semantic categories or arbitrary CFG rules.",
                             "Requires externally supplied token sequences; Chinese segmentation is not solved here.",
                             "No evidence of open-domain syntax or semantic understanding."]}
    model["fingerprint"] = hashlib.sha256(json.dumps(model, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return model


def _validated_model_rules(model: dict[str, Any]) -> tuple[dict[str, tuple[str, str]], dict[str, tuple[str, ...]]]:
    if not isinstance(model, dict) or model.get("schema_version") != 1 or not isinstance(model.get("rules"), dict):
        raise StructuralGrammarError("invalid induced grammar model")
    rules: dict[str, tuple[str, str]] = {}
    for name, pair in model["rules"].items():
        if not isinstance(name, str) or not name or not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(x, str) or not x for x in pair):
            raise StructuralGrammarError("grammar rules must map names to two non-empty symbols")
        rules[name] = (pair[0], pair[1])
    if len(rules) > 4096:
        raise StructuralGrammarError("grammar model exceeds rule limit")
    cache: dict[str, tuple[str, ...]] = {}
    visiting: set[str] = set()
    def expand(symbol: str) -> tuple[str, ...]:
        if symbol not in rules: return (symbol,)
        if symbol in cache: return cache[symbol]
        if symbol in visiting: raise StructuralGrammarError("cyclic grammar rule dependency")
        if len(visiting) >= 128: raise StructuralGrammarError("grammar dependency depth exceeds 128")
        visiting.add(symbol)
        left, right = rules[symbol]
        value = expand(left) + expand(right)
        visiting.remove(symbol)
        if len(value) > 4096: raise StructuralGrammarError("grammar expansion exceeds hard limit")
        cache[symbol] = value
        return value
    for name in rules: expand(name)
    supplied = model.get("expansions")
    if not isinstance(supplied, dict): raise StructuralGrammarError("model expansions must be an object")
    normalized = {name: tuple(value) for name, value in supplied.items()
                  if isinstance(name, str) and isinstance(value, list) and all(isinstance(t, str) for t in value)}
    if set(normalized) != set(rules) or any(normalized[k] != cache[k] for k in rules):
        raise StructuralGrammarError("model expansions do not match grammar rules")
    supplied_fingerprint = model.get("fingerprint")
    if not isinstance(supplied_fingerprint, str):
        raise StructuralGrammarError("model fingerprint is required")
    payload = dict(model); payload.pop("fingerprint", None)
    expected = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if supplied_fingerprint != expected:
        raise StructuralGrammarError("model fingerprint mismatch")
    return rules, cache


def _rule_depth(symbol: str, rules: dict[str, tuple[str, str]], memo: dict[str, int]) -> int:
    if symbol not in rules: return 0
    if symbol not in memo:
        a, b = rules[symbol]
        memo[symbol] = 1 + max(_rule_depth(a, rules, memo), _rule_depth(b, rules, memo))
    return memo[symbol]


def parse_with_induced_grammar(tokens: list[str], model: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(tokens, list) or not tokens or any(not isinstance(t, str) or not t for t in tokens):
        raise StructuralGrammarError("tokens must be a non-empty list of non-empty strings")
    if len(tokens) > 256:
        raise StructuralGrammarError("sequence exceeds 256 tokens")
    rules, expansions = _validated_model_rules(model)
    # Build every rule occurrence. The rule itself becomes a node; its two
    # nonterminal children are recursively materialized at their exact offsets.
    candidates: dict[int, list[tuple[int, str]]] = {}
    for rule, phrase in expansions.items():
        width = len(phrase)
        if not width or width > len(tokens): continue
        for start in range(0, len(tokens) - width + 1):
            if tuple(tokens[start:start + width]) == phrase:
                candidates.setdefault(start, []).append((start + width, rule))
    depth_cache: dict[str, int] = {}

    def materialize(rule: str, start: int) -> dict[str, Any]:
        left, right = rules[rule]
        left_tokens = expansions.get(left, (left,))
        mid = start + len(left_tokens)
        children = []
        if left in rules: children.append(materialize(left, start))
        if right in rules: children.append(materialize(right, mid))
        return {"label": rule, "start": start, "end": start + len(expansions[rule]), "children": children}

    # Select a non-overlapping top-level forest maximizing covered tokens,
    # then learned depth, then fewer arbitrary chunks (deterministic tie-break).
    n = len(tokens)
    @lru_cache(maxsize=None)
    def best(pos: int):
        if pos >= n: return (0, 0, ())
        covered, depth, nodes = best(pos + 1)
        best_value = (covered, depth, nodes)
        for end, rule in candidates.get(pos, []):
            tail = best(end)
            width = end - pos
            score = (width + tail[0], _rule_depth(rule, rules, depth_cache) + tail[1],
                     ((pos, end, rule),) + tail[2])
            if score[:2] > best_value[:2]: best_value = score
        return best_value
    _, _, chosen = best(0)
    roots = []
    for start, end, rule in chosen:
        roots.append(materialize(rule, start))
    nodes = []
    def emit(node: dict[str, Any], parent_id: str | None = None):
        node_id = f"g{len(nodes):04d}"
        nodes.append({"id": node_id, "parent_id": parent_id, "start": node["start"], "end": node["end"],
                      "label": node["label"], "tokens": tokens[node["start"]:node["end"]]})
        for child in node["children"]: emit(child, node_id)
    for root in roots: emit(root)
    return {"status": "conditional" if nodes else "unknown", "tokens": list(tokens), "nodes": nodes,
            "structure": "induced_chunk_forest", "model_fingerprint": model.get("fingerprint"),
            "covered_token_ratio": sum(n["end"] - n["start"] for n in roots) / len(tokens),
            "claim_scope": model.get("claim_scope")}


def evaluate_structural_generalization(dataset: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    """Evaluate induced constituent spans against heldout-only gold span annotations."""
    rows = dataset.get("holdout") if isinstance(dataset, dict) else None
    if not isinstance(rows, list) or not rows:
        raise StructuralGrammarError("evaluation requires a non-empty holdout with gold_spans")
    tp = fp = fn = exact = 0
    cases = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("gold_spans"), list):
            raise StructuralGrammarError("each holdout row requires gold_spans")
        parsed = parse_with_induced_grammar(row["tokens"], model)
        if isinstance(row.get("gold_nodes"), list):
            gold_by_id = {n["id"]: n for n in row["gold_nodes"]}
            if len(gold_by_id) != len(row["gold_nodes"]):
                raise StructuralGrammarError("gold node IDs must be unique")
            gold = set()
            for node in row["gold_nodes"]:
                start, end = node.get("start"), node.get("end")
                if type(start) is not int or type(end) is not int or start < 0 or end <= start or end > len(row["tokens"]):
                    raise StructuralGrammarError("gold node offsets are invalid")
                parent = gold_by_id.get(node.get("parent_id")) if node.get("parent_id") else None
                if node.get("parent_id") and parent is None:
                    raise StructuralGrammarError("gold node references an unknown parent")
                if parent and not (parent["start"] <= start < end <= parent["end"]):
                    raise StructuralGrammarError("gold parent-child spans are not strictly nested")
                parent_key = (parent["start"], parent["end"]) if parent else None
                gold.add((start, end, parent_key))
            pred_by_id = {n["id"]: n for n in parsed["nodes"]}
            pred = set()
            for node in parsed["nodes"]:
                parent = pred_by_id.get(node.get("parent_id")) if node.get("parent_id") else None
                parent_key = (parent["start"], parent["end"]) if parent else None
                pred.add((node["start"], node["end"], parent_key))
        else:
            gold = {(s["start"], s["end"], None) for s in row["gold_spans"]}
            pred = {(s["start"], s["end"], None) for s in parsed["nodes"]}
        ctp, cfp, cfn = len(gold & pred), len(pred - gold), len(gold - pred)
        tp += ctp; fp += cfp; fn += cfn
        is_exact = gold == pred
        exact += int(is_exact)
        cases.append({"id": row["id"], "exact": is_exact, "gold_nodes": len(gold), "predicted_nodes": len(pred),
                      "true_positive": ctp, "false_positive": cfp, "false_negative": cfn,
                      "covered_token_ratio": parsed["covered_token_ratio"], "predicted": parsed["nodes"]})
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"examples": len(cases), "span_precision": precision, "span_recall": recall,
            "span_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "exact_structure": exact / len(cases), "tree_edges_included": any(isinstance(r.get("gold_nodes"), list) for r in rows), "cases": cases,
            "gold_used_for_learning": False, "interpretation": "bounded heldout structural generalization; not natural-language understanding"}
