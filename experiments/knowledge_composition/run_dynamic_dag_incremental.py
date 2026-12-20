"""Dynamic-DAG incremental recomputation benchmark.

Compares a fresh full evaluation with selective cache invalidation when derived
nodes or dependency edges are added, replaced, or removed. Synthetic prototype only.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def base(value: bool, version: str, status: str = "resolved") -> dict[str, Any]:
    return {"status": status, "value": value if status == "resolved" else None, "version": version}


def derive(node: str, rule: tuple[str, str], left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    if "conflict" in {left["status"], right["status"]}:
        status, value = "conflict", None
    elif left["status"] not in {"resolved", "derived"} or right["status"] not in {"resolved", "derived"}:
        status, value = "unknown", None
    else:
        status, value = "derived", (not left["value"]) or right["value"]
    payload = {"node": node, "rule": list(rule), "status": status, "value": value,
               "dependencies": [left["version"], right["version"]]}
    payload["version"] = digest(payload)
    return payload


class DynamicGraph:
    def __init__(self, rules: dict[str, tuple[str, str]]):
        self.rules = dict(rules)
        self.reverse: dict[str, set[str]] = defaultdict(set)
        self._rebuild_reverse()
        self._check_acyclic()

    def _rebuild_reverse(self):
        self.reverse = defaultdict(set)
        for child, parents in self.rules.items():
            for parent in parents:
                self.reverse[parent].add(child)

    def _check_acyclic(self):
        visiting, visited = set(), set()
        def visit(node):
            if node in visiting:
                raise ValueError("cycle")
            if node in visited:
                return
            visiting.add(node)
            for parent in self.rules.get(node, ()):
                if parent in self.rules:
                    visit(parent)
            visiting.remove(node)
            visited.add(node)
        for node in self.rules:
            visit(node)

    def descendants_including(self, roots: set[str]) -> set[str]:
        found, queue = set(roots), deque(roots)
        while queue:
            parent = queue.popleft()
            for child in self.reverse.get(parent, ()):
                if child not in found:
                    found.add(child)
                    queue.append(child)
        return found

    def set_rule(self, node: str, parents: tuple[str, str]) -> set[str]:
        if node in parents:
            raise ValueError("self dependency")
        old_rules = dict(self.rules)
        self.rules[node] = tuple(parents)
        self._rebuild_reverse()
        try:
            self._check_acyclic()
        except Exception:
            self.rules = old_rules
            self._rebuild_reverse()
            raise
        return self.descendants_including({node})

    def remove_rule(self, node: str) -> set[str]:
        if node not in self.rules:
            raise KeyError(node)
        del self.rules[node]
        self._rebuild_reverse()
        return self.descendants_including({node})


class Incremental:
    def __init__(self, graph: DynamicGraph):
        self.graph = graph
        self.cache: dict[str, dict[str, Any]] = {}
        self.computed = 0

    def update(self, bases: dict[str, dict[str, Any]], changed_bases: set[str] = None,
               changed_structure: set[str] = None):
        roots = set(changed_bases or ()) | set(changed_structure or ())
        invalidated = self.graph.descendants_including(roots) if roots else set()
        for node in invalidated:
            self.cache.pop(node, None)

        def evaluate(node):
            if node not in self.graph.rules:
                if node not in bases:
                    raise KeyError(f"missing base state: {node}")
                return bases[node]
            if node not in self.cache:
                left, right = self.graph.rules[node]
                self.cache[node] = derive(node, (left, right), evaluate(left), evaluate(right))
                self.computed += 1
            return self.cache[node]

        for node in self.graph.rules:
            evaluate(node)
        return dict(self.cache), len(invalidated)


def full(graph: DynamicGraph, bases: dict[str, dict[str, Any]]):
    memo, count = {}, 0
    def evaluate(node):
        nonlocal count
        if node not in graph.rules:
            if node not in bases:
                raise KeyError(f"missing base state: {node}")
            return bases[node]
        if node not in memo:
            left, right = graph.rules[node]
            memo[node] = derive(node, (left, right), evaluate(left), evaluate(right))
            count += 1
        return memo[node]
    for node in graph.rules:
        evaluate(node)
    return memo, count


def equivalent(incremental, fresh, graph):
    return all(incremental.get(node) == fresh.get(node) for node in graph.rules)


def run():
    checks = []
    rules = {"B": ("A", "X"), "C": ("A", "Y"), "D": ("B", "C"),
             "E": ("D", "Z"), "G": ("C", "W")}
    bases = {name: base(i % 2 == 0, f"{name}-v1")
             for i, name in enumerate(["A", "X", "Y", "Z", "W", "Q", "R"])}
    graph = DynamicGraph(rules)
    inc = Incremental(graph)

    fresh, _ = full(graph, bases)
    cached, _ = inc.update(bases, changed_bases=set(bases))
    checks.append({"name": "initial cache equals full evaluation",
                   "passed": equivalent(cached, fresh, graph)})

    # Add a new derived node consuming existing premises; then attach it downstream.
    affected = graph.set_rule("H", ("Q", "R"))
    fresh, _ = full(graph, bases)
    cached, invalidated = inc.update(bases, changed_structure={"H"})
    checks.append({"name": "add derived node and compute it",
                   "passed": equivalent(cached, fresh, graph) and "H" in cached,
                   "detail": {"invalidated": invalidated, "affected_includes_H": "H" in affected}})
    graph.set_rule("F", ("H", "A"))
    fresh, _ = full(graph, bases)
    cached, invalidated = inc.update(bases, changed_structure={"F"})
    checks.append({"name": "attach new node to existing graph",
                   "passed": equivalent(cached, fresh, graph) and "F" in cached,
                   "detail": {"invalidated": invalidated}})

    # Replace an existing dependency edge; descendants must be recomputed.
    graph.set_rule("C", ("Q", "Y"))
    fresh, _ = full(graph, bases)
    cached, invalidated = inc.update(bases, changed_structure={"C"})
    checks.append({"name": "replace dependency edge and invalidate downstream cone",
                   "passed": equivalent(cached, fresh, graph)
                   and cached["C"]["version"] == fresh["C"]["version"],
                   "detail": {"invalidated": invalidated}})

    # Remove a derived definition: node becomes a supplied base, descendants remain.
    bases["B"] = base(False, "B-promoted-base-v2")
    graph.remove_rule("B")
    fresh, _ = full(graph, bases)
    cached, invalidated = inc.update(bases, changed_structure={"B"})
    checks.append({"name": "remove derived rule and promote node to base",
                   "passed": equivalent(cached, fresh, graph) and "B" not in cached,
                   "detail": {"invalidated": invalidated}})

    # Simultaneous evidence and topology edits, including a shared descendant.
    bases["A"] = base(False, "A-v2")
    bases["Q"] = base(True, "Q-v2")
    graph.set_rule("G", ("A", "Q"))
    graph.set_rule("J", ("G", "F"))
    fresh, _ = full(graph, bases)
    cached, invalidated = inc.update(bases, changed_bases={"A", "Q"},
                                     changed_structure={"G", "J"})
    checks.append({"name": "combined base and graph edits match full recomputation",
                   "passed": equivalent(cached, fresh, graph),
                   "detail": {"invalidated": invalidated}})

    # Reject a cycle and prove graph plus cache-visible state remain correct.
    before_rules = dict(graph.rules)
    rejected = False
    try:
        graph.set_rule("A", ("J", "X"))
    except ValueError:
        rejected = True
    fresh, _ = full(graph, bases)
    cached, invalidated = inc.update(bases)
    checks.append({"name": "cyclic edit rejected atomically without corrupting cached state",
                   "passed": rejected and graph.rules == before_rules and invalidated == 0
                   and equivalent(cached, fresh, graph)})

    # No-op after structural edits must not trigger recomputation.
    before = inc.computed
    cached, invalidated = inc.update(bases)
    checks.append({"name": "no-op after graph edits reuses all cache entries",
                   "passed": invalidated == 0 and inc.computed == before
                   and equivalent(cached, fresh, graph)})

    result = {"experiment": "dynamic_dag_incremental_recomputation",
              "status": "passed" if all(x["passed"] for x in checks) else "failed",
              "passed_checks": sum(x["passed"] for x in checks), "total_checks": len(checks),
              "checks": checks,
              "assurance_boundary": (
                  "Finite synthetic in-memory DAG; explicit invalidation calls; no concurrent writers, "
                  "persistent storage, transaction protocol, or production ADGI integration.")}
    out = ROOT / "artifacts/knowledge_composition/dynamic_dag_incremental.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if result["status"] != "passed":
        raise RuntimeError(json.dumps([x for x in checks if not x["passed"]], ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
