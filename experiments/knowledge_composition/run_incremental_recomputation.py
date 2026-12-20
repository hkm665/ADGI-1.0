"""Measure correctness and recomputation cost of incremental derived-state updates.

This is an isolated benchmark prototype. It compares a full DAG evaluation against
reverse-dependency invalidation plus selective recomputation over deterministic,
synthetic Boolean implication rules.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def derive(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    if "conflict" in {left["status"], right["status"]}:
        status, value = "conflict", None
    elif left["status"] not in {"resolved", "derived"} or right["status"] not in {"resolved", "derived"}:
        status, value = "unknown", None
    else:
        status, value = "derived", (not left["value"]) or right["value"]
    out = {"status": status, "value": value,
           "dependencies": [left["version"], right["version"]]}
    out["version"] = digest(out)
    return out


class Graph:
    def __init__(self, rules: dict[str, tuple[str, str]]):
        self.rules = dict(rules)
        self.reverse: dict[str, set[str]] = defaultdict(set)
        for node, (left, right) in self.rules.items():
            self.reverse[left].add(node)
            self.reverse[right].add(node)
        self._check_acyclic()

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

    def full(self, bases: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], int]:
        memo: dict[str, dict[str, Any]] = {}
        count = 0
        def evaluate(node):
            nonlocal count
            if node in memo:
                return memo[node]
            if node not in self.rules:
                if node not in bases:
                    raise KeyError(f"missing base state: {node}")
                memo[node] = bases[node]
                return memo[node]
            left, right = self.rules[node]
            memo[node] = derive(evaluate(left), evaluate(right))
            count += 1
            return memo[node]
        for node in self.rules:
            evaluate(node)
        return memo, count

    def affected(self, changed_bases: set[str]) -> set[str]:
        found, queue = set(), deque(changed_bases)
        while queue:
            parent = queue.popleft()
            for child in self.reverse.get(parent, ()):
                if child not in found:
                    found.add(child)
                    queue.append(child)
        return found


class IncrementalEvaluator:
    def __init__(self, graph: Graph):
        self.graph = graph
        self.cache: dict[str, dict[str, Any]] = {}
        self.computed = 0

    def update(self, bases: dict[str, dict[str, Any]], changed_bases: set[str]):
        invalidated = self.graph.affected(changed_bases)
        for node in invalidated:
            self.cache.pop(node, None)
        def evaluate(node):
            if node not in self.graph.rules:
                return bases[node]
            if node not in self.cache:
                left, right = self.graph.rules[node]
                self.cache[node] = derive(evaluate(left), evaluate(right))
                self.computed += 1
            return self.cache[node]
        for node in self.graph.rules:
            evaluate(node)
        return dict(self.cache), len(invalidated)


def base(value: bool, version: str) -> dict[str, Any]:
    out = {"status": "resolved", "value": value, "version": version}
    return out


def make_graph(width: int = 64) -> tuple[Graph, dict[str, dict[str, Any]]]:
    bases = {f"L{i}": base(i % 2 == 0, f"base-L{i}-v1") for i in range(width)}
    rules: dict[str, tuple[str, str]] = {}
    level = [f"L{i}" for i in range(width)]
    index = 0
    while len(level) > 1:
        next_level = []
        for j in range(0, len(level), 2):
            node = f"N{index}"
            rules[node] = (level[j], level[j + 1])
            next_level.append(node)
            index += 1
        level = next_level
    # Add cross edges and fan-out: shared leaves feed extra derived nodes,
    # then these nodes join the main tree at additional roots.
    for i in range(width):
        rules[f"F{i}"] = (f"L{i}", f"L{(i + 1) % width}")
    for i in range(0, width, 4):
        rules[f"X{i}"] = (f"F{i}", f"F{(i + 2) % width}")
    rules["ROOT"] = (level[0], "X0")
    return Graph(rules), bases


def run() -> dict[str, Any]:
    checks = []
    graph, initial = make_graph()
    full_initial, initial_count = graph.full(initial)
    incremental = IncrementalEvaluator(graph)
    inc_initial, invalidated_initial = incremental.update(initial, set(initial))
    checks.append({"name": "initial incremental evaluation matches full recomputation",
                   "passed": all(inc_initial[k] == full_initial[k] for k in graph.rules),
                   "detail": {"full_computations": initial_count,
                              "incremental_computations": incremental.computed}})

    # Change one leaf; only its reverse-reachable descendants should be recomputed.
    changed_one = dict(initial)
    changed_one["L0"] = base(not initial["L0"]["value"], "base-L0-v2")
    full_one, full_one_count = graph.full(changed_one)
    before_count = incremental.computed
    inc_one, affected_one = incremental.update(changed_one, {"L0"})
    incremental_one_count = incremental.computed - before_count
    checks.append({"name": "single-leaf update equals full recomputation",
                   "passed": all(inc_one[k] == full_one[k] for k in graph.rules),
                   "detail": {"full_computations": full_one_count,
                              "incremental_computations": incremental_one_count,
                              "invalidated_nodes": affected_one}})

    # Two leaves with overlapping downstream cones: each shared descendant is
    # invalidated once, not once per changed premise.
    changed_two = dict(changed_one)
    changed_two["L1"] = base(not initial["L1"]["value"], "base-L1-v2")
    changed_two["L2"] = base(not initial["L2"]["value"], "base-L2-v2")
    full_two, full_two_count = graph.full(changed_two)
    before_count = incremental.computed
    inc_two, affected_two = incremental.update(changed_two, {"L1", "L2"})
    incremental_two_count = incremental.computed - before_count
    checks.append({"name": "overlapping multi-leaf invalidation is deduplicated and correct",
                   "passed": all(inc_two[k] == full_two[k] for k in graph.rules)
                   and incremental_two_count == affected_two,
                   "detail": {"full_computations": full_two_count,
                              "incremental_computations": incremental_two_count,
                              "invalidated_nodes": affected_two}})

    # No-op update must not recompute derived nodes.
    before_count = incremental.computed
    inc_noop, affected_noop = incremental.update(changed_two, set())
    noop_count = incremental.computed - before_count
    checks.append({"name": "no-op update reuses all derived cache entries",
                   "passed": affected_noop == 0 and noop_count == 0
                   and all(inc_noop[k] == full_two[k] for k in graph.rules),
                   "detail": {"invalidated_nodes": affected_noop,
                              "incremental_computations": noop_count}})

    # A conflict/unknown base state must propagate identically, then recover.
    changed_status = dict(changed_two)
    changed_status["L0"] = {"status": "conflict", "value": None, "version": "L0-conflict"}
    full_conflict, _ = graph.full(changed_status)
    before_count = incremental.computed
    inc_conflict, affected_conflict = incremental.update(changed_status, {"L0"})
    conflict_count = incremental.computed - before_count
    checks.append({"name": "conflict propagation matches full evaluation",
                   "passed": all(inc_conflict[k] == full_conflict[k] for k in graph.rules),
                   "detail": {"full_conflict_nodes": sum(x["status"] == "conflict" for x in full_conflict.values()),
                              "incremental_computations": conflict_count,
                              "invalidated_nodes": affected_conflict}})

    # Restore a base to a new version and ensure all dependent versions update.
    restored = dict(changed_two)
    restored["L0"] = base(initial["L0"]["value"], "base-L0-v3")
    full_restored, _ = graph.full(restored)
    before_count = incremental.computed
    inc_restored, affected_restored = incremental.update(restored, {"L0"})
    restore_count = incremental.computed - before_count
    checks.append({"name": "restoring a changed base restores matching derived states and versions",
                   "passed": all(inc_restored[k] == full_restored[k] for k in graph.rules)
                   and inc_restored["ROOT"]["version"] == full_restored["ROOT"]["version"],
                   "detail": {"incremental_computations": restore_count,
                              "invalidated_nodes": affected_restored}})

    total_nodes = len(graph.rules)
    summary = {
        "experiment": "incremental_derived_state_recomputation",
        "status": "passed" if all(x["passed"] for x in checks) else "failed",
        "passed_checks": sum(x["passed"] for x in checks),
        "total_checks": len(checks),
        "graph": {"base_nodes": len(initial), "derived_nodes": total_nodes,
                  "edges": sum(len(x) for x in graph.rules.values())},
        "checks": checks,
        "assurance_boundary": (
            "Synthetic Boolean implication DAG, in-memory cache, fixed graph, and externally supplied base versions. "
            "This is not a production ledger integration, persistent cache, concurrent update protocol, or proof "
            "of asymptotic performance on arbitrary ADGI knowledge graphs."
        ),
    }
    out = ROOT / "artifacts/knowledge_composition/incremental_recomputation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    if summary["status"] != "passed":
        raise RuntimeError(json.dumps([x for x in checks if not x["passed"]], ensure_ascii=False))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
