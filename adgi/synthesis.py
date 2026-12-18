"""Bounded candidate synthesis with explicit search-completeness reporting.

The legacy generate_candidates() API remains list-returning for compatibility.
New callers should use generate_candidates_report() so a candidate list is never
mistaken for a completed search.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from typing import Any

from .models import Plan, Problem
from .planner import NoPlanError


# A proof basis is a property of the search algorithm, not merely its objective
# label. Any new strategy must declare and test its proof basis explicitly.
OPTIMALITY_BASIS_BY_STRATEGY = {
    "breadth_first": ("steps", "BFS_FIRST_GOAL_MINIMUM_STEPS"),
    "uniform_cost": ("total_cost", "UCS_FIRST_GOAL_MINIMUM_POSITIVE_TOTAL_COST"),
}


@dataclass(frozen=True)
class SearchReport:
    candidates: tuple[Plan, ...]
    status: str
    termination_reason: str
    search_complete: bool
    candidate_validity: str
    optimality_status: str
    optimality_basis: str | None
    optimality_scope: str
    objective: str
    candidate_limit: int
    max_nodes: int
    max_depth: int
    expanded_nodes: int
    generated_nodes: int
    unique_states_discovered: int
    duplicate_states: int
    duplicate_labels: int
    cycle_pruned: int
    dominated_labels_pruned: int
    depth_limit_hits: int
    operator_evaluations: int
    successor_cache_hits: int
    frontier_remaining: int
    operator_order: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.optimality_status == "PROVEN_OPTIMAL_FOR_OBJECTIVE":
            if not self.optimality_basis:
                raise ValueError("proven optimality requires an explicit algorithm proof basis")
            expected = {
                "BFS_FIRST_GOAL_MINIMUM_STEPS": "steps",
                "UCS_FIRST_GOAL_MINIMUM_POSITIVE_TOTAL_COST": "total_cost",
            }.get(self.optimality_basis)
            if expected is None or self.objective != expected:
                raise ValueError("optimality proof basis does not support the declared objective")
        elif self.optimality_basis is not None:
            raise ValueError("an optimality proof basis cannot be set without proven optimality")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "termination_reason": self.termination_reason,
            "search_complete": self.search_complete,
            "candidate_validity": self.candidate_validity,
            "optimality_status": self.optimality_status,
            "optimality_scope": self.optimality_scope,
            "optimality_proven_for_objective": self.optimality_status == "PROVEN_OPTIMAL_FOR_OBJECTIVE",
            "optimality_basis": self.optimality_basis,
            "candidate_set_completeness": ("COMPLETE_WITHIN_DECLARED_BOUNDS" if self.search_complete else "INCOMPLETE_RESOURCE_LIMIT" if self.termination_reason == "NODE_BUDGET_EXHAUSTED" else "INCOMPLETE_CANDIDATE_CAP" if self.termination_reason == "CANDIDATE_LIMIT_REACHED" else "INCOMPLETE_OR_UNKNOWN"),
            "objective": self.objective,
            "candidate_limit": self.candidate_limit,
            "max_nodes": self.max_nodes,
            "max_depth": self.max_depth,
            "expanded_nodes": self.expanded_nodes,
            "generated_nodes": self.generated_nodes,
            "unique_states_discovered": self.unique_states_discovered,
            "duplicate_states": self.duplicate_states,
            "duplicate_labels": self.duplicate_labels,
            "cycle_pruned": self.cycle_pruned,
            "dominated_labels_pruned": self.dominated_labels_pruned,
            "depth_limit_hits": self.depth_limit_hits,
            "operator_evaluations": self.operator_evaluations,
            "successor_cache_hits": self.successor_cache_hits,
            "frontier_remaining": self.frontier_remaining,
            "operator_order": list(self.operator_order),
            "candidate_plans": [
                {"operator_names": list(p.operator_names), "steps": p.steps,
                 "total_cost": p.total_cost}
                for p in self.candidates
            ],
        }


@dataclass(frozen=True)
class _Label:
    state: Any
    actions: tuple[str, ...]
    trace: tuple[Any, ...]
    path_states: frozenset[Any]
    cost: float

    @property
    def identity(self):
        return (self.state, self.path_states, self.actions)

    @property
    def state_path_key(self):
        # The visited set is part of the key: two paths reaching the same state
        # can have different legal continuations under simple-path constraints.
        return (self.state, self.path_states)


def _candidate_rank(plan: Plan, strategy: str):
    if strategy == "uniform_cost":
        return (plan.total_cost, plan.steps, plan.operator_names)
    return (plan.steps, plan.total_cost, plan.operator_names)


def generate_candidates_report(problem: Problem, limit: int = 5) -> SearchReport:
    """Generate up to K distinct simple plans and report exactly why search stopped.

    BFS optimizes action count. UCS optimizes positive cumulative operator cost.
    This routine does not independently verify candidates; callers must pass
    every candidate to the source-level verifier.

    Repeated states reached through different visited-state sets are retained,
    because pruning them globally can destroy valid alternative simple plans.
    Exact duplicate labels are suppressed, and successor evaluation is cached
    per state. The report exposes repeated-state arrivals and any label pruning.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("candidate limit must be a positive integer")

    max_nodes = problem.metadata.get("max_nodes", 100000)
    if type(max_nodes) is not int or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer")
    max_depth = problem.max_depth
    strategy = problem.metadata.get("search_strategy", "breadth_first")
    if strategy not in {"breadth_first", "uniform_cost"}:
        raise ValueError(f"unsupported search strategy: {strategy!r}")
    if strategy not in OPTIMALITY_BASIS_BY_STRATEGY:
        raise ValueError(f"search strategy has no registered optimality proof basis: {strategy!r}")
    objective, optimality_basis = OPTIMALITY_BASIS_BY_STRATEGY[strategy]
    operator_order = tuple(op.name for op in problem.operators)

    if problem.goal_test(problem.initial):
        candidate = Plan(problem.problem_id, (), (problem.initial,), 0, 0.0)
        return SearchReport(
            (candidate,), "FOUND", "INITIAL_STATE_IS_GOAL", True,
            "PENDING_INDEPENDENT_VERIFICATION", "PROVEN_OPTIMAL_FOR_OBJECTIVE",
            optimality_basis, "FIRST_CANDIDATE_ONLY_WITHIN_DECLARED_DEPTH_BOUND", objective,
            limit, max_nodes, max_depth, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
            operator_order,
        )

    # For each (state, visited-state-set), retain at most K best distinct
    # prefixes. A suffix legal from this key is legal from every retained prefix.
    labels_by_key: dict[tuple, dict[tuple[str, ...], float]] = {}
    active: set[tuple] = set()
    seen_states = {problem.initial}
    successor_cache: dict[Any, tuple] = {}
    candidates: dict[tuple[str, ...], Plan] = {}

    expanded = generated = duplicate_states = duplicate_labels = 0
    cycle_pruned = dominated_pruned = depth_hits = 0
    operator_evaluations = cache_hits = 0

    initial = _Label(problem.initial, (), (problem.initial,), frozenset({problem.initial}), 0.0)
    labels_by_key[initial.state_path_key] = {initial.actions: initial.cost}
    active.add(initial.identity)

    serial = count()
    if strategy == "uniform_cost":
        frontier = [(0.0, 0, next(serial), initial)]
    else:
        frontier = deque([initial])

    def push(label: _Label):
        if strategy == "uniform_cost":
            heappush(frontier, (label.cost, len(label.actions), next(serial), label))
        else:
            frontier.append(label)

    def pop():
        if strategy == "uniform_cost":
            return heappop(frontier)[-1]
        return frontier.popleft()

    def register(label: _Label) -> bool:
        nonlocal duplicate_labels, dominated_pruned
        key = label.state_path_key
        bucket = labels_by_key.setdefault(key, {})
        if label.actions in bucket:
            duplicate_labels += 1
            return False
        # Same state and same visited set imply equal depth. Lower cost dominates
        # for both supported objectives; retain K alternatives for multi-plan use.
        ranked = sorted(
            [(cost, actions) for actions, cost in bucket.items()] +
            [(label.cost, label.actions)]
        )
        keep = ranked[:limit]
        if (label.cost, label.actions) not in keep:
            dominated_pruned += 1
            return False
        keep_actions = {actions for _, actions in keep}
        for old_actions in list(bucket):
            if old_actions not in keep_actions:
                old_identity = (label.state, label.path_states, old_actions)
                active.discard(old_identity)
                del bucket[old_actions]
                dominated_pruned += 1
        bucket[label.actions] = label.cost
        active.add(label.identity)
        return True

    def successors(state):
        nonlocal operator_evaluations, cache_hits
        if state in successor_cache:
            cache_hits += 1
            return successor_cache[state]
        found = []
        for op in problem.operators:
            operator_evaluations += 1
            if op.precondition(state):
                found.append((op, op.transition(state)))
        successor_cache[state] = tuple(found)
        return successor_cache[state]

    resource_limited = False
    candidate_limit_hit = False
    while frontier:
        label = pop()
        if label.identity not in active:
            continue
        if problem.goal_test(label.state):
            active.discard(label.identity)
            candidates[label.actions] = Plan(
                problem.problem_id, label.actions, label.trace, expanded, label.cost
            )
            if len(candidates) >= limit:
                candidate_limit_hit = bool(active)
                break
            continue

        if len(label.actions) >= max_depth:
            possible = successors(label.state)
            if any(next_state not in label.path_states for _, next_state in possible):
                depth_hits += 1
            active.discard(label.identity)
            continue

        if expanded >= max_nodes:
            resource_limited = True
            # Keep the not-yet-expanded label represented in the pending count.
            break

        active.discard(label.identity)
        expanded += 1
        for op, next_state in successors(label.state):
            if next_state in label.path_states:
                cycle_pruned += 1
                continue
            generated += 1
            if next_state in seen_states:
                duplicate_states += 1
            else:
                seen_states.add(next_state)
            next_label = _Label(
                next_state,
                label.actions + (op.name,),
                label.trace + (next_state,),
                label.path_states | {next_state},
                label.cost + op.cost,
            )
            if register(next_label):
                push(next_label)

    if resource_limited:
        status = "RESOURCE_LIMIT"
        reason = "NODE_BUDGET_EXHAUSTED"
        complete = False
    elif candidate_limit_hit:
        status = "CANDIDATE_LIMIT_REACHED"
        reason = "CANDIDATE_LIMIT_REACHED"
        complete = False
    else:
        complete = not active
        if candidates:
            status = "FOUND"
            reason = "DEPTH_LIMIT_REACHED" if depth_hits else "FRONTIER_EXHAUSTED"
        else:
            status = "NO_SOLUTION_WITHIN_BOUNDS" if complete else "UNKNOWN"
            reason = "DEPTH_LIMIT_REACHED" if depth_hits else "FRONTIER_EXHAUSTED"

    ordered = tuple(sorted(candidates.values(), key=lambda p: _candidate_rank(p, strategy)))
    optimality = "NOT_APPLICABLE"
    if ordered and strategy in {"breadth_first", "uniform_cost"}:
        # The first popped goal is optimal for the configured objective only.
        optimality = "PROVEN_OPTIMAL_FOR_OBJECTIVE"
    optimality_scope = "FIRST_CANDIDATE_ONLY_WITHIN_DECLARED_DEPTH_BOUND" if ordered else "NOT_APPLICABLE"

    return SearchReport(
        ordered, status, reason, complete,
        "PENDING_INDEPENDENT_VERIFICATION", optimality,
        optimality_basis if optimality == "PROVEN_OPTIMAL_FOR_OBJECTIVE" else None,
        optimality_scope, objective,
        limit, max_nodes, max_depth, expanded, generated, len(seen_states),
        duplicate_states, duplicate_labels, cycle_pruned, dominated_pruned,
        depth_hits, operator_evaluations, cache_hits, len(active), operator_order,
    )


class IncompleteSearchError(NoPlanError):
    """Raised when the legacy list API would hide search truncation."""

    def __init__(self, report: SearchReport):
        self.report = report
        self.candidates = list(report.candidates)
        super().__init__(
            f"Search is incomplete ({report.status}/{report.termination_reason}); "
            f"{len(report.candidates)} candidate(s) found. Use generate_candidates_report() "
            "to inspect completeness and termination details."
        )


def generate_candidates(problem: Problem, limit: int = 5) -> list[Plan]:
    """Legacy list API; refuses to silently discard incomplete-search status."""
    report = generate_candidates_report(problem, limit=limit)
    if not report.search_complete:
        raise IncompleteSearchError(report)
    if not report.candidates:
        raise NoPlanError(
            f"No candidate found within depth {report.max_depth}; "
            "this does not prove no plan exists."
        )
    return list(report.candidates)
