"""Bounded multi-candidate synthesis over declared operators."""
from __future__ import annotations
from collections import deque
from heapq import heappop, heappush
from itertools import count
from .models import Plan, Problem
from .planner import NoPlanError


def generate_candidates(problem: Problem, limit: int = 5) -> list[Plan]:
    if type(limit) is not int or limit < 1:
        raise ValueError("candidate limit must be a positive integer")
    if problem.goal_test(problem.initial):
        return [Plan(problem.problem_id, (), (problem.initial,), 0, 0.0)]
    max_nodes = int(problem.metadata.get("max_nodes", 100000))
    strategy = problem.metadata.get("search_strategy", "breadth_first")
    candidates: list[Plan] = []
    expanded = 0
    if strategy == "uniform_cost":
        serial = count()
        frontier = [(0.0, next(serial), problem.initial, (), (problem.initial,), frozenset({problem.initial}))]
        while frontier and len(candidates) < limit:
            if expanded >= max_nodes:
                if candidates: break
                raise NoPlanError(f"Candidate synthesis node limit {max_nodes} reached; result is unknown.")
            cost, _, state, actions, trace, path_states = heappop(frontier)
            if actions and problem.goal_test(state):
                candidates.append(Plan(problem.problem_id, actions, trace, expanded, cost))
                continue
            if len(actions) >= problem.max_depth: continue
            expanded += 1
            for operator in problem.operators:
                if not operator.precondition(state): continue
                nxt = operator.transition(state)
                if nxt in path_states: continue
                next_actions, next_trace = actions + (operator.name,), trace + (nxt,)
                next_cost = cost + operator.cost
                heappush(frontier, (next_cost, next(serial), nxt, next_actions, next_trace, path_states | {nxt}))
    else:
        queue = deque([(problem.initial, (), (problem.initial,), frozenset({problem.initial}), 0.0)])
        while queue and len(candidates) < limit:
            if expanded >= max_nodes:
                if candidates: break
                raise NoPlanError(f"Candidate synthesis node limit {max_nodes} reached; result is unknown.")
            state, actions, trace, path_states, cost = queue.popleft()
            if len(actions) >= problem.max_depth: continue
            expanded += 1
            for operator in problem.operators:
                if not operator.precondition(state): continue
                nxt = operator.transition(state)
                if nxt in path_states: continue
                next_actions, next_trace = actions + (operator.name,), trace + (nxt,)
                next_cost = cost + operator.cost
                if problem.goal_test(nxt):
                    candidates.append(Plan(problem.problem_id, next_actions, next_trace, expanded, next_cost))
                    if len(candidates) >= limit: break
                else:
                    queue.append((nxt, next_actions, next_trace, path_states | {nxt}, next_cost))
    if not candidates:
        raise NoPlanError(f"No candidate found within depth {problem.max_depth}; this does not prove no plan exists.")
    return candidates
