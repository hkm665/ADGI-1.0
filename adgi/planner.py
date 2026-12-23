from __future__ import annotations
from collections import deque
from heapq import heappop, heappush
from itertools import count
from .models import Plan, Problem


class NoPlanError(RuntimeError):
    pass


def generate_plan(problem: Problem) -> Plan:
    """Search a declared finite state space using the configured objective.

    breadth_first minimizes action count; uniform_cost minimizes the sum of
    positive operator costs. Neither strategy proves impossibility when a
    configured depth/node bound is reached.
    """
    if problem.goal_test(problem.initial):
        return Plan(problem.problem_id, (), (problem.initial,), 0, 0.0)

    max_nodes = int(problem.metadata.get("max_nodes", 100000))
    strategy = problem.metadata.get("search_strategy", "breadth_first")
    if strategy == "uniform_cost":
        serial = count()
        frontier = [(0.0, next(serial), problem.initial, (), (problem.initial,), frozenset({problem.initial}))]
        best_cost = {problem.initial: 0.0}
        expanded = 0
        while frontier:
            if expanded >= max_nodes:
                raise NoPlanError(f"Search node limit {max_nodes} reached; result is unknown, not a proof of impossibility.")
            cost, _, state, actions, states, path_states = heappop(frontier)
            if cost > best_cost.get(state, float("inf")):
                continue
            if actions and problem.goal_test(state):
                return Plan(problem.problem_id, actions, states, expanded, cost)
            if len(actions) >= problem.max_depth:
                continue
            expanded += 1
            for op in problem.operators:
                if not op.precondition(state):
                    continue
                next_state = op.transition(state)
                if next_state in path_states:
                    continue
                next_cost = cost + op.cost
                if next_cost >= best_cost.get(next_state, float("inf")):
                    continue
                next_actions = actions + (op.name,)
                next_states = states + (next_state,)
                best_cost[next_state] = next_cost
                heappush(frontier, (next_cost, next(serial), next_state, next_actions, next_states, path_states | {next_state}))
        raise NoPlanError(f"No plan found within depth {problem.max_depth}; this does not prove no plan exists.")

    queue = deque([(problem.initial, (), (problem.initial,), 0.0)])
    visited = {problem.initial}
    expanded = 0
    while queue:
        if expanded >= max_nodes:
            raise NoPlanError(f"Search node limit {max_nodes} reached; result is unknown, not a proof of impossibility.")
        state, action_path, state_path, cost = queue.popleft()
        if len(action_path) >= problem.max_depth:
            continue
        expanded += 1
        for op in problem.operators:
            if not op.precondition(state):
                continue
            next_state = op.transition(state)
            if next_state in visited:
                continue
            next_actions = action_path + (op.name,)
            next_states = state_path + (next_state,)
            next_cost = cost + op.cost
            if problem.goal_test(next_state):
                return Plan(problem.problem_id, next_actions, next_states, expanded, next_cost)
            visited.add(next_state)
            queue.append((next_state, next_actions, next_states, next_cost))
    raise NoPlanError(f"No plan found within depth {problem.max_depth}; this does not prove no plan exists.")
