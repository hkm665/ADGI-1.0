# ADGI corrected baseline — search-result semantics

Base commit: `f92c4c2007ba7f74080f8917818b50a8e76a9a7c` (alpha.88).

This branch is a compatibility-preserving correction to the bounded planner's
candidate-search contract. It does not claim to solve the full cognitive-ledger
integration or the research questions in CHATGPT-0050 through CHATGPT-0057.

## Changes

- Adds `generate_candidates_report()` and immutable `SearchReport`.
- Keeps legacy `generate_candidates()` returning `list[Plan]`.
- Distinguishes `FOUND`, `CANDIDATE_LIMIT_REACHED`, `RESOURCE_LIMIT`, and
  `NO_SOLUTION_WITHIN_BOUNDS`.
- Reports completeness, termination reason, objective, candidate verification
  status, optimality scope, node/edge/duplicate/cycle/pruning counters, pending
  frontier size, and declared operator order.
- Caches successor evaluation per state. It records repeated state arrivals
  but retains distinct simple paths when their visited-state sets differ;
  blindly pruning every repeated state would destroy alternative plans.
- The report explicitly marks candidates as
  `PENDING_INDEPENDENT_VERIFICATION`; callers must still use the source-level
  verifier.

## Important boundaries

- BFS proves minimum action count for its first candidate, not minimum cost.
- UCS proves minimum cumulative cost for its first candidate only under the
  DSL's strictly positive operator-cost contract.
- Candidate-limit and node-budget termination are incomplete search results.
- `NO_SOLUTION_WITHIN_BOUNDS` is bounded non-discovery, never a proof of
  global impossibility.
- The current implementation does not add conditional policy ASTs, new
  Operator induction, cognitive-ledger transactions, or prior invalidation.
- This branch has not yet been executed in a complete local checkout by
  ChatGPT. The added regression tests must be run by Doubao on this branch
  before extending it; report any failures rather than silently changing the
  test oracle.

## Required next verification

```bash
python -m unittest tests.test_synthesis_reporting tests.test_cost_optimization tests.test_dsl -v
python -m unittest discover -s tests -q
```

Record the exact commit, Python version, command, exit code, test denominator,
and any failures. Then continue the wider 0050–0057 research plan on this base.
