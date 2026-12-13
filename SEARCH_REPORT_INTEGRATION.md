# Search report integration and legacy API safety

## Search semantics

- Optimality is explicitly tied to the configured objective: breadth-first proves minimum steps; uniform-cost proves minimum positive total cost.
- The proof scope is the first returned candidate within the declared depth bound. It does not claim that a candidate list is exhaustive.
- Candidate-set completeness is reported separately from first-candidate optimality and independent verifier validity.

## Runtime integration

- The unified finite-state runtime uses `generate_candidates_report`, verifies every returned candidate, and stores the complete report in the task output.
- The integrated system validation matrix also stores search status, completeness, and objective-specific optimality.
- The legacy list API now raises `IncompleteSearchError` when the search is truncated, preserving the partial candidates and full report on the exception. Callers that need partial results must use the report API explicitly.

## Test status

This patch adds regression tests for objective binding, incomplete legacy calls, and runtime propagation. These tests are `PATCHED_PENDING_TEST` until the frozen commit is independently executed.
