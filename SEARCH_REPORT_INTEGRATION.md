# Search report integration and legacy API safety

## Search semantics

- Optimality is tied to the configured objective: breadth-first proves minimum steps; uniform-cost proves minimum positive total cost.
- The proof scope is the first returned candidate within the declared depth bound. It does not claim that a candidate list is exhaustive.
- Candidate-set completeness is reported separately from first-candidate optimality and independent verifier validity.

## Runtime integration

- The unified finite-state runtime uses `generate_candidates_report`, independently verifies every returned candidate, and stores the complete search report in the task output.
- The integrated system validation matrix also stores search status, completeness, and objective-specific optimality.
- The legacy list API raises `IncompleteSearchError` when the search is truncated, preserving partial candidates and the full report on the exception. Callers that need partial results must use the report API explicitly.

## CI gate

- Compile all application, test, and script Python files before executing tests.
- Focused tests include search reporting, cost optimization, and runtime integration.
- The complete regression suite remains mandatory.

## Status

All code changes in this patch are `PATCHED_PENDING_TEST` until the frozen commit passes CI and independent execution. No result is represented as verified before that evidence exists.


## Runtime dependency dataflow

The unified workflow runtime now injects an immutable-by-copy `dependency_results` mapping into each dependent handler's input. Each declared dependency is represented by its task status, whether it was accepted under the explicit partial-dependency opt-in, and its recorded output. A partial result is passed only when the producing task has at least one independently verified candidate and the consumer explicitly opts in. Callers cannot forge this reserved field in task input.

Dependency-output provenance is now content-addressed. The runtime records SHA-256 for each dependency output and the complete dependency map, and rejects handlers that mutate the injected dependency map. This protects the identity of the upstream evidence supplied to a downstream task.

The opt-in for accepting an incomplete planning search is claim-scoped: it must explicitly declare `incomplete_search_acceptance_scope="VERIFIED_PLAN_EXISTS"`. This prevents an incomplete enumeration from being treated as proof of optimality or completeness.

The runtime treats any handler output with top-level `search_complete=false` as incomplete/negative by default, even if its domain status says a candidate was found. The only current override is the finite-state planner's explicit `VERIFIED_PLAN_EXISTS` acceptance scope; it never certifies enumeration completeness or optimality.
