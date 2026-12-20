# Deterministic Event-Sourced Knowledge Propagation

- Date: 2026-12-20
- Branch: `experiments/composition-generalization-20261220`
- Tested commit: `82ed79ee3fd5f7c719718f7261fc958fa5f886e0`
- Workflow run: [#40](https://github.com/hkm665/ADGI-1.0/actions/runs/50653850658)
- Artifact: [17377730041](https://github.com/hkm665/ADGI-1.0/actions/runs/50653850658/artifacts/17377730041)
- Artifact ZIP SHA-256: `64f6115621c7036d33c57fe3846b7fbe8a4747709406fc5bccd5eb7e85aa9906`

## Question

Does an append-only knowledge ledger converge to the same state when events arrive in different orders, and do revisions/retractions invalidate every dependent derived conclusion?

## Implemented semantics

1. Event IDs are idempotency keys: identical repeated payloads are ignored; a reused ID with different content is rejected.
2. Event time, not arrival order, determines temporal visibility and current assertions.
3. A retraction targets one assertion, is source-owned, and may arrive before its target. When the target later arrives, the retraction takes effect.
4. Opposing assertions from one source at the same event time produce a conflict; no arrival-order tie-break is used.
5. Derived nodes accept both resolved source facts and already-derived facts. Each derived version includes dependency versions.
6. Unknown/conflict states propagate; cyclic derived dependencies are rejected.

## Results

| Check | Result |
|---|---:|
| Arrival-order permutations | 120 |
| Distinct canonical final states | 1 |
| Total checks | 10/10 |
| Exact duplicate delivery is idempotent | PASS |
| Conflicting duplicate ID is rejected | PASS |
| Same-time same-source disagreement abstains | PASS |
| Future retraction excluded by as-of query | PASS |
| Delayed retraction restores latest remaining assertion | PASS |
| Revision propagates through B and C | PASS |
| Dependency versions invalidate downstream identity | PASS |
| Conflict propagates through dependent layers | PASS |
| Cyclic dependency graph rejected | PASS |

The key transitive-revision example:

- Before revision: (A=true), (X=false), (Y=false); (B=(A\rightarrow X)=false), (C=(B\rightarrow Y)=true).
- After a later assertion revises A to false: (B=true), (C=false).
- Both B and C receive new dependency-derived version fingerprints.

## Defect found and corrected

The first end-to-end run exposed a real defect in the experiment's derived-state evaluator: it accepted only `resolved` premises, so a valid first-level `derived` proposition became `unknown` when used by the next layer. The evaluator now accepts both `resolved` and `derived` as truth-bearing premise states, while preserving conflict and unknown propagation. The regression check verifies the two-level cascade.

## Interpretation boundary

This is a finite synthetic ledger and a small two-level implication DAG. The 120 permutations establish arrival-order independence only for the fixed tested event set. This does not establish distributed consensus, concurrent transaction isolation, durable production storage, cryptographic provenance, learned source reliability, raw-language extraction, or neural/48-layer learning. The experiment is isolated from production runtime and the main branch.
