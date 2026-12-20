# Cross-Linked Retraction Chains and Shared-Premise DAG

- Date: 2026-12-20
- Branch: `experiments/composition-generalization-20261220`
- Tested revision: `5603d1c9574423d7ce783af5fad9b4744d7dc7f3`
- CI run: [#57](https://github.com/hkm665/ADGI-1.0/actions/runs/50655001762)
- Artifact: [17377926677](https://github.com/hkm665/ADGI-1.0/actions/runs/50655001762/artifacts/17377926677)
- Artifact SHA-256: `eea80002079de773f64cd3e39218590b2d1ba7c397f8ee9cce65659c8da590d8`

## Research question

Do multiple interleaved reversible retraction chains converge independently, and does a shared premise correctly invalidate every branch and downstream derived node? Can a derived-state memo be reused across temporal snapshots without leaking stale values?

## Defect found

The experiment's `DerivedDAG.evaluate()` accepted a caller-provided memo keyed only by proposition name. Reusing the same memo for `as_of=1`, then `as_of=2`, could return the old snapshot's result without consulting the ledger. This is a stale-cache correctness defect.

The memo key is now `(as_of, proposition)`. A regression test reuses one memo across snapshots and verifies the state sequence `derived → unknown → derived`, with three distinct version fingerprints.

**Scope note:** this correction is in the isolated experiment evaluator, not the production ADGI runtime API.

## Results

**6/6 checks passed.**

| Test | Enumeration / result |
|---|---:|
| Two interleaved reversible retraction chains | 5,040 arrival permutations; 1 canonical snapshot |
| Shared-premise fan-out and multi-level fan-in DAG | 5,040 arrival permutations; 1 canonical snapshot |
| Invalidation of all five dependent nodes after premise retraction | 5/5 version changes |
| Reused memo across changing `as_of` snapshots | derived → unknown → derived; no stale reuse |
| Conflict propagation through shared DAG | 5/5 nodes conflict |
| Duplicate delivery / event-ID collision | duplicate idempotent; altered payload rejected |

The graph includes shared premise P feeding B, C, and E, with downstream fan-in through D and F. When P is retracted, every dependent node becomes unknown; when the retraction itself is retracted, all five recompute to derived; the later retraction invalidates all five again.

The interleaved P/Q chains also converge across every permutation, including equal event-time boundaries and out-of-order arrival of targets.

## Interpretation boundary

This is a finite synthetic event set, fixed source weights, and a five-node derived DAG. The permutation tests establish convergence only for the enumerated event sets. They do not prove distributed transaction isolation, consensus, crash recovery, unbounded graph correctness, production cache safety, automatic source-reliability learning, raw-language grounding, or neural/48-layer learning.

The work remains isolated on the research branch; main branch and production runtime are unchanged.
