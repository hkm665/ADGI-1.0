# Adversarial Concurrent Evidence and Retraction Stress Test

- Date: 2026-12-20
- Branch: `experiments/composition-generalization-20261220`
- Tested revision: `b84588c680a249f1ea4886b165265a0dc6a612f0`
- CI run: [#45](https://github.com/hkm665/ADGI-1.0/actions/runs/50654301064)
- Artifact: [17376269780](https://github.com/hkm665/ADGI-1.0/actions/runs/50654301064/artifacts/17376269780)
- Artifact SHA-256: `39072b0bcebccdab941dfd7283833bd95b3b9aa8cc47175c71f29f7689fd2ef9`

## Scope

Stress the current synthetic append-only ledger under same-time evidence from independent sources, multiple retractions of one assertion, late target arrival, and simultaneous premise retractions feeding a derived-knowledge DAG.

## Results

**6/6 checks passed.**

| Scenario | Orderings | Result |
|---|---:|---|
| Opposing assertions from independent sources at the same event time, unequal fixed weights | 2 | One canonical resolved state |
| Equal-weight independent disagreement at the same event time | 2 | One canonical conflict/abstention state |
| Two distinct retraction events targeting the same assertion, with late arrival permutations | 24 | One canonical state; prior assertion restored once |
| Invalid retraction owner, proposition, or event-time relation | 3 controls | All rejected |
| Retraction targeting another retraction | 3 arrival orders | Rejected consistently |
| Two premise retractions followed by two layers of derivation | 120 | One canonical final state; A, X, B, C all unknown |

### Important semantic distinctions

- Same-time disagreement from **different sources** is not automatically a source-internal contradiction. The current prototype treats them as independent votes, applies externally supplied reliability weights and the configured margin.
- Multiple distinct retraction event IDs targeting the same assertion do not subtract a vote multiple times; the target assertion is simply inactive.
- A retraction-of-retraction is **not supported** by this event algebra. The tested implementation rejects it rather than silently restoring the assertion.
- Retracting both source premises invalidates the first derived node and every downstream dependent node. All 120 arrival permutations converge.

## Interpretation and limits

This is a finite synthetic test with fixed source weights and a two-layer implication DAG. Event-order permutation is not a test of concurrent database transactions, distributed consensus, linearizability, or crash recovery. It does not establish cryptographic provenance, automatic reliability learning, production-grade storage, natural-language extraction, or neural learning.

The experiment remains isolated on the research branch; the production API and main branch are unchanged.
