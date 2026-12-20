# Adversarial Concurrent Evidence and Retraction Stress Test

- Date: 2026-12-20
- Branch: `experiments/composition-generalization-20261220`
- Tested revision: `000258d885cb1fc00e4110fc98b67c0f6cf3100f`
- CI run: [#52](https://github.com/hkm665/ADGI-1.0/actions/runs/50654602322)
- Artifact: [17377357675](https://github.com/hkm665/ADGI-1.0/actions/runs/50654602322/artifacts/17377357675)
- Artifact SHA-256: `4492697d2fe389669194b495bfda0cd9f55774617435211fd1bb2e967903cc53`

## Scope

Stress the current synthetic append-only ledger under same-time evidence from independent sources, multiple retractions of one assertion, late target arrival, and simultaneous premise retractions feeding a derived-knowledge DAG.

## Results

**6/6 checks passed.** The retraction semantics were extended after the first pass; this report records the later, chain-capable implementation and its CI run.

| Scenario | Orderings | Result |
|---|---:|---|
| Opposing assertions from independent sources at the same event time, unequal fixed weights | 2 | One canonical resolved state |
| Equal-weight independent disagreement at the same event time | 2 | One canonical conflict/abstention state |
| Two distinct retraction events targeting the same assertion, with late arrival permutations | 24 | One canonical state; prior assertion restored once |
| Invalid retraction owner, proposition, or event-time relation | 3 controls | All rejected |
| Three-level retraction chain (retract, undo that retraction, then retract the undo) | 24 | One canonical state at all as-of cutoffs |
| Two premise retractions followed by two layers of derivation | 120 | One canonical final state; A, X, B, C all unknown |

### Important semantic distinctions

- Same-time disagreement from **different sources** is not automatically a source-internal contradiction. The current prototype treats them as independent votes, applies externally supplied reliability weights and the configured margin.
- Multiple distinct retraction event IDs targeting the same assertion do not subtract a vote multiple times; the target assertion is simply inactive.
- Retraction events can themselves be retracted, provided every target is an earlier event by strict event time and belongs to the same source and proposition. The evaluator processes retractions newest-first: a canceled retraction no longer cancels its own target. This permits an undo to restore an assertion and a later event to undo that undo.
- Retracting both source premises invalidates the first derived node and every downstream dependent node. All 120 arrival permutations converge.

## Interpretation and limits

This is a finite synthetic test with fixed source weights and a two-layer implication DAG. Event-order permutation is not a test of concurrent database transactions, distributed consensus, linearizability, or crash recovery. It does not establish cryptographic provenance, automatic reliability learning, production-grade storage, natural-language extraction, or neural learning.

## Follow-up correction: reversible retraction chains\n\nThe initial prototype rejected retraction-of-retraction. The event algebra was extended to allow a retraction event to target an earlier assertion or retraction event, with strict causal time (`retract.event_time > target.event_time`). Evaluation proceeds newest-first so an inactive retraction cannot cancel its target. The adversarial test now exhausts all 24 arrival permutations of a three-level chain: the assertion is inactive at time 2, restored at time 3, and inactive again at time 4.\n\nThe final documented CI run also re-runs the complete prior experiment suite. Artifact ZIP SHA-256: `4492697d2fe389669194b495bfda0cd9f55774617435211fd1bb2e967903cc53`.\n\nThe experiment remains isolated on the research branch; the production API and main branch are unchanged.
