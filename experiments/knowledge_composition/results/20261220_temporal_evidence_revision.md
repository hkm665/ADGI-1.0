# Temporal provenance-aware evidence revision — 2026-12-20

- Workflow: [Run #50652152260](https://github.com/hkm665/ADGI-1.0/actions/runs/50652152260)
- Tested revision: `41165df6aecdf82073d23dde621cd7ce381527e5`
- Artifact: [knowledge-composition-experiment-reports.zip](https://github.com/hkm665/ADGI-1.0/actions/runs/50652152260/artifacts/17376583000)
- Artifact SHA-256: `99eebe2377064710fd49976d7c72b0fd6275e8f668fd781a8a7800ac39ea4b86`
- Workflow conclusion: SUCCESS.
- Temporal evidence revision checks: **13/13**.

## What was tested

A small append-only evidence ledger was implemented in the experiment area. Each assertion carries an evidence ID, proposition, source, value, and event time. Sources have fixture-supplied reliability weights. A source may append a retraction only for its own assertion. Queries are evaluated as of a requested time.

The resolver sums the latest active vote from each source. It resolves only when the absolute difference between positive and negative support is strictly greater than the configured margin; evidence at or below the margin abstains as conflict. No records yields unknown.

## Results

| Check | Result |
|---|---:|
| High-reliability source outweighs weak disagreement | PASS |
| Future evidence excluded by as-of query | PASS |
| Later same-source assertion revises current state | PASS |
| Retraction removes source vote; weak remainder cannot decide | PASS |
| Retraction preserves append-only history | PASS |
| Equal opposing evidence abstains | PASS |
| No evidence remains unknown | PASS |
| Single weak source cannot clear the evidence margin | PASS |
| Delayed evidence excluded before its event time | PASS |
| Later-arriving higher-reliability evidence revises state | PASS |
| Cross-source retraction rejected | PASS |
| Derived composition recomputed after premise revision | PASS |
| Unknown premise invalidates derived conclusion to unknown | PASS |
| **Total** | **13/13** |

## Important design result

A retraction does not erase the old assertion. It appends a new event that changes the source's current contribution. In the tested case, after the trusted source retracts its latest assertion, only a weak source remains; the resolver returns **conflict/abstain**, not a false conclusion. The complete event history remains queryable.

A changed premise version causes the dependent composition result to be recomputed. If a premise becomes unknown, the derived result becomes unknown rather than retaining a stale cached value.

## Limits

This is a synthetic prototype. Source reliability weights are supplied by the fixture, not learned or calibrated. The test does not establish real-world credibility estimation, source independence, adversarial resistance, durable distributed storage, concurrent writes, or neural/48-layer learning. The weighted-vote policy is only a candidate resolver policy and should not be adopted as a production truth policy without calibration and domain-specific review.

## Next experiment

Keep the same narrow direction and test source dependence and adversarial evidence: duplicated reports from one upstream source must not count as independent votes; reliability must be scoped by source/domain and bounded by calibration evidence; out-of-order retractions and concurrent updates must produce deterministic state without deleting history.
