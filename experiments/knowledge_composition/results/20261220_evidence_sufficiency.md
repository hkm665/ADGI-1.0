# Evidence sufficiency and contradiction stress test — 2026-12-20

- Workflow: [Run #50639795667](https://github.com/hkm665/ADGI-1.0/actions/runs/50639795667)
- Tested revision: `ad8ea70527f3929bbb73403af5b4736c18a2e3a9`
- Dataset SHA-256: `ca16015adfbdd628467e01064bcb05374860226973156e990727287462164c64`
- Artifact: [knowledge-composition-experiment-reports](https://github.com/hkm665/ADGI-1.0/actions/runs/50639795667/artifacts/17371895718)
- Both experiment scripts completed successfully; report artifact was uploaded.

## Results

| Test | Result |
|---|---:|
| All non-empty proper subsets of the four truth-table rows | 11/11 correctly remained unidentified |
| Complete four-row truth table | 1/1 uniquely induced |
| Single-row contradictory duplicates | 4/4 blocked induction |
| Consistent duplicate observation | Passed |

The exhaustive subset sweep contains 15 total subsets: 11 incomplete subsets and 4-row complete table. All 15 matched the expected status. Four additional contradiction checks and one consistent-duplicate check also passed: **20/20 checks**.

## Interpretation

The current implementation has a conservative identifiability boundary for this binary truth-table task:
- fewer than four distinct input-pair observations do not uniquely identify a general binary Boolean connective;
- all four distinct input pairs induce the rule;
- a conflicting result for an already observed input pair prevents induction;
- a repeated consistent observation does not prevent induction.

This behavior is appropriate for the finite task: it avoids inventing a unique rule when the evidence underdetermines it and avoids silently accepting contradictory labels.

## Limits and next research question

This is exhaustive only over subsets and one-row contradictory duplicates of a single synthetic four-row table. It does not yet test noisy labels, confidence calibration, multiple competing connectives, distribution shift, naturally learned clause truth, or the 48-layer Transformer.

Next, test whether the same abstention and contradiction behavior survives multiple opaque markers and randomized truth tables, with held-out connective identities and lexical combinations. Keep the experiment isolated from production until those tests pass.
