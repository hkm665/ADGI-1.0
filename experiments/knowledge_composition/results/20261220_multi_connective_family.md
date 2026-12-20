# Multi-connective family transfer — 2026-12-20

- Workflow: [Run #8](https://github.com/hkm665/ADGI-1.0/actions/runs/50640059175)
- Tested revision: `3e19cc8dc5ce91c40c154d130548f43b41c56bb2`
- Artifact: [knowledge-composition-experiment-reports](https://github.com/hkm665/ADGI-1.0/actions/runs/50640059175/artifacts/17371726555)
- Artifact SHA-256: `a71fb87cdceb12fe409ef44e8cecbd709fe6dd8646d8e98de7ed7dc6f3ad534e`
- CI steps: all experiment and artifact-upload steps succeeded.

## Important correction to the first run

The first version of the multi-connective script checked the induced truth tables against the same truth-value rows used for training. That was a consistency check, not a genuine held-out composition test. It is superseded by this corrected run.

The corrected script now calls ADGI's public `interpret_composition` function on four clause pairings absent from connective-training utterances, across all four truth-value combinations for each marker.

## Results

| Test group | Passed |
|---|---:|
| All 16 Boolean truth tables × 5 deterministic shuffles | 80/80 |
| Held-out clause pairings × all truth combinations × 16 markers × 5 seeds | 1280/1280 |
| One incomplete marker abstains without blocking other markers | 5/5 |
| One contradictory marker is rejected without blocking other markers | 5/5 |
| **Total** | **1370/1370** |

The test exhaustively enumerates all 16 possible binary Boolean truth functions. The five seeds shuffle training-row order; they are not five independently sampled semantic corpora.

## Engineering finding

The existing `induce_binary_connective` API deliberately induces exactly one uniquely identified connective per dataset. When multiple complete markers are mixed into one call, the current API does not expose a family of independently learned rules. The experiment therefore implements an isolated family wrapper: partition observations by marker, invoke the existing single-marker inducer separately, and retain each marker's model independently.

This demonstrates that the existing single-marker mechanism can be composed into a multi-marker workflow without cross-contaminating marker-specific partial evidence or contradictions. It does **not** mean the production API already supports connective families; that remains a possible future engineering change, not part of this experiment.

## Limits

- The component truth values are externally supplied.
- The grammar and lexicon are a tiny synthetic grounded language.
- Held-out clauses are new combinations of known lexical tokens, not new vocabulary or natural-language constructions.
- The family wrapper is deterministic symbolic orchestration, not a neural 48-layer Transformer learning multiple connectives.
- Five seeds only randomize row order; they do not establish statistical robustness over independently generated datasets.

## Decision

The bounded symbolic mechanism passes an exhaustive finite truth-function and held-out clause-combination check. Keep it isolated. The next meaningful test is to remove external component truth labels and require the system to derive them from grounded observations, while explicitly representing uncertainty when grounding evidence is absent or conflicting.
