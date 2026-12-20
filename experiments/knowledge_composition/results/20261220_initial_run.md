# Initial run — 2026-12-20

- Workflow: [Run #1](https://github.com/hkm665/ADGI-1.0/actions/runs/50639542171)
- Commit tested: `3b16dbd97f236d776dd60bc5e1adb6436e5f7c0a`
- Dataset SHA-256: `ca16015adfbdd628467e01064bcb05374860226973156e990727287462164c64`
- Artifact: [knowledge-composition-transfer-report](https://github.com/hkm665/ADGI-1.0/actions/runs/50639542171/artifacts/17372050030)
- CI result: **SUCCESS**
- Holdout: **8/8 passed (100%)**
  - 6 known-token held-out clause combinations interpreted with the expected connective result.
  - 1 unknown clause token rejected as unknown.
  - 1 unknown connective marker rejected as unknown.

## Induced connective

The opaque marker `za` was assigned this truth table from four labeled training rows:

| Left | Right | Result |
|---|---|---|
| false | false | true |
| false | true | true |
| true | false | false |
| true | true | true |

This is material implication (`left → right`) for this synthetic task. The connective identity was not supplied as a label; the four truth-value observations determine the table.

## What this does establish

The current bounded ADGI semantic-composition implementation successfully induced one opaque truth-functional connective from a complete four-case truth table and transferred it to held-out combinations of already grounded clauses. Unknown lexical material and an unknown connective marker were rejected rather than guessed.

## What this does not establish

- No neural network or 48-layer Transformer was trained in this run.
- Component truth values were provided externally.
- The grammar and lexicon are inferred only within a tiny controlled three-token language.
- This is not evidence of open-domain language understanding, autonomous world-truth evaluation, or general compositional reasoning.
- One synthetic dataset is a smoke experiment, not broad validation.

## Decision

Keep this as a successful bounded mechanism check, not as a general capability claim. The next experiment in this same line should test evidence sufficiency and identifiability: whether incomplete truth-table evidence causes abstention, and whether contradictory observations are rejected.
