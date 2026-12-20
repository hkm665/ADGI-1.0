# Observation-world grounding experiment — 2026-12-20

- Workflow: [Run #50640669093](https://github.com/hkm665/ADGI-1.0/actions/runs/50640669093)
- Tested revision: `a91ce7d5b76cb11ca7c4289be275fc8300bf99d7`
- Artifact: [knowledge-composition-experiment-reports.zip](https://github.com/hkm665/ADGI-1.0/actions/runs/50640669093/artifacts/17371453861)
- Artifact SHA-256: `258f4ca60b80675e22fdd5afe60e9c20ea4c64ee4b2608a29417b15442dfe92c`
- Workflow conclusion: SUCCESS.
- Observation-world grounding: **14/14**.
- Existing regression experiments in the same workflow also passed: held-out connective transfer 8/8; evidence sufficiency/contradiction 20/20; exhaustive multi-connective family 1370/1370; signed-evidence adapter 20/20.

## Design

- Parse each three-token clause with the existing bounded base grammar.
- Represent an event occurrence as a proposition scoped to a named observation window.
- Resolve propositions from signed observations: observed, explicitly absent, unknown, or conflict.
- Permit closed-world absence only when the relevant domain is explicitly declared complete.
- Pass only resolved query outputs to the existing connective inducer.
- Keep expected outputs separate for holdout scoring.

## Results

| Check group | Passed |
|---|---:|
| Observation-world resolution: open-world absence, explicit closed-world absence, positive, negative, conflict | 5/5 |
| Truth-table induction from queried observations | 1/1 |
| Held-out composition transfer, including unknown-token/connective rejection | 8/8 |
| **Total** | **14/14** |

Four training examples were resolved from explicit observation records. The derived states were:
- false / false → true
- false / true → true
- true / false → false
- true / true → true

The learner inferred the same material-implication truth table and correctly transferred it to six held-out clause combinations. Two negative controls remained unknown.

The observation records for the same event in different windows are distinct propositions. This avoids treating an event's truth at one time as a permanent truth value across all contexts.

## Important limitations

The observations are synthetic and externally authored. This experiment demonstrates an end-to-end *data path* from event clauses to proposition lookup, truth-state resolution, bounded connective induction, and held-out composition scoring. It does not show that ADGI can extract event facts from arbitrary raw text, images, or sensor streams; it does not assess source reliability, causal truth, or real-world correctness. The closed-world negative inference requires an explicit complete-domain declaration. This is not a neural or 48-layer Transformer learning result.

## Next step

Keep this one direction and increase grounding difficulty: multiple sources with reliability metadata, temporal updates, retractions, and delayed contradictory evidence. The learner should preserve provenance, revise proposition state without erasing history, and abstain when evidence remains unresolved. Do not modify the production semantic-composition API until this experiment has a stable, separately tested contract.
