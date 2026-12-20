# Observation-world grounding experiment — 2026-12-20

## Question

Can the composition learner consume truth values obtained by querying a minimal observation world, rather than receiving pre-filled Boolean labels?

## Design

- Parse each three-token clause with the existing bounded base grammar.
- Represent an event occurrence as a proposition scoped to a named observation window.
- Resolve propositions from signed observations: observed, explicitly absent, unknown, or conflict.
- Permit closed-world absence only when the relevant domain is explicitly declared complete.
- Pass only resolved query outputs to the existing connective inducer.
- Keep expected outputs separate for holdout scoring.

## Status

CI validation pending. Do not treat this document as a successful result until the workflow artifact has been inspected.

## Assurance boundary

The observation records are synthetic and externally authored. This tests observation lookup, provenance-aware proposition resolution, and the interface to the existing bounded connective learner. It does not establish raw-text perception, sensor reliability, causal truth verification, or neural/48-layer learning.
