# Dynamic DAG Incremental Recomputation

- Date: 2026-12-20
- Branch: `experiments/composition-generalization-20261220`
- CI run: [#71](https://github.com/hkm665/ADGI-1.0/actions/runs/50697267885)
- Tested workflow revision: `ca4f2cdbead237ca2d8f51295f5259636d78769d`
- Artifact: [17394683267](https://github.com/hkm665/ADGI-1.0/actions/runs/50697267885/artifacts/17394683267)
- Artifact SHA-256: `e9b31f61b84d61a30ff965ae2e97b0de86ebccaf5f7eec45e870409ba2059568`

## Research question

Can selective cache invalidation remain equivalent to full recomputation when the dependency graph itself changes, not merely when base evidence changes?

## Experiment

The test-only evaluator supports:
- adding a derived node;
- adding a new dependency edge / attaching a node downstream;
- replacing an existing node's dependency pair;
- removing a derived definition and promoting that node to a supplied base fact;
- combining evidence-version changes with graph-structure changes;
- rejecting cyclic edits without retaining a partially modified graph.

Every scenario compares all derived states and version fingerprints with a fresh full evaluation.

## Results

**8/8 checks passed.** The downloaded CI artifact was opened and parsed as JSON.

| Operation | Invalidated derived nodes | Result |
|---|---:|---|
| Initial cache population | — | Matches full evaluation |
| Add derived node H | 1 | Match |
| Attach new node F downstream | 1 | Match |
| Replace C's dependency edge | 4 | Match |
| Remove B's derived rule; promote B to base | 3 | Match |
| Simultaneous evidence and topology edits | 9 | Match |
| Attempt cyclic edit | 0 | Rejected atomically; cached state remains correct |
| No-op after edits | 0 | Reuses cache |

The test verifies that topology changes invalidate the changed node and its transitive dependents, while unrelated cached branches remain reusable.

## Interpretation

This is evidence that explicit reverse-dependency invalidation can handle these bounded graph mutations while preserving the same derived values and fingerprints as a fresh full evaluation. It does not yet establish safe integration with the event-sourced evidence ledger.

## Limitations

Finite synthetic in-memory DAG; explicit invalidation calls; no concurrent writers, persistent storage, transaction protocol, or production ADGI integration. The experiment does not test concurrent graph mutation, crash recovery, dynamic schema migration, arbitrary-scale graph performance, or race-free cache publication.

The experiment remains isolated on the research branch; main and release artifacts are unchanged.
