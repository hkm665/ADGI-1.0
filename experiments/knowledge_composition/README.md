# Knowledge Composition Experiment Area

This directory is an isolated, reproducible experiment area. It does not change ADGI runtime behavior and is not part of a release.

## Single research question

Can ADGI infer an opaque binary connective from the complete four-row Boolean truth table, then transfer that inferred rule to previously unseen grounded clause combinations?

This experiment deliberately tests the existing bounded semantic-composition mechanism in `adgi/semantic_composition.py`. It does **not** claim general language understanding, neural compositionality, natural-language syntax induction, or real-world truth verification.

## Files

- `datasets/opaque_connective_transfer.json`: fixed training/holdout dataset.
- `run_experiment.py`: held-out connective induction baseline.
- `run_evidence_sufficiency.py`: exhaustive partial-evidence and contradiction checks.
- `run_multi_connective_family.py`: isolated multi-marker wrapper stress test over all 16 binary Boolean functions.
- `run_grounded_evidence_induction.py`: signed-evidence adapter test.
- `run_observation_world_grounding.py`: observation-world lookup, open-/closed-world resolution, and held-out transfer.
- `run_temporal_evidence_revision.py`: append-only source provenance, reliability-weighted conflict handling, temporal updates, retractions, and dependent-result recomputation.
- `run_source_lineage_dedup.py`: prevent mirrored reports from one upstream lineage from multiplying evidence weight.\n- `run_deterministic_event_propagation.py`: test arrival-order independence, idempotent delivery, targeted retractions, and transitive derived-state invalidation.\n- `run_adversarial_concurrent_retractions.py`: stress same-time independent-source disagreement, overlapping/late retractions, reversible multi-level retraction chains, and multi-premise invalidation.\n- `run_cross_linked_retraction_chains.py`: stress interleaved retraction chains, shared-premise fan-out/fan-in, and snapshot-safe DAG memoization.\n- `run_incremental_recomputation.py`: compare full recomputation with reverse-dependency invalidation and selective recomputation on a synthetic DAG.\n- `run_dynamic_dag_incremental.py`: test incremental correctness after adding/removing derived nodes, replacing dependency edges, combining evidence and topology edits, and rejecting cycles.\n- `results/20261220_dynamic_dag_incremental_recomputation.md`: records the 8-check CI result, invalidation counts, artifact identity, and assurance boundary. The JSON report records full-vs-incremental equivalence, invalidation counts, no-op reuse, conflict propagation, and restoration.\n- `results/20261220_incremental_recomputation.md`: benchmark findings, exact CI artifact identity, and assurance limits.\n- `results/20261220_cross_linked_retraction_chains.md`: records the stale-memo defect, correction, exhaustive finite permutations, artifact identity, and assurance limits.\n- `results/20261220_adversarial_concurrent_retractions.md`: adversarial result, semantics, artifact identity, and limits.\n- `results/20261220_deterministic_event_sourced_propagation.md`: recorded result, defect found, CI identity, and assurance boundary.

## Run

From the repository root:

```bash
python experiments/knowledge_composition/run_experiment.py
python experiments/knowledge_composition/run_evidence_sufficiency.py
python experiments/knowledge_composition/run_multi_connective_family.py
python experiments/knowledge_composition/run_grounded_evidence_induction.py
python experiments/knowledge_composition/run_observation_world_grounding.py
python experiments/knowledge_composition/run_temporal_evidence_revision.py
python experiments/knowledge_composition/run_source_lineage_dedup.py\npython experiments/knowledge_composition/run_deterministic_event_propagation.py\npython experiments/knowledge_composition/run_adversarial_concurrent_retractions.py\npython experiments/knowledge_composition/run_cross_linked_retraction_chains.py
```

No new third-party dependency is required; the repository currently declares a Python-standard-library-only core.

## Acceptance criteria

1. The opaque connective is uniquely induced from the four distinct Boolean input pairs.
2. All holdout cases with known clauses and truth values are interpreted with the expected result.
3. Unknown clause tokens and unknown connective markers are rejected as unknown, not guessed.
4. The report records the exact dataset SHA-256, source revision (when available), counts, per-case outcomes, and explicit assurance boundary.
5. A failed criterion exits non-zero.

## Interpretation boundary

A pass demonstrates only bounded truth-functional rule induction and transfer over the supplied held-out clause combinations. The component truth values are externally supplied. This is not evidence that ADGI independently understands arbitrary syntax or determines whether events are true in the world.

## Change policy

Keep experiments here isolated. Do not modify the main ADGI behavior, merge experimental mechanisms into production, or claim a capability is validated until the experiment, negative controls, and independent review support that claim.


Latest temporal-evidence revision check uses a strict `> margin` decision rule; evidence at or below the margin abstains as conflict.
