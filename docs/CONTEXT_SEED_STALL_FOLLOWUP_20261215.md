# Context seed-stall follow-up — 2026-12-15

## Purpose and provenance

This note records additional diagnostic findings from the 2026-12-15 ADGI research continuation. It supplements, rather than replaces, the earlier CI and runner reports.

**Evidence limitation:** the follow-up findings below were present in the research handoff, but the corresponding raw JSON/log bundle, exact run ID, and exact source SHA were not available in the active repository audit. They are therefore recorded as reported experimental findings, not as independently re-executed or fully artifact-verified results. No test or training run was performed as part of this documentation update.

## Follow-up findings

### Initialization and data-order matrix

- Initialization seed: `65537`.
- Data-order seeds tested: `1729`, `42424`, `65537`.
- Reported result for initialization `65537`: 50% accuracy in all three data-order conditions.
- The other four tested initialization seeds reportedly reached 100% across the same three data-order conditions.
- A ten-variant deterministic batch-row-order sweep reportedly did not rescue initialization `65537`.

This supports an initialization-specific optimization-stall diagnosis for that experiment configuration. It does not establish a general Transformer architecture defect.

### Gradient trajectory

The failed seed reportedly begins to stall around step 20: gradient magnitude decays rapidly while loss remains near `0.3466`. This is consistent with an optimization stall on the tested synthetic task. Without the raw trace artifact and exact configuration, the step/loss values should be treated as reported diagnostics rather than independently verified measurements.

### Component-transplant interventions

Reported interventions on the failed seed:

| Transplanted component | Reported outcome |
|---|---|
| `content_rows` | Restored to 100% |
| `context_type_row0` | Restored to 100% |
| `attention` | Restored to 100% |
| `feed_forward` | Restored to 100% |
| `non_embedding_stack` | Restored to 100% |
| `full_reference` | Restored to 100% |
| `target_rows` | Did not restore |
| `norms` | Did not restore |

Several distinct interventions can rescue the same tested synthetic failure. Therefore, these results do not identify one unique root-cause component; transplant success is evidence of parameter sensitivity, not proof of a single defective module.

### CPU dispatch comparison

The reported default-versus-AVX2 comparison shows parameter fingerprints differing from step 1, while initial loss, gradient, and parameter-norm differences remain very small. This is evidence that numerical/runtime differences are observable early, but it is insufficient to attribute the seed-specific failure to CPU dispatch or a particular kernel.

## Reconciliation with existing row-order reports

The repository currently contains two non-identical row-order findings:

1. `docs/ADGI_CONTEXT_CONDITIONING_EXPERIMENT.md` (corrected in commit `866422830e93717a6a999f062df216441b48df8a`) records a CI diagnostic in which initialization `65537` failed across the three data-order seeds and none of ten deterministic row-order variants rescued it.
2. `docs/CONTEXT_TRAINING_NUMERICAL_DIVERGENCE_20261215.md` records a separate PyTorch `2.10.0+cpu` local reproduction in which some row-order variants did rescue the seed (including interleaved and block-size-4 arrangements).

These outcomes must not be averaged or silently treated as one experiment. The source revision, runtime, exact generator/data seeds, batch permutations, and raw artifact provenance need to be aligned before deciding whether the difference is due to runtime/version, protocol, or another configuration change. Until that controlled reproduction is available, retain both observations and treat row-order rescue as unresolved.

## Acceptance and engineering boundary

- No acceptance gate or threshold was relaxed.
- No production training behavior was changed by this note.
- The synthetic results do not demonstrate natural-language understanding.
- Do not select a universal batch-order policy from these results alone.
- Before a training-policy change, rerun the full initialization × data-order matrix with a frozen source SHA, explicit permutation hashes, runtime/backend metadata, checkpoint traces, and unchanged gates; publish the raw artifact IDs and SHA-256 manifest.

## Required artifact completion

To promote these reported findings to fully reproducible repository evidence, attach:
- exact source commit and run ID;
- initialization/data-order/generator seeds and full training configuration;
- ten batch-order permutation definitions or hashes;
- per-step loss, gradient norm, parameter norm, and parameter fingerprints;
- transplant source/destination tensor-family manifest;
- raw result JSON and SHA-256 checksums.
