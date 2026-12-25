# Foundation corpus integration: scenario adapter and split firewall

**Status:** scenario adapter code was integrated. The phrase “CI run pending” records the state at the time this document was written and is not a statement about current CI. This document does not claim that the 74 scenarios have been reviewed, independently verified, trained, or mastered.

## 1. Runtime integration

The original engineering-scenario corpus uses a different schema from the canonical foundation-task schema. It is now adapted by:

- Module: `adgi/foundation_scenario_adapter.py`
- Function: `generate_scenario_task_candidates(dataset, source_url, source_version=None)`
- Runtime capability: `foundation_scenarios_generate`
- Tests: `tests/test_foundation_scenario_adapter.py` and the end-to-end capability test in `tests/test_capability_registry.py`

The adapter maps each source scenario to one task candidate:

| Scenario source | Canonical task |
|---|---|
| `id` | `parent_scenario_id`, deterministic task ID |
| `domain` | `domain` |
| `scenario` + `context` | `scenario` |
| `task.type` | `task_type` |
| `task.prompt` | `prompt` |
| `expected_solution` | `reference_answer` |
| `failure_modes` | `constraints.failure_modes` |
| `verification.method` | `verification.method` (status remains `not_run`) |
| `provenance` | source lineage and rights gate |

The adapter does not turn `needs_domain_expert_review` into approved review, nor does it turn a proposed verification method into passed evidence. CC0 is accepted only when the dataset and record both identify CC0, the authoring provenance identifies an ADGI-original scenario, and third-party text is explicitly absent.

## 2. Deterministic split assignment

Source records currently use `train_candidate`, which is not an evaluation split. The adapter assigns each concept family to one of:

- `train`
- `validation`
- `sealed_test`

The family key is derived from normalized domain and learning objective; the split is derived from SHA-256. Every record in the same family receives the same split. This is a deterministic partitioning mechanism, not a claim that the resulting holdout is large or statistically representative.

## 3. Physical holdout firewall

The canonical corpus validator now emits separate collections and files:

- `training_eligible.jsonl`: TRAIN records only.
- `validation_eligible.jsonl`: VALIDATION records only.
- `sealed_test_eligible.jsonl`: SEALED_TEST records only.
- `quarantined.jsonl`: records blocked by schema, rights, review, verification, duplication, or split-family gates.

Only TRAIN rows contribute to `training_eligible_count`. Validation and sealed rows are evaluation-eligible, never training-eligible. The manifest's `training_readiness` requires eligible rows in all three partitions; the mere presence of quarantined validation/test input does not satisfy the gate.

This is a data-preparation boundary. It does not yet constitute a trained skill, a neural checkpoint, or a full independent sealed-test custody mechanism.

## 4. Runtime invocation

A workflow task can call the adapter with:

```json
{
  "schema_version": 1,
  "name": "foundation-scenario-adapter",
  "tasks": [{
    "id": "adapt",
    "type": "foundation_scenarios_generate",
    "input": {
      "dataset": {"records": []},
      "source_url": "https://example.invalid/pinned-scenario-source.json",
      "source_version": "1.0.0"
    }
  }]
}
```

The example is a contract illustration; an empty record list is not a training dataset.

## 5. Remaining gates

1. Expert review of each scenario and reference solution.
2. Independent execution evidence for executable tasks, with tool/runtime versions.
3. Near-duplicate and concept-family review across future batches.
4. A genuine learner/skill-induction implementation that consumes TRAIN only.
5. Persisted skill/ledger artifact, deterministic reload, Runtime invocation, and independent VALIDATION/SEALED_TEST evaluation.
6. A separate review of whether deterministic split families are too coarse or too sparse for a given domain.

Until those gates are passed, report the corpus as adapted candidates with pending review and verification, not trained knowledge.
