# Native Semantic Transfer Matrix

## Purpose

The existing semantic SFT split keeps `group_id` families together, which is useful for ordinary validation. It does not by itself establish transfer to an unseen task family or distinguish lexical generalization from structural generalization.

`adgi.native_transfer_benchmark` adds a separate benchmark contract. It does not replace the SFT loader, train a model, or claim that transfer has been achieved.

## Required example metadata

Each JSON-compatible example supplies:

- `id`
- `task_family_id`
- `scenario_family_id`
- `template_family_id`
- `semantic_skeleton_id`
- `lexical_family_id`
- `text`
- `target`
- optional `context`

The taxonomy IDs must be assigned and reviewed by the benchmark curator. The evaluator does not infer that two tasks share a semantic skeleton merely because their words look similar.

## Split construction

Call `build_semantic_transfer_matrix(examples, source_task_families=[...])`.

The planner creates:

1. **source_train** — source task-family examples available for learning;
2. **source_anchor_eval** — a deterministic held-out slice of source families, for checking source-task acquisition/retention;
3. **target_eval_inputs** — target task-family inputs for the model, with the gold `target` field physically removed;
4. **target_eval** — evaluator-side target examples, including gold labels, for scoring only.

Never pass `target_eval` to the model. Generate predictions from `target_eval_inputs` and score them against `target_eval`.

The leakage-component builder joins examples that share any of:

- scenario family;
- template family;
- NFKC-normalized utterance text;
- canonical semantic target.

A component cannot cross task families. The source train and source anchor partitions are disjoint by component. Semantic skeleton and lexical family IDs are intentionally not split keys: they are experimental factors whose overlap is used to classify transfer.

## Target transfer cells

Target examples are classified against the actual source-training support:

| Cell | Semantic skeleton | Lexical family |
|---|---|---|
| known structure / known lexicon | seen | seen |
| known structure / new lexicon | seen | unseen |
| new structure / known lexicon | unseen | seen |
| new structure / new lexicon | unseen | unseen |

The last three cells isolate lexical transfer, structural transfer, and their combination. A cell with zero examples is reported as absent, not as a zero score.

## Scoring

`score_semantic_transfer_predictions(target_eval, predictions)` requires exactly one prediction per target example. It reports exact semantic-frame match and leaf-field accuracy overall and by transfer cell. Missing, duplicate, or unknown prediction IDs are errors, not silently dropped rows.

Gold targets remain evaluator-side. The split manifest contains dataset identity, IDs, cell membership, and leakage policy, but no gold labels.

## Interpretation limits

- This benchmark measures structured semantic-frame transfer, not natural-language answer quality.
- The task/skeleton/lexical taxonomy is curator-supplied; a poor taxonomy can invalidate the interpretation.
- Source anchor evaluation is a benchmark holdout, not a continual-learning retention test. To claim retention after training, compare the same source anchor before and after the target-task update.
- A successful synthetic benchmark is not evidence of broad Chinese dialogue understanding or general intelligence.
- Training, development, and sealed test should use separate dataset versions and independently held labels. Do not tune against sealed target results.


## Model-facing gold isolation hardening

The model-facing target input is now an explicit allowlist containing only `id`, `text`, and `context`. Benchmark taxonomy fields (task/scenario/template/skeleton/lexical family IDs), the derived transfer-cell label, unknown auxiliary metadata, and the evaluator-side `target` are not forwarded to the model.

Nested context objects are also checked for reserved evaluator/gold keys (`target`, `gold`, `expected`, `expected_semantic_frame`, `answer_key`, and `reference_answer`). This prevents a caller from accidentally hiding the answer under a context sub-object. Real input context remains available, but its schema must not contain reserved gold fields.
