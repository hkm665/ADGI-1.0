# T3 Human-Annotated Natural Chinese Benchmark: Data Contract

Status: implementation contract and validator. This does not claim that a T3 corpus has been collected.

## Purpose

Existing generated Chinese examples and small authored construction sets are useful T1/T2 controls, but are not a human-annotated naturalistic evaluation. T3 is the missing evidence tier between controlled algorithm tests and claims about a trained ADGI model.

## Dataset layout

A dataset is a manifest plus one JSON file per split. Keep sealed_test physically separate from training and prompt-building assets. Training code must never import the sealed-test directory.

Manifest schema: adgi-t3-dataset-v1.

Required manifest fields:
- dataset_id
- annotation_guide_version
- sources: source_id, permission_status (approved or public_license), privacy_status (reviewed), provenance_note, permission_evidence_ref, privacy_review_id, privacy_reviewer_id, privacy_reviewed_at; public_license sources also require license_id, while approved sources require permission_basis
- split_files: train, validation, public_regression, sealed_test; each entry has path and SHA-256
- sealed_test_access: evaluation_only

Each record requires case_id, source_id, source_item_id, template_family, text, annotation_a, annotation_b. Each annotation has a distinct annotator_id and a versioned semantic label contract: semantic_frame, intent, slots, negation_scope, temporal_qualifiers, coreferences, expected_action (answer/clarify/abstain), required_clarification, forbidden_completion, unresolved_slots, and provenance_requirements. If labels differ, adjudication must contain a third-party adjudicator_id, status resolved, and final labels following the same contract.

Labels should capture semantic frame/intent/slots, negation and scope, temporal qualifiers, coreference, expected action (answer/clarify/abstain), required clarification, forbidden completion, unresolved slots, and provenance requirements.

## Release gates

1. Every source has explicit permission and privacy review.
2. Every example has two independent annotators; disagreements require third-party adjudication.
3. Case IDs, source items, and normalized text are unique across splits.
4. Every record has a template-family ID.
5. Train and sealed-test template families are disjoint to prevent scenario-skeleton leakage.
6. Every split file matches the SHA-256 pinned in the manifest.
7. Sealed-test access is explicitly evaluation-only.
8. Validator output contains counts and digests, never raw example text or labels.

**Permission-evidence assurance boundary:** the current validator checks that permission/privacy evidence references and reviewer fields are present and syntactically valid. It does not dereference or authenticate evidence, verify that permission scope covers collection/training/evaluation, or authenticate reviewer identity/authority. A `VALID` result therefore means structural, split, annotation, and digest checks passed; it does **not** mean permission authenticity was independently verified. Reports expose this as `permission_evidence_assurance=metadata_only_self_attestation`, with `permission_authenticity_verified=false` and `privacy_reviewer_identity_verified=false`. Do not describe this gate as verified consent or verified licensing until a trusted evidence registry and reviewer authorization mechanism are implemented.

The validator is a dataset-quality gate, not a model score. A passing dataset still needs a frozen checkpoint, preregistered metrics, and a sealed evaluation run before any T3/T4 capability claim.

## Annotation protocol

- Use a versioned guide with positive, negative, ambiguous, and counterexample cases.
- Two annotators label independently and cannot see each other's labels.
- A third adjudicator resolves disagreements; never silently choose the model's preferred interpretation.
- Report raw and per-field agreement. Add Cohen's kappa or a suitable statistic when corpus size and label assumptions support it.
- Preserve guide version, adjudication history, and source/license evidence outside model prompts.
- Keep public regression separate from sealed test; do not tune prompts, thresholds, or checkpoints against sealed labels.

## Current status

No T3 corpus is included by this change. The repository remains at controlled T1/T2 evidence until a permitted naturalistic corpus is collected, double-annotated, adjudicated, sealed, and evaluated with a named checkpoint.


## Scoring contract

Use `scripts/score_t3_predictions.py` to score a frozen model's prediction file against one permitted split. Predictions contain only `case_id` and the complete semantic `labels` object; source text is not copied into the prediction artifact. The prediction artifact uses schema `adgi-t3-predictions-v1` and must pin `checkpoint_sha256`, `model_config_sha256`, `tokenizer_sha256`, the 40-character `code_revision`, and the random `seed`. The score report also includes the exact split-file SHA-256, prediction-artifact SHA-256, and evaluator version, so every metric is traceable to the frozen model, exact prediction bytes, code, seed, and data split. The scorer requires exact case-ID coverage (no missing, duplicate, or extra cases) and validates the prediction label schema before scoring.

Gold labels are the shared labels when both annotators agree, otherwise the resolved third-party adjudication. The report includes:
- exact semantic-match accuracy;
- expected-action accuracy (answer / clarify / abstain);
- per-field exact-match accuracy;
- slot key/value micro precision, recall and F1;
- exact-match and expected-action metrics by template family.

The report emits aggregate counts and metrics only; it does not emit source text or gold labels. `sealed_test` scoring is rejected unless the evaluator explicitly passes `--allow-sealed-evaluation`. This is an operator guard, not cryptographic access control: repository permissions and physical separation remain necessary to protect sealed labels.

These metrics are not a substitute for human agreement analysis. Before a capability claim, publish inter-annotator agreement, per-family confidence intervals, multi-seed results, and a named immutable checkpoint/code/data digest. Do not tune against sealed-test results.


## Matched-seed experiment comparison

Use `scripts/compare_t3_experiments.py` with an `adgi-t3-experiment-bundle-v1` manifest to compare A0-A9 arms. Each arm must provide at least three score reports and use the same seed set. The comparator rejects mismatched dataset/split digests, evaluator versions, tokenizer digests, code revisions, malformed checkpoint provenance, duplicate seeds, and paths escaping the bundle directory. A0 is required as the frozen dense baseline.

The report gives per-arm mean and sample standard deviation for exact semantic-match accuracy and expected-action accuracy, per-seed values, checkpoint and prediction-artifact digests, and deltas against A0. It also reports paired per-seed deltas keyed by seed, paired mean/sample standard deviation, standard error, and positive/negative/tie seed counts. These are descriptive paired effects, not a significance test; no p-value or statistical-significance claim is inferred from three or more seeds. The comparator is descriptive only and never auto-promotes an architecture; continual-learning retention, safety, retrieval/evidence, and systems guardrails remain independent gates.


## Controlled-run identity for matched experiments

For A0-A9 comparisons, each score report must also include:
- `run_metadata.training_protocol_sha256`: SHA-256 of a canonical JSON record covering optimizer and scheduler settings, total training tokens/steps, effective batch size and gradient accumulation, data sampler/shuffle policy and sampling-order seed derivation policy (the concrete run seed remains in run_metadata.seed), replay schedule, and any other non-architecture training controls.
- `run_metadata.execution_environment_sha256`: SHA-256 of a canonical JSON record covering accelerator model/count, runtime/backend versions, numerical precision and autocast policy, deterministic-kernel settings, and relevant distributed execution settings.

The scorer accepts these two digests as optional metadata for backwards-compatible standalone scoring, but the A0-A9 comparator requires both and requires exact equality across every seed and arm. A paired random seed alone is not sufficient if training protocol or execution environment differs. When changing one of these controls is the experiment variable, define a separate comparison family rather than mixing it into a purported architecture-only A0-A9 comparison. Embed the canonical unhashed records in each score report so reviewers can audit what each digest represents. The comparator recomputes each digest and checks the record's required fields; it still cannot prove that the declared settings were actually used.


- `run_metadata.inference_protocol_sha256`: SHA-256 of a canonical JSON record covering the prompt/semantic-frame contract version, context-fitting policy, decoding algorithm, temperature, top-p/top-k, repetition controls, maximum generated tokens, stop/EOS rules, and any provider-side generation defaults. Greedy decoding must still be recorded explicitly rather than assumed.

The A0-A9 comparator requires this digest to match across all reports, in addition to the training and execution digests. This prevents a model arm from appearing better merely because it was evaluated under a more permissive prompt or decoding policy.


## Canonical protocol record verification

A0-A9 comparison requires the unhashed canonical records to be embedded in every score report's `run_metadata`, alongside their digest fields:
- `training_protocol` with optimizer, scheduler, total training tokens/steps, effective batch, accumulation, sampler, sampling-order seed derivation policy (the concrete seed remains in `run_metadata.seed`), and replay schedule;
- `execution_environment` with accelerator, runtime/backend, precision/autocast, deterministic-kernel policy, and distributed settings;
- `inference_protocol` with prompt contract, context-fitting, decoding and sampling controls, token limit, stop/EOS rules, and provider defaults.

The comparator canonicalizes each record as UTF-8 JSON with sorted keys, compact separators, `ensure_ascii=False`, and NaN disallowed, then recomputes SHA-256 and requires exact equality with the corresponding digest. It rejects missing records, incomplete required fields, and digest mismatches. This closes the previous gap where the comparator only checked digest syntax and equality, while the unhashed records were merely requested by documentation.

This remains an integrity and consistency check, not proof that the declared settings were actually used by the training/inference process or that hardware/runtime attestations are truthful. Reproducible capability claims still require retained logs/artifacts and independent audit.


Canonical protocol record validation also checks value shape, not just field presence: training counts/batch settings must be positive integers; optimizer/scheduler/sampler/replay records must be non-empty objects; environment records must contain non-empty accelerator/runtime/autocast/distributed settings and an explicit precision; inference controls must have valid numeric ranges and non-empty policy/stop/default fields. These checks validate structural completeness, not factual truth.
