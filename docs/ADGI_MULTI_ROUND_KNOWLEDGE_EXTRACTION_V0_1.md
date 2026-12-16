# ADGI Multi-Round Knowledge Extraction (MRKE) v0.1

**Status:** implementation scaffold on branch chatgpt/mrke-multi-round-20261216. Not yet wired into native_pretrain, trained, or empirically validated.

## Purpose

MRKE gives each repeated extraction pass an explicit identity and objective. It is not an alias for an optimizer epoch:
- extraction_round: a knowledge-extraction stage with its own objective and prior-ledger lineage.
- epoch: a traversal of the current training dataset.
- global_step: an optimizer update.
- pass_id: an execution/retry identifier.

The same source corpus can have multiple extraction rounds while each round may itself have multiple epochs.

## Existing integration point

The native text path already accepts JSONL records with typed cognitive context items. Its channels include task, constraint, memory, evidence, expert_result and review. It preserves source_ref and trust labels in encoded provenance. Native checkpoints persist tokenizer/corpus metadata and reject resume when that metadata differs.

MRKE v0.1 builds context items compatible with this existing input schema:
- JSONL text: supervised target (the extraction result to learn).
- task context: structured round ID/index/objective/policy and anti-duplication instructions.
- evidence context: raw source material, always untrusted.
- memory context: previous ledger, marked candidate and never silently promoted to verified.

The model can therefore condition on round number and objective through the existing cognitive-context path. No new Transformer layer is required; the canonical 48-layer baseline remains unchanged.

## Round identity and lineage

Required fields: round_id, round_index (1-based), round_objective, source_corpus_id, source_digest, round_policy_version. Later rounds also require parent_round_id and prior_extractions_ref; optionally pin prior_ledger_digest.

The cache key includes source identity/digest, round index/objective, policy version, strategy, parent round and prior-ledger digest. Different objectives or prior ledgers cannot reuse the same round cache key.

## Ledger semantics

Ledger entries preserve type (fact/entity/relation/causal edge/rule/method/correction/supplement/counterevidence/uncertainty), state (candidate/validated/conflicted/superseded/retracted), source references, evidence status, confidence, temporal validity, supersedes/derived_from links and originating round.

A correction or counterevidence item must link to prior entries/evidence. A newer round never wins solely because it is newer. Semantic deduplication is not fabricated here: the module provides stable ledger hashing, while semantic duplicate detection requires a separately evaluated matcher and human/held-out judgments.

## Adaptive round controller

The scaffold returns DEEPEN, CONTINUE, STOP or NEEDS_REVIEW. It blocks automatic control when unresolved entries or excessive conflict are present, and refuses to use opened sealed-test results for round selection. The policy is a configurable heuristic, not a trained value estimator. BRANCH and RETRY remain protocol actions for a future orchestrator and are not auto-selected by this first policy.

## Validation plan

Compare one extraction round, ordinary repeated epochs, and multiple objective-conditioned rounds with prior-ledger context. Use equal token/FLOP budgets, the same source groups and a sealed test set opened only once after policy freeze. Report validated new knowledge per compute cost, evidence accuracy, duplicate rate, correction precision, conflict rate, transfer to unseen tasks, p50/p95 time and peak memory.

## Explicit non-claims and next gate

This scaffold does not yet change native pretraining behavior, prove later rounds discover more useful knowledge, perform semantic deduplication, or provide production adaptive stopping.

Next gate: wire structured round metadata into the native pretraining CLI and checkpoint metadata, reject mixed-round batches unless explicitly supported, persist/restore round identity, and run exact-head focused plus full-suite tests. Then build a same-budget pilot corpus with source-group train/validation/sealed splits.


## v0.2 integration update (2026-12-16)

The following native-training integration is now implemented on the MRKE branch:

- `native_pretrain.py` accepts `--round-manifest` (JSON using the `adgi-mrke-round-v1` schema).
- A round-aware CLI run requires `--use-cognitive-context` and verifies that every training document has matching task context, untrusted evidence context, and (for rounds after round 1) candidate-trust prior-ledger memory context.
- `train_native_transformer()` accepts validated `multi_round_metadata`; checkpoints persist it under `training_state.multi_round`.
- Checkpoint resume compares the complete round identity. A round-aware checkpoint cannot be resumed as an ordinary run, a legacy checkpoint is never inferred to be round 1, and a round-aware run cannot resume from a legacy checkpoint.
- New ordinary training checkpoints explicitly record `round_aware: false`; historical checkpoints without the field are treated as round-unaware.
- The CLI training report returns the same round metadata.

Example:
```bash
python -m adgi.native_pretrain --data ./corpus --output ./round-2.pt \
  --round-manifest ./round-2.json --use-cognitive-context
```

This is still not the complete MRKE acceptance gate. The source JSONL must already contain correctly constructed typed context; the CLI validates but does not yet synthesize extraction targets or prior-ledger contexts. The end-to-end loader/collator/model/checkpoint-resume tests and matched-budget pilot remain pending. No knowledge-gain or training-quality claim is made.


## v0.3 ledger integrity hardening (2026-12-16)

- Ledger hashing now validates every dataclass or mapping entry against the typed ledger schema before serialization.
- Duplicate `entry_id` values are rejected rather than silently included in a digest.
- The prior-ledger memory context serializes its exact parent round and prior-ledger digest, allowing the model input provenance to be audited against the round manifest.
- An explicit cache-key prior-ledger digest may not override a different digest pinned by the round identity.
- These checks provide structural integrity and version pinning only; they are not semantic deduplication and do not establish knowledge quality.


## v0.4 source-group and end-to-end integration gate (2026-12-16)

- JSONL records may declare `source_group_id`. The deterministic train/validation splitter now unions records sharing a source family as well as normalized duplicate content, so sibling records from one source family cannot leak across partitions.
- The corpus fingerprint includes the declared source group.
- MRKE CLI context validation now parses structured task identity and checks exact round ID, index and objective under the `round` object; substring matching is not sufficient.
- For rounds after the first, candidate-trust memory must pin both the declared parent round and prior-ledger digest. Evidence remains explicitly untrusted and source-referenced.
- Added an integration test covering JSONL ingestion, source-group split, typed context collation, supervised extraction target, native model forward, checkpoint save, same-round resume, and mismatched-round rejection.
- The test is now included in the Native Transformer CI contract step. It has not yet been executed on this commit; see exact-head workflow status.
