# ADGI Continual Learning V1 — engineering contract

Status: SPECIFICATION / IMPLEMENTATION NOT COMPLETE  
Base reviewed: `3e7627e75b426042457081c75e154c944c2c20fc` (PR #100 head)  
Canonical architecture: 48-layer Native Transformer research profile.  
This document records the required engineering contract; it does not claim that batch-to-batch continual learning is already operational.

## 1. Findings from the current implementation

The implementation inventory must distinguish existing primitives from missing integration. The findings in this section are the baseline snapshot at PR #100; later implementation slices are recorded in section 11. Do not mark the following as unbuilt:

- **Replay Buffer — EXISTING PRIMITIVE.** `adgi/native_replay.py` provides `ApprovedReplayBuffer`, including token-budget capacity, provenance validation, FIFO eviction, restore and associated focused tests (reported 21 tests). This is not yet a true interleaved new/replay batch sampler.
- **EWC — EXISTING PRIMITIVE.** `adgi/native_continual_learning.py` provides `estimate_diagonal_fisher`, `capture_parameter_anchor`, and `ewc_penalty` (reported 10 focused tests); `train_native_transformer()` accepts `ewc_state` and `ewc_strength`. This does not yet prove that EWC prevents forgetting, nor that it remains valid under recurrent weight reuse.

Other existing reusable components:

- `adgi/native_training.py` accepts replay/EWC state and saves optimizer, EWC and replay state with checkpoint support.
- Checkpoints already retain model configuration, tokenizer metadata, training state and continual-learning state.
- MRKE ledger/context identity and source-family split hardening are present on PR #100.

Therefore the eight broad workstreams are **not 0/8**. Replay and EWC primitives already exist. Since the PR #100 baseline, several integration slices have been added: base fingerprints and immutable tokenizer artifacts; deterministic interleaved replay; optimizer policy and linear warmup; explicit MRKE N→N+1 checkpoint lineage; and frozen forgetting/NO-TRAIN adjudication. Remaining gaps are governed artifact registry and full version-package promotion; approved replay ingestion/export CLI; full scheduler-family support; MRKE ledger generation/signing/custody and end-to-end CLI orchestration; periodic sentinel execution plus independently sealed benchmark custody and atomic promotion/rollback; and adequately powered controlled experiments. Existing replay and EWC need ablation and governance, not duplicate implementations.

Source-inspected integration blockers:

1. **Corpus identity blocks incremental batches.** `native_pretrain.py` compares the saved tokenizer metadata's complete `corpus` manifest with the current corpus manifest. `train_native_transformer()` also compares the complete supplied tokenizer metadata during resume. A legitimate new batch changes the corpus manifest and is therefore rejected, even when tokenizer and model architecture are compatible.
2. **MRKE identity blocks round-to-round continuation.** Checkpoint loading requires the saved `multi_round` identity to equal the requested identity. A new extraction round has a new round ID/index/objective, so it cannot naturally continue from the prior round's weights without conflating lineage identity with compatibility identity.
3. **Replay is appended, not mixed.** Current training iterates all current batches and then replay batches. `replay_count` is a count per epoch, not a fraction. It does not implement a shuffled 80:20 stream and may create an avoidable phase shift in optimizer updates.
4. **Tokenizer is retrained for a fresh run.** When no resume checkpoint is supplied, `native_pretrain.py` trains a new Byte-BPE tokenizer from the current training partition. There is no separate frozen-tokenizer artifact workflow for subsequent batches.
5. **Architecture profile is not enforced by the CLI.** The CLI's lightweight `--layers` default is 4 for smoke configurations. The canonical 48-layer profile exists in model configuration, but batch-training manifests must explicitly bind to it; test defaults must remain lightweight.
6. **No promotion decision exists.** Training records loss/history, but there is no frozen old-vs-new benchmark report, regression budget, net-gain decision, candidate promotion, or atomic rollback pointer.
7. **No automatic forgetting monitor exists.** Fisher/EWC and replay are opt-in training mechanisms, not a periodic old-capability regression monitor.

## 2. Non-negotiable identity split

Do not use one digest for all compatibility decisions. Persist separate identities:

- `architecture_fingerprint`: canonicalized complete model config + parameter-name/shape manifest + architecture schema version.
- `tokenizer_fingerprint`: tokenizer algorithm/schema + exact vocabulary/merges/special-token metadata.
- `training_data_fingerprint`: this batch's exact data and split manifest.
- `replay_buffer_fingerprint`: approved replay contents, provenance and policy.
- `round_identity`: MRKE round ID/index/objective and parent-ledger lineage.
- `training_run_id`: unique immutable run identity, with parent checkpoint SHA.

Resume compatibility requires architecture and tokenizer fingerprints to match. It must not require the *new batch's* training-data fingerprint to equal the previous batch's fingerprint. Each batch data fingerprint is appended to immutable training lineage. MRKE round identity is recorded per batch; it is not silently rewritten, and a new round is permitted only through an explicit continual-learning transition that pins the parent checkpoint and prior ledger digest.

The tokenizer is frozen by exact artifact fingerprint, not by an untested assumption that 32K BPE is optimal. Select vocabulary size using coverage, fertility, compression, Chinese/code/English evaluation and embedding/output parameter cost before the first production training batch. Once selected, all ordinary batches must load the same tokenizer artifact.

### Fingerprint implementation status (partial)

The branch adds `adgi/native_fingerprints.py` with deterministic canonical-JSON SHA-256 identities for:
- full architecture configuration plus (when a model instance is supplied) sorted parameter names, shapes and dtypes;
- tokenizer algorithm/schema and exact metadata (including BPE merges or the fixed UTF-8 byte-token contract);
- a combined base identity derived from those two fingerprints.

The corresponding tests cover deterministic output, architecture drift, tokenizer-merge drift, parameter-schema drift, manifest tampering and the canonical 48-layer profile. Corpus digests are intentionally excluded from the base fingerprint so data lineage can change independently.

**This is not yet a complete freeze workflow.** The current code does not yet persist/verify this manifest in native checkpoints or the CLI, does not yet provide an immutable tokenizer artifact registry, and does not yet prevent a fresh CLI run from retraining Byte-BPE. Do not mark the freeze workstream complete until checkpoint/CLI integration and exact-head CI pass.

## 3. Batch training protocol and minimum size

Each candidate batch is immutable and includes:

- batch ID, parent checkpoint SHA and parent batch ID;
- architecture/tokenizer fingerprints;
- source corpus digest and source-family IDs;
- train/validation/test split digests and split policy version;
- MRKE round identity and prior-ledger digest, if applicable;
- code commit, environment, seed, optimizer/scheduler config and compute budget;
- approval/provenance and privacy-review status.

No evaluation/test split may enter replay. Replay insertion requires explicit approval, source provenance and `source_split=train`. Deduplication must cover exact content and stable source families; semantic deduplication remains a separate measured feature, not implied by SHA-256.

**Formal-batch minimum:** provisionally require at least **500 eligible, unique, quality-approved training examples** after deduplication and exclusion of validation/test material. A batch below this threshold may run only as a pipeline/smoke exercise and must be labelled `PIPELINE_ONLY`, never `EVIDENCE_OF_LEARNING` or promotion-eligible. The 500-example floor is a conservative operational gate, not a universal statistical guarantee: before any claim of efficacy, perform a power/precision analysis using task variance, effect size and independent source-family count. If that analysis requires more than 500, the higher requirement applies. Count independent source families as well as rows; 500 near-duplicates are not 500 independent examples.

Every run reports two separate outcomes:
- **Pipeline validity:** did ingestion, training, checkpointing and evaluation execute correctly?
- **Learning evidence:** is the measured improvement distinguishable from uncertainty and the no-training control?

A successful pipeline run must never be reported as proof that the batch improved model capability.

## 4. Replay mixture

Treat 80% new / 20% replay as an initial experiment arm, not a permanent constant.

Implement a deterministic interleaving sampler that:
- accepts a target replay fraction in [0, 1);
- interleaves new and replay batches throughout the epoch rather than appending replay at the end;
- uses task-family-balanced replay sampling and stable per-epoch seeds;
- records actual new/replay examples, tokens and optimizer updates (not only requested counts);
- handles short/empty replay buffers explicitly and reports the achieved ratio;
- is resumable without replaying the same random sample stream after a checkpoint restart.

Run controlled arms at matched compute: new-only; replay at 10%, 20%, 30%; and a **NO-TRAIN control** that evaluates the parent checkpoint unchanged on the same frozen evaluation suite. The no-train arm is essential to estimate whether the new batch and training intervention create value beyond seed, evaluation noise or unrelated variation. Where relevant, also run a replay-only diagnostic. Compare at equal optimizer steps and separately at equal token/FLOP budgets. Do not equate example-count ratio with token ratio when sequence lengths differ.

## 5. EWC protocol and recurrent-weight risk

- Estimate diagonal Fisher on a frozen, approved anchor set representing retained capabilities.
- Persist Fisher objective, sample count, anchor parameter digest, architecture fingerprint and anchor dataset digest.
- Validate exact parameter names/shapes and finite non-negative Fisher values.
- Test at least EWC strengths 0 / low / medium / high on matched runs.
- Avoid treating a raw numeric strength as portable across model scale, loss reduction, batch size or task mixture. Calibrate against old-task retention and new-task learning.
- Preserve the prior EWC anchor/state and record any consolidation/merge operation; never silently replace the anchor with the latest checkpoint.
- Report EWC penalty separately from task loss and track its gradient/compute overhead.

**Recurrent/shared-weight caveat:** if the first production model uses recurrent refinement or reuses the same parameter tensors over multiple reasoning cycles, ordinary parameter-diagonal Fisher may collapse importance across cycle positions. A parameter's sensitivity at cycle 1 may differ materially from its sensitivity at cycle 4. Therefore EWC is NOT presumed effective under recurrent execution. Before enabling EWC as a retention guarantee, run matched ablations on the actual recurrent forward path: per-cycle/per-depth Fisher diagnostics versus aggregated Fisher; cycle-conditioned old-task retention; gradient/penalty stability; and new-task learning. If cycle-conditioned attribution cannot be represented, document that limitation and do not claim EWC protects cycle-specific behavior. Keep the 48-layer base architecture fixed during this experiment.

## 6. Learning-rate and optimizer continuity

For each new batch, support two explicitly named policies:
- `CONTINUE_OPTIMIZER`: restore optimizer state and apply a controlled learning-rate transition/warmup.
- `RESET_OPTIMIZER`: retain model weights but initialize a fresh optimizer and record why.

The policy must be selected before training and included in the run manifest. Compare both when batch distribution shifts materially. A warmup schedule must be defined in optimizer steps, logged, and checkpointed. Never claim optimizer-state continuity if only model weights were restored.

## 7. Independent evaluation, hard gates and promotion

### 7.1 Evaluation authorship and custody

The benchmark must be independent of model training and tuning:

- Evaluation items and scoring rubrics are authored by a party independent of the model trainer; preferably the relevant business/domain owner or a separately governed evaluation team.
- The complete initial benchmark is generated and frozen **before batch 1 training begins**. Its item manifest, rubric, generator/version where applicable, and answer-key/scoring artifact receive cryptographic fingerprints and a timestamped custody record.
- Trainers must not be able to edit, selectively remove, or inspect sealed test answers. Evaluation execution is performed by a controlled evaluator or harness and returns scores/diagnostics without exposing the sealed answer key.
- The benchmark is immutable. Any correction requires a new benchmark version, independent approval and a documented reason; never silently mutate the original frozen set.
- Any evaluation/test item or answer entering training, replay, prompt construction, manual tuning or model selection contaminates that benchmark. It is permanently marked `CONTAMINATED` and cannot be used as a clean promotion test. There is no intermediate “tuning-only but still valid” status.
- Maintain a separate development set for debugging/tuning. Development data is not evidence for final promotion. Keep the final sealed test set inaccessible to training and tuning.
- Record author identity/role, independence declaration, domain coverage, source provenance, rubric version, benchmark fingerprint and access log. Resolve conflicts of interest before the benchmark is accepted.

A model-generated benchmark may be used for development or augmentation, but it is not an independent final benchmark unless an independent domain party reviews, validates and freezes the items and scoring criteria before training.

### 7.2 Pre-registered weights and non-compensatory hard floors

Before the first training run, publish and freeze:
- each metric definition, direction, normalization method and evaluation procedure;
- every aggregation weight (w_i);
- resource penalty coefficient (lambda), units and measurement method;
- confidence interval / repeated-seed procedure;
- protected capability list and hard regression floors;
- promotion threshold and multiplicity handling for multiple metrics.

The values cannot be changed after candidate results are observed. If a change is necessary, create a new policy version and evaluate future candidates under it; do not retroactively re-score an existing candidate to make it pass.

Critical capabilities use **non-compensatory hard gates** outside the weighted score. A candidate that breaches any hard floor is rejected regardless of gains elsewhere. For example, a domain may pre-register a minimum accuracy floor such as 95% for a critical calculation task if the domain owner validates that threshold and the benchmark supports a sufficiently precise estimate. Do not treat 95% as a universal threshold for every task.

Only after all hard gates pass may the frozen weighted score be calculated:

`net_gain = sum(pre_registered_weight_i * normalized_delta_i) - pre_registered_resource_penalty`

This score is advisory within the pre-registered policy and cannot override a hard-floor failure. Publish the weights and thresholds before training so the party controlling the score cannot choose a winner after seeing results.

### 7.3 Evaluation dimensions

Use the independent frozen benchmark suite, never added to replay. Maintain separate:
- new-batch learning evaluation;
- old-capability retention evaluation;
- held-out generalization/composition evaluation;
- safety, provenance and abstention evaluation;
- resource evaluation (tokens, FLOPs where available, wall time, peak memory, energy where measurable).

Normalize metrics before aggregation. A promotion decision must include per-family deltas and confidence intervals or repeated-seed uncertainty where applicable. A single scalar net-gain score cannot override hard regression floors.

Candidate promotion requires all of:
1. architecture/tokenizer compatibility;
2. training artifact and dataset fingerprint verification;
3. no hard regression-floor breach on protected old capabilities;
4. positive pre-registered weighted net gain, with uncertainty reported;
5. improvement over the NO-TRAIN control under the pre-registered statistical criterion;
6. no safety/provenance regression;
7. independent evaluation custody and clean benchmark status;
8. evaluation report and reproducibility manifest present;
9. checkpoint round-trip and inference smoke pass.

If any hard gate fails, candidate remains rejected/quarantined; the last accepted checkpoint remains the production candidate. Rollback must switch an immutable accepted-checkpoint pointer, not overwrite the old checkpoint.

## 8. Required checkpoint package and rejected-batch pool

Each candidate package:

```
batch_NN/
  data/
    source_manifest.json
    split_manifest.json
    sha256.json
  tokenizer/
    tokenizer.json
    tokenizer_metadata.json
  checkpoint/
    model.pt
    optimizer.pt
    scheduler.pt
    ewc_state.pt
    replay_buffer.pt
  config.json
  eval.json
  regression.json
  lineage.json
  decision.json
  MANIFEST.sha256
```

The package must be reproducible and immutable. Model inference weights and training-resume state may be separate artifacts, but both must identify the same run and model fingerprint. A missing evaluation or manifest means NOT_PROMOTABLE.

**Rejected batches are retained, not discarded.** Preserve their immutable raw/normalized artifacts in a governed candidate-data pool with:
- `training_status=rejected` (or `quarantined` for unresolved safety/provenance issues);
- exact rejection reason codes and evaluator report;
- source/data fingerprints, consent and provenance metadata;
- the failed policy/benchmark version and parent checkpoint;
- re-entry conditions, such as a future improvement in a protected old capability or a new approved policy version.

A rejected batch must not automatically enter replay or be silently retrained. Reconsideration creates a new candidate run with explicit approval and a new lineage entry; the original rejection record remains immutable. Retention is subject to privacy, consent and deletion obligations.

## 9. Forgetting monitor and staged execution order

The monitor periodically evaluates a small, independently selected sentinel set from protected old capabilities during training. Sentinel items are distinct from the sealed final benchmark where feasible; if any are exposed to training operators or used for control decisions, classify them as a development/monitor set, not as the untouched final test. Define alert thresholds before training. On threshold breach: pause candidate training, preserve the current checkpoint, run the full independent regression suite, and either adjust the candidate experiment or reject it. Monitoring is an early-warning mechanism, not final promotion evidence.

Required execution order:

1. **Freeze base fingerprint:** 48-layer model config, width, tokenizer artifact and parameter schema; validate tokenizer choice before batch 1.
2. **Create and seal independent benchmark:** independent authorship, rubrics, hard floors, pre-registered weights and fingerprints all locked before batch 1.
3. **Build immutable version package:** source/split manifests, checkpoint lineage, hashes and recovery tests.
4. **Implement forgetting monitor:** early-warning sentinels, pause behavior and regression escalation.
5. **Complete MRKE integration:** round identity lineage, prior-ledger pinning and batch transition without rewriting historical round records.
6. **Run powered experiments last:** only when the formal batch minimum and power/precision requirements are met; include all four required arms: NO-TRAIN, new-only, new+replay, new+replay+EWC. Add replay-ratio/EWC-strength sweeps only within the pre-registered compute budget.

### Acceptance criteria

- Batch 2 can resume batch 1's exact model/optimizer state with a different corpus digest, while altered tokenizer or architecture is rejected.
- Round 2 can continue only with correct parent checkpoint and prior ledger lineage; round 1's identity and ledger remain unchanged.
- Replay batches are interspersed, target and achieved example/token ratios are reported, replay never contains validation/test data, and resumed sampling matches uninterrupted sampling.
- EWC is only claimed effective after matched experiments on the actual forward path, including recurrent-cycle diagnostics if weights are shared across cycles.
- Benchmark is independently authored, frozen and fingerprinted before batch 1; any contamination invalidates it for clean promotion.
- Pre-registered weights and hard floors cannot be changed after results are seen; hard-floor breach always rejects.
- A candidate must outperform the NO-TRAIN control under the declared statistical criterion.
- A deliberately regressive candidate is rejected; the previously accepted checkpoint remains loadable byte-for-byte.
- A rejected batch remains in the candidate pool with reason and re-entry conditions, without automatic replay admission.

## 10. Explicit non-claims

Until the above gates and matched-budget experiments pass, do not claim:
- that the model has learned general language competence from the first small batches;
- that 80:20 is optimal;
- that EWC prevents forgetting in this model, especially under recurrent/shared-weight execution;
- that MRKE rounds produce knowledge gain over ordinary epochs;
- that a 500-example batch automatically provides adequate statistical power;
- that the current checkpoint is production-ready;
- that a green focused workflow proves full repository regression or model quality.

## 11. Implementation status update (2026-12-16)

The following implementation slices have been submitted as separate Draft PRs and must not be treated as merged/released capabilities until their exact-head CI and review gates pass:

- **Base fingerprint primitives:** canonical architecture/tokenizer fingerprints and parameter-schema validation are implemented in `adgi/native_fingerprints.py`.
- **Checkpoint identity integration:** native checkpoints can persist and validate the frozen base fingerprint. A new batch corpus digest is deliberately excluded from base identity; tokenizer/architecture drift remains a hard rejection.
- **Immutable tokenizer artifact path:** `adgi/native_tokenizer_artifact.py` provides versioned SHA-256 integrity and no-overwrite publication; the native pretraining CLI exposes explicit artifact load/first-create flags. This is an explicit path; legacy invocations without artifact flags are not silently migrated.
- **Interleaved replay API:** `train_native_transformer()` supports deterministic interleaving and a requested example-level `replay_fraction`; actual example and effective-token ratios are recorded separately. Short replay buffers may yield lower realized ratios.
- **Optimizer policy API:** `CONTINUE_OPTIMIZER` restores optimizer moments; `RESET_OPTIMIZER` restores model weights but starts without prior optimizer moments. The chosen policy and actual action are recorded.
- **Linear LR warmup:** `lr_warmup_steps` applies a step-based linear warmup; progress and base learning rates are checkpointed. Resume continues the warmup by default; changing the warmup contract requires explicit `restart_lr_warmup=True`.

The following remain incomplete and are not implied by the above slices:

1. A governed immutable artifact registry and full model/tokenizer/version package promotion service.
2. A CLI-level approved replay-buffer ingestion/export workflow with source approval and privacy controls.
3. Full scheduler-family selection/calibration and scheduler-specific state checkpointing beyond the current linear warmup counter/base-LR contract.
4. MRKE ledger generation, signing/custody and end-to-end CLI orchestration. The checkpoint transition gate itself is implemented below.
5. Periodic sentinel execution, independent sealed benchmark custody, statistical power/precision analysis, matched-compute execution of all four training arms, and atomic promotion/rollback. The score adjudicator itself is implemented below.
6. Adequately powered learning/retention experiments. CI and synthetic mechanism tests are pipeline evidence only, not proof of generalized capability gain.

Canonical base architecture remains 48 layers. No tokenizer vocabulary change, model architecture change, or production promotion is authorized by these implementation slices.

### MRKE cross-round checkpoint transition contract

The native checkpoint loader supports an **explicit**, opt-in transition from round N to round N+1. Ordinary resume remains strict same-round identity equality.

For a permitted transition, the child round metadata must pin all of the following:
- `parent_round_id`: exactly the saved checkpoint's `round_id`;
- `parent_checkpoint_sha256`: SHA-256 of the exact parent checkpoint file supplied for resume;
- `prior_ledger_digest`: exactly the parent's saved `output_ledger_digest`;
- `prior_extractions_ref`: stable reference to the immutable prior ledger artifact.

The parent checkpoint must have been saved with its `output_ledger_digest`. The transition flag is `allow_multi_round_transition=True`; without it, round mismatch remains rejected. Skipping rounds, mismatched parent identity, missing ledger pins, altered checkpoint bytes, or ledger digest drift all fail closed. Historical parent checkpoint metadata is read-only and is never rewritten to the child round.

This mechanism only authorizes the lineage transition and restores the parent model/optimizer state according to the separately selected optimizer policy. It does not itself create, validate, or sign the extraction ledger; the ledger producer/custodian must supply the digest and immutable reference. It is not proof of knowledge transfer or reduced forgetting.

## Forgetting monitor implementation slice (2026-12-16)

The new `adgi/forgetting_monitor.py` module adds a frozen-protocol adjudicator for task-level old/new capability scores:

- `build_forgetting_protocol()` freezes the benchmark digest, retained/new task roles, positive task weights, retained-task minimum score floors, optional maximum regression limits, penalty lambda, minimum net gain and NO-TRAIN drift tolerance. It returns a canonical protocol SHA-256.
- `evaluate_forgetting_sentinels()` requires exact task-ID coverage and normalized finite scores in [0,1] for parent, matched NO-TRAIN and trained candidate arms.
- It rejects a noisy/invalid NO-TRAIN control when its maximum task drift from the parent exceeds the pre-registered tolerance.
- It computes weighted new-task gain against NO-TRAIN, weighted positive retained-task regression, and `net_gain = new_gain - lambda * old_regression`.
- Retained-task minimum score floors and maximum regression limits are hard gates; gains on new tasks cannot compensate for violating them.
- The result is only `ELIGIBLE_FOR_SEPARATE_PROMOTION_REVIEW` or `REJECT_CANDIDATE`; it never promotes a checkpoint.

Tests cover successful adjudication, hard-floor non-compensation, NO-TRAIN drift, protocol tampering, exact task coverage and invalid numeric scores. Native Transformer CI now has a dedicated step for these tests.

**Limits:** this is the metric/protocol adjudication layer, not benchmark execution or independent benchmark custody. It does not generate a sealed dataset, estimate statistical power/confidence intervals, verify source-family independence, run the four training arms, or perform atomic promotion/rollback. A valid protocol hash is an integrity check, not proof that the protocol was independently authored or frozen before training. No learning or retention improvement is claimed from unit tests.

## Immutable training version package implementation slice (2026-12-16)

The new `adgi/native_version_package.py` creates and verifies a content-addressed `MANIFEST.json` for one training run. The required artifact inventory binds:
- model checkpoint;
- frozen tokenizer artifact and its internal tokenizer identity digest;
- base architecture/tokenizer fingerprint manifest;
- source manifest and training-data fingerprint;
- split manifest and its file digest;
- training report;
- frozen evaluation protocol and its protocol identity digest;
- evaluation report, including a reference to the exact evaluation protocol digest.

The package metadata also records run ID, code commit, Python/PyTorch versions, seed, base/tokenizer fingerprints, training configuration and optimizer policy. Optional artifacts include optimizer state, replay buffer, EWC state and a parent checkpoint; when a parent checkpoint is included, its digest must be pinned in metadata.

Creation rejects missing/unknown artifacts, duplicate paths, path traversal, symlinks, mismatched source/split/evaluation/tokenizer/base identities and attempts to overwrite an existing manifest. Tokenizer validation reuses the official tokenizer artifact loader, and evaluation protocol validation reuses the strict frozen-protocol validator. Verification re-hashes every artifact and checks the package digest and cross-artifact identity links.

Artifact reads use directory-relative opens with `O_NOFOLLOW` / `O_DIRECTORY`, then hash, size-check and parse the same byte snapshot. The package fails closed on platforms without those flags. This closes symlink/path replacement between path validation and file open; it does not prevent an external hard-link alias from modifying the same inode after the snapshot. A later verification detects any changed artifact bytes.

This is a manifest integrity layer, not a signed package, registry, atomic production pointer or rollback service. Training-report integrity is currently byte-level only; it is not yet semantically cross-checked against the run ID, code commit, seed, training config and checkpoint internals. Source and split checks bind declared fingerprints but do not independently prove source quality or absence of data leakage. The package cannot prove artifact authorship, custody, benchmark independence or pre-training registration.

Focused tests cover round-trip verification, artifact tampering, immutable manifest publication, parent-checkpoint pinning, unsafe/duplicate paths, evaluation protocol linkage and unknown metadata. Native Transformer CI has a dedicated package-integrity test step.


## Atomic version registry and promotion/rollback (2026-12-16)

The `adgi/native_version_registry.py` layer consumes verified immutable version packages; it does not replace package construction or the frozen forgetting evaluator.

- Registration verifies the package manifest and every bound artifact, then copies the package into a content-addressed registry directory. Re-registering the same package digest is idempotent.
- Promotion requires the caller to provide the expected current active-package digest (compare-and-swap) and a non-empty audit reason. A stale writer is rejected.
- The active pointer is written through a same-directory temporary file, fsync, and atomic replacement while holding a process lock.
- The event journal is append-only through the registry API and hash-chained. Promotion records use an intent/commit pair. If a process stops after pointer replacement but before the commit event, the next mutation reconciles the pending intent only when the pointer exactly matches it; mismatches fail closed.
- If a process stops after writing the intent but before replacing the active pointer, the operation remains pending. An explicit `abort_pending_promotion` action can close it only after confirming the pointer still equals the recorded prior digest; it appends a linked abort event and never guesses or silently reverses a completed pointer swap.
- Journal appends loop until all bytes are written before fsync, so a short write does not leave a truncated partial event.
- The current lock implementation uses POSIX `fcntl.flock`; this registry implementation is Linux/POSIX-scoped and does not claim Windows lock portability.
- Rollback targets an already registered package, re-verifies it, requires the expected current digest, and creates a new generation and audit events. It never rewrites prior events or historical package contents.
- Registry verification re-hashes every registered package, including inactive versions, and validates the journal event schemas and intent/commit linkage.

**Trust boundary:** package hashes and the event hash chain provide integrity/tamper evidence, not cryptographic signatures, trusted timestamps, independent custody, or authorization. A privileged writer able to rewrite the whole journal can recompute an unsigned hash chain. The registry does not automatically promote a candidate merely because the forgetting evaluator marks it eligible; promotion remains a separate explicit decision. No model-quality or retention gain is implied.
