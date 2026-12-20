# Native ADGI test-evaluation provenance audit v0.1

## Status

Research/audit specification. This document does not claim that test metrics are independently reproducible yet, and it does not change the training or evaluation implementation.

## Current execution path

### Non-streaming trainer

`experiments/adgi_model_output/train_native_code_lm.py`:

1. Loads the raw corpus and computes `corpus_sha256` over ordered document IDs and exact source text.
2. Deterministically groups exact NFC/whitespace-normalized duplicate documents and assigns content groups to train, validation, and test.
3. Builds encoded examples from the test split.
4. Loads the selected `best.pt` model state and calls `evaluate(model, examples["test"], ...)`.
5. Writes test NLL, perplexity, active-code count, and example count into `training_report.json`.
6. Records `test_evaluated_checkpoint` with the best checkpoint filename, SHA-256, and epoch.

The report also records split document IDs and a digest of the split-ID manifest. It does not preserve the exact test text or encoded test examples as a separately verifiable artifact.

### Streaming trainer

`experiments/adgi_model_output/train_native_code_lm_streaming.py`:

1. Pins a prepared shard generation and validates its manifest/shard hashes.
2. Evaluates the selected best model against `test.jsonl` using the streaming evaluator.
3. Writes test metrics and the shard manifest/shard hashes into `stream_training_report.json`.
4. Records the best checkpoint identity in `test_evaluated_checkpoint`.

The report binds the test run to the best checkpoint, and reports shard hashes, but does not currently preserve an independently consumable test-data artifact alongside the report.

## What the current verifier proves

`verify_native_code_training_report.py` currently checks:

- report schema and non-empty, consecutive history;
- best epoch agrees with the minimum validation NLL in report history;
- last/best checkpoint files exist and match their manifest SHA-256;
- checkpoint epochs and validation metrics agree with the report/history;
- `test_evaluated_checkpoint` exactly identifies the verified best checkpoint.

This is meaningful artifact-integrity and model-identity verification. It does **not** prove that the numeric values in `report["test"]` were actually produced by evaluating the identified checkpoint on the declared test split. The verifier currently trusts the report's test metric payload after checking only that it is a mapping.

## Required next contract

Do not treat a report field as independent evidence merely because the same report contains a digest for it. The next implementation should create a test-evaluation evidence bundle with separately addressable inputs and outputs:

1. **Immutable test-data artifact**
   - Non-streaming: serialize the exact test documents (document_id and original text) to a canonical UTF-8 JSONL artifact.
   - Streaming: preserve or copy the exact pinned generation's `test.jsonl` bytes to the report output directory.
   - Record the artifact filename, byte length, SHA-256, record count, and source corpus/shard identity.
   - Use atomic write/copy semantics; do not overwrite a valid prior artifact before the new artifact is complete.

2. **Evaluation identity**
   - Best checkpoint filename, SHA-256, and epoch (already present in `test_evaluated_checkpoint`).
   - Codebook digest and model configuration.
   - Evaluator implementation/schema version.
   - Device type and evaluation batch size.
   - Explicit split name `test`; no training-time augmentation or shuffle.

3. **Evaluation accounting**
   - Number of examples and active target code units.
   - Sum of per-batch NLL multiplied by active target count, before division.
   - Final NLL per code and perplexity.
   - Reject non-finite values and zero active target count.

4. **Independent replay**
   - Add a verifier/replay mode that loads the exact checkpoint, codebook metadata, and test-data artifact, rebuilds test examples using the recorded deterministic rules, and recomputes metrics.
   - Compare integer accounting fields exactly.
   - Compare floating-point metrics with a documented tolerance appropriate to the declared device/runtime. Do not claim cross-device bitwise equality.
   - The replay must not trust the report's claimed test metrics as inputs to its own calculation.

5. **Integrity and trust boundary**
   - Hashes detect accidental or adversarial modification only when the expected digest is itself trusted. A report and its adjacent artifacts can be rewritten together; therefore this bundle is reproducible evidence, not a cryptographic attestation of the training host.
   - For stronger provenance, publish the report and evidence artifact digests through the CI run summary/artifact metadata or a signed attestation outside the mutable output directory.
   - Preserve raw test data privacy/licensing constraints; if the test data cannot be exported, record a stable external dataset reference and clearly label replay as unavailable.

## Acceptance criteria

- Both trainers emit the same versioned evidence schema with the appropriate data-source identity.
- A clean replay reproduces example count, active-code count, NLL, and perplexity within the declared tolerance.
- Mutating test-data bytes, checkpoint bytes, codebook metadata, model configuration, or evaluator schema causes replay to fail before accepting metrics.
- Mutating only the report's test metrics causes replay to fail.
- A report with missing evidence is rejected by strict verification, while any legacy compatibility mode is explicitly labelled as integrity-only and never described as independent metric verification.
- Tests cover both regular and streaming training, malformed evidence, digest mismatch, count mismatch, metric mismatch, and path traversal.
- CI runs the focused verifier and trainer suites before the evidence contract is considered validated.

## Decision

Current status: **checkpoint-bound, not independently replay-verified**.

The next code change should implement the evidence artifact and replay path in both trainers and the verifier. Do not mark the test metrics independently verified until CI demonstrates successful replay and the negative tampering tests.


## Implementation update (2026-12-20)

The first implementation slice is now present on the PR branch:

- Both training paths preserve test inputs and codebook metadata as separate, SHA-256-bound artifacts.
- The streaming path copies the pinned `test.jsonl` as bytes through an atomic writer, avoiding newline or text-decoding transformations.
- `replay_native_code_test_evaluation.py` reloads the best checkpoint and preserved inputs, then recomputes NLL, perplexity, active-code count, and example count.
- Replay rejects mismatches in integer counts and floating metrics (currently `rtol=1e-5`, `atol=1e-7`).
- The report verifier now labels its own result as artifact-integrity/input-preservation only and explicitly reports `test_metrics_replay_verified=false`. Only the replay command reports that flag as true after recomputation.
- The regular-trainer end-to-end test performs a successful replay and then changes the report's test NLL to confirm replay rejects the tampering.
- Verifier fixtures now include preserved data/codebook artifacts; JSONL fixture newline encoding was corrected after CI exposed a literal-backslash-n defect.

This implementation is **not yet declared CI-validated**. At the time of this update, earlier CI runs failed on the missing/invalid evidence fixtures, and the newest corrective commits are still awaiting their own complete Actions results. Streaming replay also needs a dedicated end-to-end run in addition to the current regular-trainer replay test.

The decision therefore remains: **replay capability implemented, independent replay validation pending CI**.


## CI follow-up (2026-12-20)

The regular and streaming end-to-end replay paths, including rejection of tampered reported NLL, passed both Push and PR Actions for commit `cc52c07d58cc6a06f3a378f8b9c3dfb4e17172ec`. The source-corpus identity binding and verifier-scope labeling were included in that successful run. Windows generation-lock jobs also passed.

After that green point, the branch added:
- a byte-exact atomic-copy test for streaming evidence;
- explicit accumulated `nll_sum` output from both evaluators and replay comparison;
- a negative streaming replay test for a tampered accumulated NLL.

Those later additions are awaiting their own complete CI results. Thus the replay mechanism itself has passed regular and streaming end-to-end CI, while the newest accounting additions are still pending validation.


## CI follow-up (2026-12-20, verified through PR head)

The later accounting changes are no longer pending:

- Both regular and streaming evaluators emit the accumulated `nll_sum`, and the replay compares it in addition to example count, active-code count, normalized NLL, and perplexity.
- The streaming end-to-end test mutates the reported accumulated NLL and confirms replay rejects it.
- GitHub Actions completed successfully for commit `43f927a306cf5540a2c358c0e70cd82f9227607d` on both Push and Pull Request events.
- The subsequent PR workflow for `8a5efb90d263c0e9e928fe7b0cfe842b4458816f` also completed successfully. The PR remains Draft/Open/unmerged.

Accordingly, the replay implementation and the accumulated-NLL additions are CI-validated on both training paths. This establishes deterministic replay within the tested environment and declared tolerance; it is not cross-device bitwise reproducibility or an external cryptographic attestation.

## Remaining configuration-binding audit

The current replay reads `training_config.batch_size` and `test_evaluation_evidence.max_sequence_length` from the report, then uses those values to rebuild/evaluate the test set. The evidence currently records `batch_size` as well, but replay does not compare the two declarations. The verifier also does not yet establish a complete equality contract between report-level `model_config` and the selected checkpoint's `model_config`, nor does the evidence schema carry an explicit evaluator implementation version/device-runtime identity.

These are remaining provenance-hardening items, not failures of the already-green replay tests. Before treating the bundle as a fully frozen evaluation protocol, add strict type/range validation and equality checks for duplicated configuration fields, bind model configuration to the checkpoint, and version the evaluator semantics. Continue to label the existing verifier as integrity/input-preservation only; only successful independent replay may set `test_metrics_replay_verified=true`.


## Evaluator/runtime identity contract (evidence schema v2)

The follow-up hardening now versions the evaluation semantics separately from the evidence container:

- Evidence schema: `adgi-native-code-test-evidence-v2`.
- Evaluator implementation contract: `native-code-test-evaluator-v2`.
- Runtime identity records the PyTorch version and device type used for the original evaluation.
- The independent replay rejects an unsupported evaluator version, a different device type, or a different PyTorch version before recomputing metrics. This avoids silently treating a CPU/GPU or framework-version change as the same evaluation protocol.
- The report verifier checks the presence and basic shape of this runtime identity, while replay performs the exact runtime match. The verifier remains integrity/input-preservation only and does not claim metric replay.

Negative tests cover unsupported evaluator versions, missing runtime identity, and replay under a different recorded PyTorch version. Regular and streaming end-to-end replay tests remain the acceptance path. This contract intentionally does not promise bitwise reproducibility across different devices or PyTorch versions; those combinations require a separately defined tolerance/compatibility policy rather than implicit acceptance.

## CI follow-up: evaluator/runtime identity contract validated

The evaluator/runtime identity contract in evidence schema v2 has now passed the current PR-head workflow:

- Commit: `4b3023aeb860f139ad672db76018ef14c638109a`.
- Pull-request workflow run: `50605446586`, conclusion `success`.
- Linux `native-code-model` job: `156149615772`, conclusion `success`.
- Windows `windows-generation-lock` job: `156149615481`, conclusion `success`.
- The regular trainer suite ran 16 tests; the streaming trainer suite ran 5 tests; the independent report-verifier suite ran 25 tests. Each reported `OK` in the job log.
- The regular replay test also rejects a report whose recorded PyTorch version is changed; the verifier suite rejects missing runtime identity and unsupported evaluator versions.

This validates the current declared identity contract (evaluator version, PyTorch version, and device type) on the CI environment. It does not bind the evidence to a cryptographic source-code attestation, and it does not establish cross-device or cross-PyTorch-version replay equivalence. The report verifier remains integrity/input-preservation only; independent metric verification still requires the replay command.


## Evaluator source-content identity (2026-12-20)

The evidence schema v2 now carries an explicit evaluator source-content identity, computed by `evaluation_source_identity` in `experiments/adgi_model_output/native_code_evaluation_contract.py`.

The identity is a SHA-256 manifest over an allowlisted set of source files. It includes:
- the selected regular or streaming trainer module;
- the independent replay implementation and the source-identity contract itself;
- the native corpus example iterator;
- the natural-language codec and code embedding interface;
- the native Transformer and checkpoint loader;
- the streaming JSONL reader used by the streaming evaluation path.

The manifest stores each relative source path and its SHA-256, then hashes canonical sorted JSON of that mapping. The report verifier recomputes and compares the complete manifest. The independent replay repeats the comparison before loading and evaluating the preserved test inputs. A changed file, missing file, altered per-file digest, altered aggregate digest, or changed manifest membership therefore fails closed. Negative tests mutate the recorded source identity for both regular and streaming replay; the report-verifier suite also rejects a modified source identity.

### CI evidence

For commit `8cf1305df102462a0f9509866074169248902f1b`:
- Push workflow `50606198028`: SUCCESS.
- Pull-request workflow `50606201464`: SUCCESS.
- Linux `native-code-model` and Windows `windows-generation-lock` jobs: SUCCESS.
- Independent report-verifier suite: 26 tests, OK; this includes `test_rejects_evaluator_source_identity_mismatch`.
- Regular trainer suite: 16 tests, OK.
- Streaming trainer suite: 5 tests, OK.
- The regular and streaming end-to-end replay tests both execute in the green workflow.

### Scope and limitations

This is a content-hash identity check over a deliberately enumerated source manifest. It is materially stronger than a manually maintained evaluator version string, but it is **not** a signed build attestation, trusted remote execution proof, complete Python/runtime dependency closure, or defense against an actor who can modify both the source tree and report. It does not bind the Python interpreter, PyTorch binary, native libraries, operating system, or every transitive third-party dependency. Runtime compatibility remains separately pinned to the recorded PyTorch version and device type.

The manifest is an explicit source allowlist, not an automatically generated transitive import graph. If evaluation behavior begins depending on another repository module, that module must be added to the allowlist and covered by tests. The verifier still checks report/artifact integrity and preserved-input provenance; only independent replay sets `test_metrics_replay_verified=true`.

Accordingly, the current status is: **regular and streaming metric replay, runtime identity, and allowlisted evaluator source-content identity are CI-validated; signed provenance and full environment reproducibility remain out of scope.**

## Frozen deterministic evaluation configuration (2026-12-20)

The evidence bundle now records an explicit `adgi-native-code-evaluation-config-v1` contract. Its fields are:

- `batch_size`: positive integer copied from the training configuration;
- `max_sequence_length`: positive integer copied from the model configuration;
- `seed`: strict integer copied from the training configuration (used by the streaming evaluator);
- `record_order`: fixed to `source`;
- `drop_last`: fixed to `false`;
- `shuffle_buffer_size`: fixed to `0` for test evaluation.

The regular and streaming trainers construct this configuration before evaluating the held-out test split and use its batch/length settings; the streaming trainer also uses its shuffle-buffer setting. The report verifier independently reconstructs the expected configuration from the report's training/model configuration and rejects any missing, altered, or internally inconsistent declaration. The replay implementation consumes the frozen batch/length/seed/shuffle settings rather than independently re-deriving them from unrelated report fields.

The test suite includes negative cases for altered shuffle configuration and altered seed, plus the end-to-end regular/streaming replay paths. This makes the declared deterministic evaluation protocol explicit and tamper-evident relative to the repository source and report. It is not a signed attestation that a remote process actually executed those instructions; the independent replay remains the evidence that the preserved inputs and selected checkpoint reproduce the reported test metrics.

Implementation commits: `ae9e254c449d57fc32539709b74f5f65743340eb`, `fe9fc9ed3abb4584d85972333880e0d123bd8969`, `ae61019709d38ef728fba2139f36e615213193fc`, `8cc4457619096c77d6fe1feaaec305cd2b925a2f`, `f4a17dd67ab0aac2b3b3cdb960c2820026582443`, and `70950c481f851cd029ff1305bec5d5ecbb125950`. CI validation for the latest code is pending at the time of this documentation update.

## Streaming test-input source-byte closure (2026-12-20)

A source-chain gap was identified in the streaming report verifier: it checked that the evidence's declared source test-shard digest matched the report's shard digest, but did not independently compare that digest with the bytes of the preserved test JSONL used for replay. The streaming trainer copies the original `test.jsonl` bytes unchanged into the report directory, so the verifier now requires:

`evidence.source_test_shard_sha256 == report.shard_sha256.test == SHA256(preserved test_evaluation_data.jsonl)`.

A negative test forges both report/evidence source-shard declarations to the same digest and confirms that the verifier still rejects them because they do not match the preserved input bytes. The regular trainer has a different input representation: it canonicalizes the preserved record list and independently recomputes `test_split_sha256`; that path remains checked against the parsed preserved records.

This closes the specific byte-identity gap for streaming test input. It does not independently preserve or re-hash the original shard manifest file itself; manifest identity is still cross-checked as a declared digest between report and evidence. It also does not establish trusted provenance of the upstream corpus publisher.

Implementation commits: `fbfbe580e9733c688f6837ebc583eeff897c572a` and `2cb27f3da0374469c44012569f7301bd5857d1ab`. The new negative test and verifier change are awaiting CI.

### Preserved source-manifest closure (follow-up, 2026-12-20)

The streaming trainer now copies the exact input `manifest.json` bytes into `test_evaluation_source_manifest.json` beside the preserved test shard. The evidence records the preserved manifest filename and SHA-256. The independent verifier checks all of the following:

1. Preserved manifest bytes match the evidence file SHA-256.
2. That SHA-256 matches both the report's `shard_manifest_sha256` and evidence's `source_shard_manifest_sha256`.
3. The preserved manifest has a supported shard-manifest schema and a `shard_sha256` mapping.
4. Its declared test-shard digest matches the preserved test JSONL bytes, evidence's `source_test_shard_sha256`, and report's `shard_sha256.test`.

The regression fixtures now carry a real preserved manifest; a negative test mutates its bytes without updating the recorded digest and confirms rejection. Another negative test checks that matching forged report/evidence shard hashes cannot override the digest embedded in the preserved manifest.

This binds the report to the exact manifest bytes and to the preserved test-shard bytes. It still does not cryptographically attest who created or published the original manifest/corpus, nor does it retain the train and validation shard contents in the evaluation bundle.

## Original corpus byte identity and split-source binding (2026-12-20)

The corpus shard preparer now emits manifest schema `adgi-native-corpus-shards-v4`. In addition to the three shard hashes and split configuration, it records:

- `source_corpus_sha256`: SHA-256 of the original JSONL file bytes.
- `source_corpus_bytes`: original source file byte length.

Preparation computes the source digest before the first parsing pass, rechecks it between the identity/split pass and the shard-emission pass, and checks both source file identity/size and digest again after shard emission. If the source changes during preparation, publication aborts before updating `CURRENT`. The loader accepts legacy v1-v3 manifests for compatibility, but strictly validates the source digest and byte length for v4. The report verifier also validates these v4 fields in the preserved source manifest.

Regression coverage checks exact source-byte digest/length propagation, rejects a source mutation after the second pass before publication, and rejects malformed v4 source identity metadata.

This adds a stable identity for the exact source file bytes and a mutation guard across the two-pass preparation process. It does **not** retain the original corpus bytes in the evaluation bundle, independently recompute all train/validation/test membership from that corpus, or attest the publisher/origin of the source file. The source hash is an identity commitment, not proof of corpus authenticity. A concurrent writer that changes and restores the source between observations is also outside the guarantee; production preparation should use an immutable input snapshot or filesystem-level read-only source when stronger snapshot semantics are required.

### Independent source-to-shard replay verifier (2026-12-20)

Added `experiments/adgi_model_output/verify_native_corpus_shards.py` and `tests/test_native_corpus_shard_verifier.py`. The verifier requires a v4 immutable generation and a caller-supplied original corpus file. It pins the active generation with a reader lease, validates the manifest and shard hashes, checks the original corpus SHA-256 and byte length, then streams every original record through the same deterministic normalized-content hash split rule. Each original raw JSONL record is compared byte-for-byte, in source order within its assigned partition, against the corresponding shard stream. It independently recomputes per-shard hashes and document counts and rejects missing, extra, altered, or misassigned records. No full corpus or shard is materialized in memory.

Negative coverage includes:
- a different source corpus with the same general shape;
- a shard record changed while its manifest shard hash is also updated, proving that matching hashes alone cannot bypass the source-derived byte comparison.

The verifier is wired into the native-code CI workflow and its push/PR path filters. The source-manifest v4 validation suite completed successfully in PR workflow `50611396972` (Linux and Windows jobs SUCCESS; report-verifier suite 31 tests, shard-preparation suite 33 tests). The newly added source-to-shard verifier tests are awaiting the workflow triggered by the latest commits.

This verifier establishes a reproducible source-to-partition byte comparison **when the original corpus file is supplied**. It does not authenticate the original corpus publisher, guarantee the source file remained immutable outside the verifier's before/after checks, or prove that the corpus itself is free from near-duplicates or source-provenance leakage.

### Training-report-bound source-to-shard replay (2026-12-20)

The streaming trainer now copies two additional immutable lineage identifiers into test-evaluation evidence for v4 shard generations: `source_corpus_sha256` and `source_generation_id`. These identify the original JSONL bytes and the exact immutable shard generation used by that training run.

The report verifier accepts an optional pair of arguments:
`--source-corpus ORIGINAL.jsonl --shard-dir PREPARED_SHARDS/`.
When both are supplied for a streaming report, it independently replays the original corpus against the **recorded generation ID**, then requires the replayed source digest, generation ID, test-shard digest, and exact manifest bytes digest to match the report's preserved evidence. Supplying only one argument is rejected. Regular-training reports do not claim this streaming-shard proof.

To make this robust when `CURRENT` has advanced since training, generation lifecycle now provides `pin_generation(root, generation_id)`, which registers a reader lease for a named immutable generation under the same exclusive lifecycle lock used by current-generation pinning. This prevents GC from deleting the historical generation during verification. The report replay test deliberately publishes a different generation after constructing the report and verifies that the historical generation is still selected by its recorded ID.

Example invocation:

```bash
python -m experiments.adgi_model_output.verify_native_code_training_report stream_training_report.json --source-corpus ORIGINAL.jsonl --shard-dir PREPARED_SHARDS/
```

A successful result reports `source_to_shard_replay_verified: true` and includes the replayed source digest, generation ID, per-shard hashes, and counts. Without the optional original corpus and shard root, the report verifier retains its narrower artifact-integrity/input-preservation scope and does not claim source-to-shard replay.

#### Exact-generation pinning and report cross-binding (follow-up, 2026-12-20)

The streaming report now records `source_corpus_bytes` alongside the original source SHA-256 and `source_generation_id`. The report verifier requires the preserved v4 manifest's generation ID, original source digest, and original source byte length to match those report evidence fields.

The independent replay no longer relies on whichever generation happens to be named by `CURRENT`. It pins the exact generation recorded by the training run through the new `pin_generation(root, generation_id)` reader-lease API. This matters when another corpus preparation has advanced `CURRENT`: historical report verification must still inspect the exact immutable generation used for training, and the reader lease prevents concurrent garbage collection from removing it during replay.

Regression coverage advances `CURRENT` to a later generation after constructing the report, then confirms replay still verifies the original generation; it also rejects report evidence whose source digest disagrees with the preserved v4 manifest.

#### CI evidence for report-bound replay (2026-12-20)

Push workflow `50612047602` for commit `05be36283c2b84edfba38aa5191ac822df544cd7` completed SUCCESS on both `native-code-model` and `windows-generation-lock`. The Linux job explicitly ran and passed:
- named-generation lease tests: 5 tests;
- source-to-shard replay tests: 3 tests;
- native training report verifier: 34 tests, including exact-generation replay after `CURRENT` advances, wrong-source rejection, and report/manifest source-identity mismatch rejection.

The report-bound replay implementation and these regression tests are therefore CI-verified on the Linux job; the Windows generation-lock job also passed. The PR workflow for the latest documentation-only head is still being monitored separately.

### Disk-backed near-duplicate candidate audit (2026-12-20)

Added `experiments/adgi_model_output/audit_native_corpus_near_duplicates.py` with CI tests in `tests/test_native_corpus_near_duplicate_audit.py`. The tool is deliberately an audit-only path: it does not remove records, rewrite source text, or move records between train/validation/test.

Method:
- Reuse the same NFC plus whitespace-normalized disk spool as exact-identity grouping.
- Generate fixed-width UTF-8 byte shingles (default 5 bytes) across I/O chunk boundaries.
- Store distinct per-document shingles and compact document metadata in a temporary SQLite database; the full corpus and full document text are not loaded into RAM.
- Generate candidate pairs by shared-shingle intersection and compute exact Jaccard similarity over each pair's distinct shingle sets.
- Report source corpus SHA-256/byte length, explicit split fractions, both document IDs, similarity, assigned splits, and whether the pair crosses a split boundary.
- Refuse to emit a result if the candidate-pair cap is exceeded, rather than silently truncating the candidate list.

Default threshold is Jaccard 0.85 and the default candidate-pair cap is 250,000. The cap, threshold, shingle width, and split fractions are configurable. Exact normalized duplicates are excluded because they are already grouped by the shard preparer.

This is not semantic duplicate detection. Byte shingles can miss paraphrases, be sensitive to edits and UTF-8 byte boundaries, and do not infer source publisher identity or semantic provenance. Very short documents below the shingle width are not comparable. A high-similarity pair is a review candidate, not an automatic deletion or proof of leakage. This first implementation is a deterministic bounded-memory baseline; large-scale candidate explosion fails closed and requires a separately designed scalable index rather than weakening the cap.

#### Near-duplicate audit CI evidence (2026-12-20)

PR workflow `50612633191` for commit `e7d0db3782d818756b9093cb63a613cf992c416b` completed SUCCESS on Linux `native-code-model` and Windows `windows-generation-lock`. The Linux job ran all five near-duplicate audit tests successfully, including source mutation detection, chunk-boundary shingle generation, candidate-limit fail-closed behavior, and near-duplicate identification. The subsequent SQLite insert-count optimization and duplicate-document-ID rejection have additional commits after this verified SHA; their latest workflow is being checked separately.


### Cross-split source provenance leakage audit (2026-12-20)

Added `experiments/adgi_model_output/audit_native_corpus_source_provenance.py` and its CI suite. This audit consumes an explicit provenance JSONL sidecar with exactly one row for every document in a pinned immutable shard generation. Supported identity keys are `source_document_id`, `document_family_id`, and `canonical_url`. It verifies each shard's SHA-256 against the generation manifest, rejects duplicate or unknown document IDs and incomplete sidecars, and groups each supplied identity by its actual train/validation/test assignment. Any identity appearing in more than one split is emitted as a review finding.

Example:

```bash
python -m experiments.adgi_model_output.audit_native_corpus_source_provenance \\
  --shard-dir PREPARED_SHARDS/ \\
  --generation-id generation-... \\
  --output provenance-leakage-report.json
```

The audit pins the named generation with the lifecycle reader lease, so a concurrent `CURRENT` advance or garbage collection cannot silently switch the target generation. The report binds both the manifest digest and provenance-sidecar digest. It does not infer missing upstream provenance, prove publisher identity, or automatically move/delete documents. A clean result means only that the supplied identity fields show no cross-split group; it is not proof that no semantic or undisclosed-source leakage exists.


### Generation-preserved source provenance intake (2026-12-20)

The corpus JSONL reader now has an opt-in bounded-memory metadata path for three string fields: `source_document_id`, `document_family_id`, and `canonical_url`. It continues to spool the potentially large `text` value to disk and materializes only the small provenance identity strings. Null optional identity fields are treated as absent; non-string identity values and duplicate identity keys are rejected.

During the shard preparer's second pass, it writes a deterministic compact JSONL sidecar named `source_provenance.jsonl` into the same immutable generation as the three data shards. Each sidecar row contains the original `document_id` and any supplied provenance fields. The generation manifest binds the sidecar SHA-256, row count, count of rows with at least one identity, and supported identity-field names. Thus the audit no longer needs a separately assembled sidecar: it defaults to the exact provenance sidecar preserved with the selected generation and requires its bytes to match the manifest digest. An explicitly supplied sidecar is accepted only when its digest matches that same manifest binding.

This change makes provenance metadata available to downstream audits without loading full document text into memory or changing the original shard record bytes. It does **not** yet change the split algorithm: source-family identities are currently audited after the content-hash split, not used as a split-group assignment key. A cross-split family remains a reported leakage risk, not an automatically repaired partition. Existing corpora without provenance fields remain shardable, but the strict provenance leakage audit will reject documents lacking all three identities rather than declaring them clean.

The streaming reader rejects non-string provenance values (except JSON null, which is treated as absent), duplicate provenance keys, and identity values longer than 4,096 characters. This keeps identity extraction bounded independently of document-text size. The shard preparer still preserves original JSONL shard bytes unchanged.

The independent source-to-shard verifier has also been extended to rebuild the provenance sidecar from the original source JSONL during its streaming pass. It compares each generated provenance row byte-for-byte, checks the sidecar row count and SHA-256, and rejects a forged sidecar even when an attacker updates the manifest digest to match the forged bytes. This closes the gap between “the sidecar matches the manifest” and “the sidecar actually reflects metadata present in the original corpus.”

Legacy v4 generations created before the provenance-sidecar field was introduced remain verifiable for source-to-shard byte membership. The verifier reports `source_provenance_verified: false` for those generations. It rejects a generation that still contains `source_provenance.jsonl` after its manifest binding has been stripped, preventing a new-format generation from silently downgrading itself to the legacy path.


#### CI evidence for generation-preserved provenance intake (2026-12-20)

Push workflow `50614080837` completed SUCCESS for the metadata-intake implementation. The Linux job ran the source-provenance leakage suite (5 tests), streaming JSONL reader suite (8 tests, including metadata extraction and non-string rejection), shard-preparation suite (33 tests), and the rest of the native-code regression workflow successfully. The follow-up source-to-shard verifier run `50614184726` (Push) and `50614189231` (PR) also completed SUCCESS on Linux and Windows; the Linux log explicitly passed the new forged-provenance-sidecar test, the 5-case source-provenance audit suite, and the 8-case streaming JSONL suite.

The subsequent compatibility hardening adds explicit legacy-v4 behavior and an in-parser 4,096-character identity bound. These additions were verified in Push workflow `50614429319` and PR workflow `50614433628`; both Linux native-code-model and Windows generation-lock jobs completed SUCCESS. The PR Linux log explicitly passed the legacy-v4 compatibility test, rejection of a stripped provenance binding, and the 4,096-character bound test.
