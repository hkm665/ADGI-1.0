# ADGI 1.0-alpha.89 Release Candidate Integration Ledger

Status: Draft integration candidate; no formal release or deployment.
Created: 2026-12-17
Integration branch: `chatgpt/release-candidate-alpha89-integration-20261217`
Exact parent SHA: `17d7db3598a6b19df8f131a676fe8ac77c87ba28`
Parent branch at creation: `chatgpt/lcsi-canonical-clean-integration-20261215`

## Current authoritative snapshot — 2026-12-19

- PR #133 is open, Draft, and unmerged. Current branch HEAD when this snapshot was refreshed: `57ffddfb5069ce95860598a853f479a028a00b75`; PR base remains `chatgpt/lcsi-canonical-clean-integration-20261215`.
- Exact-current-HEAD workflows are pending: Package Build `50406819881`, Test suite `50406819859`, Native Transformer `50406819936`. No current-HEAD success is claimed until these exact runs complete.
- The last code-bearing candidate snapshot `dbe29b4818e6cf4957d558136aeba60821389398` previously passed Package Build `50384764225`, Native Transformer `50384764498`, and Test suite `50384764130`. Subsequent PR #133 commits have been documentation and evidence-ledger updates; the exact file list must be checked before treating this as a code freeze.
- An installable wheel/sdist artifact exists from the earlier code-bearing snapshot: artifact `17265272036`, SHA-256 `58073f6db31aefc5505385f8e34598755ec57faecb46610a8e75487e0cfd11cd`. It is a temporary Actions artifact, not a permanent GitHub Release or PyPI publication. The current-HEAD package build is pending.
- Canonical Transformer baseline: 48 physical layers. 80-layer work remains research-only.
- Context targets: 128K tokens is the first stable end-to-end acceptance milestone; 256K tokens is the formal first-generation design target; 512K is subsequent research and 1M is the long-term research ceiling. The current runtime uses bounded 4,096-token active windows. Budget accounting and windowed execution exist, but end-to-end 128K capability and 256K semantic qualification are not yet established.
- The native model implementation, tokenizer, training paths, LCSI and causal-memory components exist. No production-quality trained model checkpoint is currently qualified or included in the candidate package; do not claim general language understanding from architecture or synthetic experiments.
- LCSI typed cognitive-state inputs are connected to Native Transformer training and have small-scale training/checkpoint tests. `LongContextCausalTrainer` supports joint Transformer + causal-retrieval memory optimization. The multi-document CMR pretraining runner still needs structured-state support, backend identity metadata, checkpoint/report integration, and end-to-end causal-retrieval tests.
- Mainline reconciliation remains open: main `9ad8e7def7a88aa7c8a7fadafeb9a94055be4e8d` and the candidate have diverged (candidate 1,944 commits ahead / 24 behind at the last compare). PR #133 being mergeable against its selected integration base does not mean it is safe to merge into main.
- `pyproject.toml` declares a Proprietary license, but the candidate tree has no license body. Owner resolution is required; do not invent license terms.

The remainder of this file is retained as historical integration chronology. Any older byte-based context limits or capacity requirements appearing below are obsolete historical constraints and do not participate in current model-context specifications, acceptance gates, or release decisions. Use this snapshot and the current technical-direction document as authoritative.

## Historical release contract snapshot (superseded)

- This is one unified source tree, not a package made from an isolated PR snapshot.
- Canonical Transformer base: 48 layers. 80-layer configurations remain research-only.
- Formal total context-window design target: 256K tokens; first stable acceptance milestone: 128K tokens; 512K is the next research scale and 1M is a long-term research ceiling. These are token budgets, not byte quotas.
- The former 614,400-byte / 600 KiB product constraint is retired. Raw current-user UTF-8 intake has a configurable 4 MiB safety guard (default); aggregate retained source evidence defaults to 64 MiB. Neither byte value defines model context capacity.
- The canonical 48-layer model currently uses a bounded 4,096-token active computation window; do not inflate `max_seq_len` to 256K without a separately validated attention/memory architecture. Every processed token window must execute all 48 physical layers.
- Version target: 1.0-alpha.89 from one canonical version source, but do not stamp or publish until the integrated exact HEAD passes all release gates.
- Software wheel and sdist must install in clean environments. A trained-model package is separate and is not qualified without a real checkpoint and held-out evaluation.
- Checkpoint round-trip must use fresh objects/process semantics and verify identity mismatch rejection before state mutation.
- No PR merge, release, or deployment is implied by this ledger.

## Parent ancestry warning

The chosen parent is the shared base used by PR #71 and PR #90. It is not current `main`.
At the time this ledger was created, comparing `main` (`252a505bab45d05062c34db192658126f63a10c3`) to this parent reported a diverged history (merge base `f92c4c2007ba7f74080f8917818b50a8e76a9a7c`; main 20 commits ahead, parent 1,196 commits ahead).
This branch therefore requires a separately documented mainline reconciliation before any production merge.

## Source inventory and integration disposition

| PR | Exact source HEAD | Scope | Current disposition |
|---|---|---|---|
| #71 | `916ad62bbc6524df9d2970e314858cd3ff0eeb6c` | 48-layer full-context ingress / 600KiB | Candidate foundation; exact-head CI evidence must be rechecked. |
| #87 | `f6c153f034c19c72dfda2b8f8c92f7e9cd8113c8` | Padding-layout invariant chunking | Depends on #71; preserve after conflict review. |
| #89 | `1716c39d5b36d8d0169614cc2da7d11d3876c3e2` | Release-suite contract gaps | Depends on #87; preserve after contract review. |
| #90 | `0604f805a2d2b95ea94e84b042b387d193952c71` | Context/position correctness candidate | CI full-suite and Native passed on exact SHA; compare with #71 before combining. |
| #96 | `8629743a7b309b99508c792e2f33471b545f33a7` | Causal temporal memory runtime | Stacked on #90; full-suite and Native passed on exact SHA. |
| #113 | `a00af118ccc106d9b741a4b009b5f0bfb431ed0a` | Immutable version package manifests | Separate forgetting-monitor ancestry; Native passed; integration conflict review required. |
| #121 | `36b003d4e7cc5bf85ca28ac5febf5184f6b18fac` | Atomic version registry / rollback | Extends #113; Native passed; integrate only after #113 semantics are reconciled. |
| #125 | `ef954d4b3323f5a5a61f27acfed9ec2c02cc2f45` | Causal importance-aware memory retrieval | Depends on #71; mergeability false at inventory time; do not overlay. |
| #126 | `e7bf05ae927f88eaaebb77b52e4a001b0af0248e` | Streaming TBPTT | Depends on #125; Native exact-head run passed; checkpoint round-trip extension from Doubao is separate. |
| #127 | `11ee75dff3c674237787072dd6127036d35ae44d` | alpha.89 package metadata | Based on main; wheel install validation exists only on a different source snapshot; exact-head CI absent. |
| #128 | `87bf55cf2299a4e4a8d3522ca47449322d74c554` | Canonical 48-layer profile | PR closed unmerged; Native exact-head workflow passed. Port only the verified profile/test/doc delta if still needed. |
| #130 | `0ca85f1080fdd47b7413cf9253c6872aee87f7c0` | Tokenizer metadata identity + UTF-8 boundary + benchmark round-trip | Native exact-head CI in progress at ledger creation. |

## Integration actions completed on this branch

- PR #90 exact HEAD `0604f805a2d2b95ea94e84b042b387d193952c71` merged with merge commit `572e2b741848702defe5ab9a32f2864feec5e40b`.
- PR #96 exact HEAD `8629743a7b309b99508c792e2f33471b545f33a7` merged with merge commit `1c0752ae27df54633aea6d1945f97d0d41644e1b`.
- PR #71 was temporarily checked against this branch and reported merge conflicts; its base was restored. It is not integrated.
- PR #130 is not integrated. Its benchmark round-trip + UTF-8 test steps are now passing on its own branch; the overall Native workflow remains in progress.
- PR #128 was closed unmerged; its exact-head Native workflow passed. Its canonical 48-layer profile delta still needs porting/revalidation on this integration tree.
- The release branch has not yet been run through its own complete full-suite + Native matrix after the two merges.

## Known branch conflicts and prohibited shortcuts

- #71 and #90 diverge from the same parent and both touch context/Transformer/workflow code. Do not combine by copying whole files or assuming one subsumes the other.
- #126 and #71 are not a simple ancestor chain at the recorded SHAs; compare reports 41 commits ahead / 6 behind with overlapping native training and causal-memory files.
- #113/#121 have a separate ancestry from the context/TBPTT chain and overlap `native_data.py`, `native_pretrain.py`, `native_training.py`, and the Native workflow.
- #127 is based on main, whose ancestry diverges from the selected integration parent. Port packaging changes after verifying metadata against the integrated tree.
- The 4GB CPU OOM on 2,048-byte and 614,400-byte benchmark configurations is a failed resource-capacity test, not a successful scale test.
- The 1,024-byte checkpoint round-trip is a smoke proof only, not a 600KiB capability claim.

## Acceptance gates (all required on one exact integration HEAD)

1. Resolve and record each source PR as included, ported, superseded, or rejected with commit/file-level rationale.
2. One canonical version source; all exposed version strings and CLI metadata agree on 1.0-alpha.89.
3. Build wheel and sdist; install each in clean isolated environments; import and CLI smoke.
4. Full repository suite and Native Transformer matrix pass on the same exact HEAD.
5. Fresh-object/fresh-process checkpoint round-trip; model, optimizer, scheduler/scaler and trainer state exact; identity mismatch rejected before mutation.
6. 614,400-byte input, 48 layers, activation checkpointing and TBPTT=8 run with peak memory, throughput, loss/gradient and target-coverage telemetry.
7. Held-out capability evaluation and a release manifest with exact SHA, CI run IDs and artifact digests.
8. Only after all gates pass may a release be proposed. No release is authorized by branch creation alone.


---

## 2026-12-17 integration progress update (supersedes stale inventory above)

Current candidate branch HEAD at this update: `b61244fae6eb61258784e944d54c918e2e91e1ab`.
The original inventory above is historical; use this section for current status.

### Candidate ancestry and exact-head CI

The candidate now also contains:
- PR #135 full-suite/architecture-audit repair (merge commit `8cb874a41b430acf6164a3c58c91316e527de1bd`);
- PR #137 pretraining/runtime engineering contract (merge commit `0ce309eb928fef3412860e65912f483183543045`);
- PR #140 boundary-safe native training packing (commit `5c46783010623c1178568794fdfaadc5b101e907`);
- PR #142 deterministic epoch sampler/checkpoint resume (merge commit `e053b884be2e5394550aa396a7a56f0620ccd609`);
- canonical alpha.89 packaging metadata and clean wheel/sdist installation checks;
- canonical 48-layer profile, long-context causal training, streaming TBPTT, checkpoint round-trip and UTF-8 boundary fixes already present in the candidate tree.

Exact predecessor candidate SHA `e053b884be2e5394550aa396a7a56f0620ccd609`:
- Full repository regression: run `49986886041`, full-suite job `154080963507`, **1,973 tests OK**.
- Native Transformer: run `49986886017`, job `154080962532`, all 39 numbered validation steps SUCCESS, including clean wheel/sdist build/install, canonical 48-layer forward/backward, long-context causal objective, checkpoint lifecycle, retrieval/SFT/pretraining, CMR/NLP integration and cognitive ablations.
- These results apply to `e053b884...`, not automatically to later commits.

Current candidate HEAD `b61244fa...` updates the README release heading from alpha.87 to alpha.89. Exact-head PR runs are pending:
- test suite run `49988390956`;
- Native Transformer run `49988390823`.
Do not reuse the predecessor's green status as exact-head proof until these runs complete.

### Corrections verified in the candidate source

- `VERSION`, `adgi._version.__version__`, and `adgi.__version__` now resolve to `1.0-alpha.89`.
- README heading was corrected in commit `b61244fae6eb61258784e944d54c918e2e91e1ab`; the repository description still says alpha.87 and requires a repository-settings update that has not been performed.
- `_long_context_checkpoint_identity()` now includes a SHA-256 digest of canonicalized tokenizer metadata; save and load both pass the metadata into identity computation. The earlier DOUBAO-0380 metadata identity gap is therefore addressed in this candidate source.
- The UTF-8 split regression now uses a valid two-byte requested prefix of a three-byte code point, so it reaches strict UTF-8 decoding rather than failing the minimum-byte argument guard.
- TBPTT horizon=1 now has explicit local compression auxiliary loss for both latent-reducer and causal-retrieval backends. Tests assert finite, nonzero gradients for active model and memory parameters across two optimizer steps. This is a code/test correction; do not generalize it into a 600KiB training pass.

### Additional open runtime integration work

- PR #144 HEAD `d44c23f57b5b58eb8b5b403ed10c145cff6bc184`: Native and full-suite workflows both SUCCESS. Its exact-614,400-byte ingress test uses a deterministic bounded tokenizer and a tiny real 48-layer model to prove the 320 generated tokens traverse all 48 blocks; it does not establish production tokenizer token count or full-scale performance.
- PR #145 HEAD `61bf9555ece4f539f7728fd2b14c455d09f0facb`: Native and full-suite workflows both SUCCESS. It bounds a checkpoint identity unit test with an explicit small test profile; production benchmark defaults are unchanged.
- PR #147 HEAD `5b219694525668bc6c9c73739f5bd3e91db1a268`: adds `LongContextRuntime`, exact byte/token evidence spans, bounded windows and optional causal-memory injection. Both exact-head CI runs were PENDING at last inspection. Its real 48-layer causal-memory integration test uses a short 130-byte source; its exact 600KiB test uses a deterministic test double. A real canonical 48-layer 614,400-byte runtime benchmark remains NOT_MEASURED. Review comment `7796801076` requests exact-head CI, a real-model 600KiB benchmark artifact, explicit semantic-quality boundaries, and failure-path state-commit coverage.
- PR #147 must remain unmerged until its exact-head CI and runtime acceptance evidence are reviewed.

### Remaining integration and release blockers

1. PR #113/#121 immutable model-version manifest and atomic registry/rollback are still separate ancestry and are not yet proven integrated into this candidate. Reconcile their unique capabilities with the candidate's checkpoint and packaging APIs; do not duplicate or blindly merge overlapping training files.
2. The canonical exactly-614,400-byte, 48-layer, activation-checkpointed, TBPTT=8 training run with actual backward and optimizer steps remains **NOT_MEASURED**. Prior 100KiB synthetic compute-control success with chunk size 512 is not a substitute.
3. TBPTT horizon=1's regression is now covered by the candidate tests; retain the exact-head CI result and ensure the test exercises both memory backends.
4. Real 600KiB inference capacity through the canonical 48-layer model remains **NOT_MEASURED**; the test-double byte-ingress test and 130-byte real-model test are not substitutes.
5. Semantic retrieval/reasoning quality remains **NOT_QUALIFIED**. The runtime benchmark's synthetic ASCII source and randomly initialized CMR weights only measure compute/wiring.
6. The repository description still advertises alpha.87. No repository-description update capability was available through the current GitHub actions.
7. The package metadata currently declares the project license as `Proprietary`, while no root LICENSE file was found. Do not silently invent or change a legal license identifier; this requires an explicit project licensing decision.
8. The candidate's ancestry still requires a documented reconciliation with current `main` before any production merge.
9. No trained-model package is qualified, no GitHub Release is published, and no deployment has occurred.

No release, mainline merge, production promotion or deployment is authorized by this progress update.


---

## SUPERSEDED historical scope correction: 600KiB runtime input requirement (do not use as current spec)

This section explicitly supersedes any earlier wording in this ledger or PR descriptions that treated a single 614,400-byte optimizer-training run as a mandatory release gate.

The requirement is to accept a request/context of at least 614,400 UTF-8 bytes and process the complete input through the canonical 48-layer ADGI runtime without silent truncation, omitted tokens, or skipped physical layers, while keeping compute and memory bounded. It is **not** a requirement to train one 600KiB sequence through backpropagation, and it is not a requirement for 600KiB dense global self-attention.

The correct acceptance evidence is:
1. Exact 614,400-byte source preservation and SHA-256.
2. Production tokenizer output count and exact token coverage across bounded windows.
3. Per-window proof that every source token is processed through all 48 physical Transformer layers.
4. Evidence spans map exactly back to immutable source bytes, with no gaps, duplication or truncation.
5. Real-model runtime benchmark on declared hardware: latency, throughput, peak RSS/VRAM, window count and software/model identity.
6. Cross-window/multi-turn memory integration tested separately, with causal ordering and source evidence mapping.
7. Explicit statement that bounded windows plus memory are not mathematically equivalent to dense 600KiB global attention.

A single 614,400-byte backward/optimizer run is an optional research capacity experiment, not a release blocker. Pretraining should use efficient length-bucketed/boundary-safe packed samples and its own training-quality, gradient, checkpoint and held-out evaluation gates.

Current status remains:
- exact-byte ingress and deterministic test-double coverage: implemented/tested;
- actual 48-layer model traversal on short inputs: tested;
- real canonical 48-layer runtime processing of the complete 614,400-byte input with production tokenization and measured resources: **NOT_MEASURED**;
- dense global attention over all 614,400 bytes: **NOT_IMPLEMENTED / NOT_CLAIMED**;
- 614,400-byte single-sequence optimizer training: **NOT_REQUIRED**.

The closed PR #136 records the earlier benchmark conflation and is intentionally not merged. Use PR #147 and its runtime benchmark path for the correct acceptance target.


---

## 2026-12-17 exact-head CI refresh and PR #149 review

### Candidate HEAD `e6e8444ef1a3b967c646829b90612b966f598c50`

Both exact-head workflows have now completed successfully on this candidate:
- Full repository test suite: run `49988605201`, conclusion **SUCCESS**; focused and full-suite jobs both SUCCESS.
- Native Transformer: run `49988605229`, conclusion **SUCCESS**; Native job SUCCESS.

This closes the exact-head CI gap for `e6e8444...` only. It does not validate later PR #149 changes until PR #149 is integrated and the resulting candidate HEAD is tested again.

### PR #149: runtime digest/public-surface repair

PR #149 current head at this update: `dae194d1739e3edfedb27b72696dfd714a17e4e8`.
Branch: `chatgpt/fix-runtime-digest-and-public-surface-20261217`.

The earlier PR #149 CI attempt on merge head `539ab7f286de22d96260a5a76d70b69c5811c7d7` exposed one test-fixture defect:
- `tests/test_long_context_runtime.py::test_raw_byte_ingress_rejects_invalid_utf8_without_replacement` used the literal backslash text `\\xff` rather than a raw byte 0xFF, so the input was valid UTF-8 and the expected exception was not raised.
- The fixture was corrected in commit `4bf112865a158c8bd989757e8236b8d16c8e716b` to contain an actual 0xFF byte.
- This is a test correction, not a change to the strict UTF-8 runtime contract.

Additional current PR #149 changes:
- PyTorch hidden-state digest hashing no longer depends on NumPy or materializes a Python integer list; the current branch uses a contiguous uint8 view and a bounded raw-byte digest path.
- Added explicit two-session causal-memory isolation coverage, including independent timelines and no cross-session evidence resolution.
- Existing failure-injection test verifies a failed later window does not commit source or session memory state and permits a retry.

Latest exact-head CI for PR #149:
- Full suite run `50008132031`: IN_PROGRESS at last check.
- Native Transformer run `50008132070`: PENDING at last check.
- Earlier failed/cancelled runs belong to older merge heads; do not treat them as the final head's result.

PR #149 remains separate and unmerged. Do not integrate it into the alpha.89 candidate until its exact-head full-suite and Native workflows both pass. After integration, rerun both workflows on the new candidate merge head.

### Current 600KiB and memory status

- 600KiB test-double ingress/partition contract: implemented in PR #147; this proves byte accounting only.
- Real 48-layer model on a small bounded input with causal memory: present in PR #149; exact-head Native validation pending.
- Real 614,400-byte runtime with production tokenizer metadata, exact token coverage, per-layer counts, full evidence reconstruction and measured peak memory/throughput: **NOT_MEASURED**.
- Learned retrieval quality and held-out evidence QA: **NOT_QUALIFIED**.
- Session memory is in-process/request-local; durable persistence across process restarts is not claimed.

No release, mainline merge, trained-model qualification or deployment is authorized by this update.


---

## 2026-12-17 trained causal-memory benchmark integration and exact-head test repair

### Candidate HEAD at this update

`242d21707eb84695e5695ffdcf671e18ec3f1a27`

The unified candidate now includes the trained causal-retrieval memory checkpoint path formerly isolated in PR #156. This is a direct integration into the candidate branch, not a merge of the side PR.

### Trained CMR checkpoint loading

`scripts/benchmark_long_context_runtime.py` now supports `--causal-memory-checkpoint` for a complete `LONG_CONTEXT_CAUSAL_LM` artifact containing both Transformer and causal-retrieval memory state.

The loader:
- rejects simultaneous use of `--checkpoint` and `--causal-memory-checkpoint`, and rejects combining a trained CMR artifact with random `--causal-memory`;
- verifies checkpoint file identity before/after loading and while hashing;
- validates checkpoint schema and requires the `causal_retrieval` backend;
- canonicalizes/validates the supplied tokenizer metadata and checks the tokenizer fingerprint and metadata digest;
- rebuilds the trainer from the requested model/chunk/memory configuration and compares the complete training identity, including model config, memory capacity, retrieval slots, temporal decay, gradient policy and optimizer metadata;
- requires a positive training global step;
- preflights every trainer-state key, tensor type, shape and dtype before `load_state_dict`, preventing partial model restoration on malformed checkpoints;
- reports the joint checkpoint SHA-256, causal-memory checkpoint SHA-256 and training global step.

Randomly initialized CMR remains explicitly labeled wiring/compute-only evidence. It is not accepted as learned retrieval evidence.

Added `tests/test_trained_causal_memory_benchmark_checkpoint.py` covering exact-identity round trip, malformed state rejection without partial weight mutation, tokenizer mismatch and memory-dimension mismatch. The Native Transformer workflow now executes this suite alongside the long-context benchmark contract tests.

### Additional package verification hardening

Checkpoint package validation now keeps all storages on Meta and checks the tied `lm_head.weight` is a true storage alias of `token_embedding.weight` using storage identity, rather than materializing CPU tensors selected by byte-size coincidence. Tests cover missing and copied/non-aliased tied weights. This avoids unrelated same-sized parameters being materialized into host RAM during package verification.

### Full-suite regression found and fixed

The completed full-suite run on predecessor candidate `84d8385857cc909a64d1e1aa62fbf4df92cde27a` executed 2,084 tests and reported one error:
- `test_new_event_journal_creation_fsyncs_registry_directory` called `root.mkdir()` on the directory already created by `TemporaryDirectory`, causing `FileExistsError`.
- Removed the redundant mkdir. The fsync assertion and production registry implementation are unchanged.

This is a test-fixture correction, not a waived failure.

### Exact-head workflows

For candidate HEAD `242d21707eb84695e5695ffdcf671e18ec3f1a27`:
- Native Transformer: run `50017115828` PENDING.
- Full-suite PR: run `50017115834` PENDING.
- Push-triggered full suite: run `50017111617` PENDING.

The runs are not yet evidence of success. All predecessor SHA results remain scoped to their exact commits.

### Remaining gates

- Exact 614,400-byte runtime with a provenance-qualified production tokenizer and trained canonical 48-layer checkpoint: **NOT_MEASURED**.
- Exact 614,400-byte runtime with a trained causal-retrieval memory checkpoint: **NOT_MEASURED**.
- Held-out retrieval quality, multi-turn causal transfer, session isolation and evidence-grounded QA: **NOT_QUALIFIED**.
- Named target hardware, latency, throughput, peak RSS/VRAM and fresh-process run evidence: **NOT_MEASURED**.
- Mainline ancestry reconciliation, license decision and trained-model qualification remain open.

No merge, release, production promotion or deployment has occurred.


---

## 2026-12-17 single-document fit / held-out transfer diagnostic

Added a controlled learnability experiment before any architectural scale change:

- `scripts/run_single_document_fit_transfer.py`
- `docs/ADGI_SINGLE_DOCUMENT_FIT_TRANSFER_EXPERIMENT.md`
- `tests/test_single_document_fit_transfer.py`

The original experiment revision incorrectly required two distinct, same-size 614,400-byte UTF-8 documents. That was a scope error: 600 KiB applies only to the large-context conversation runtime, not to pretraining sample size. The harness and protocol have now been corrected to accept ordinary variable-length corpus samples; optional --expected-bytes is only an explicit fixture-integrity assertion. It uses the canonical 48-layer profile, 4,096-token chunks, ordered continuous stream processing, request-local memory carried across chunks, and windowed TBPTT. Only the training document receives gradients; the held-out document is evaluated before training and after each epoch. Reports include actual token counts, tokenizer/document SHA-256, nats/token, perplexity, bits/source-byte, exact target coverage, chunk/memory counts, parameter count and wall time.

Interpretation is deliberately stricter than a single loss threshold:
- Training loss reduction measures fit/memorization on one document.
- Held-out loss reduction is only a first transfer signal; one held-out document cannot establish broad generalization.
- Loss < 1 is not a tokenizer-independent acceptance criterion. Report bits/source-byte and compare only under the same frozen tokenizer.
- A 48-layer CPU run may exceed one or two hours; actual wall time must be measured.

The repository's MTC-3M manifest currently states 74 authored scenario records, 32 source catalog entries and zero verified evaluation records; the 3M number is a target, not a collected corpus. This inventory does not by itself establish the full native neural pretraining corpus size. The asserted 83.6 KB total must be reconciled against the exact data manifest, tokenizer, deduplicated bytes and effective token count before treating it as the whole training set.

### Checkpoint test API defect found

The previous Native workflow on SHA `1eccfe3531a2ce30d54804aadd5e0aeb94bf2206` exposed three failures in `test_trained_causal_memory_benchmark_checkpoint.py`: the tests passed optimizer as a positional argument although `save_long_context_causal_checkpoint` declares it keyword-only. All three calls were corrected to `optimizer=optimizer`; no assertion was removed.

### Exact-head workflows

Candidate HEAD after this work: `84815f5dcaa0bf01c580c2430e3754b3cb0299da`
- Native workflow `50020323695`: PENDING.
- Full-suite PR workflow `50020323809`: PENDING.
- Push full suite `50020311683`: PENDING.

The real fit/transfer experiment has not yet been run: representative training and held-out source documents plus the frozen production tokenizer artifact are not present in the accessible repository inputs. There is no 614,400-byte per-document requirement. No architecture conclusion is claimed.


The native pretraining data-path audit also distinguishes packing from continuous memory learning:
- TokenBlockDataset uses overlapping blocks within each document; a shorter document remains a shorter effective sample.
- Optional PackedTokenBlockDataset packs independent segments for padding efficiency but uses segment IDs, reset position IDs and ignored first labels to prevent cross-segment causal leakage.
- This is not equivalent to a persistent memory state carried across successive chunks. The new diagnostic uses LongContextCausalTrainer explicitly to test ordered cross-chunk memory continuity.


The final harness revision records device name, platform, Python/PyTorch versions, CPU thread count and source revision. It reports base-model and trainer-total parameter counts separately. Default memory capacity is 64 slots; with canonical d_model=256 the latent state is expected to contain 16,384 scalar values, and the actual runtime shape/count is emitted rather than assumed. Smoke runs and canonical 48-layer diagnostic runs accept variable source lengths; optional exact-byte assertions are opt-in. The separate conversation-runtime acceptance remains pinned to 614,400 source bytes.


---

## 2026-12-17 correction: pretraining sample size vs conversation runtime context

The owner clarified that 600 KiB is exclusively the maximum input/context target for ADGI's conversation runtime with external LLMs. It is not a pretraining sample-size requirement. The previous fit/transfer experiment's fixed 614,400-byte train and held-out document requirement was introduced by the experiment implementation and was incorrect.

Corrected implementation:
- scripts/run_single_document_fit_transfer.py accepts non-empty variable-length UTF-8 source documents by default; --expected-bytes is optional and only enforces an explicitly requested fixture size.
- Canonical 48-layer experiments are no longer pinned to 614,400 bytes.
- tests/test_single_document_fit_transfer.py now tests variable-size documents, optional exact-size validation and invalid UTF-8, while retaining the end-to-end smoke path.
- docs/ADGI_SINGLE_DOCUMENT_FIT_TRANSFER_EXPERIMENT.md now specifies corpus-appropriate samples and actual tokenizer token counts, with 4,096-token default chunks. It explicitly separates this diagnostic from 600 KiB runtime acceptance.

Pretraining data construction is governed by actual tokenizer token counts, training objective, bounded sequence length, quality, deduplication and compute budget. Use length bucketing and boundary-safe packing as appropriate; preserve segment boundaries and avoid cross-document target leakage. Do not inflate samples to 600 KiB merely to satisfy the runtime context target.

The 600 KiB runtime track remains independent: source-byte preservation, production tokenization, bounded-window processing through all 48 layers, cross-window memory/evidence mapping, and real hardware resource measurements. A 600 KiB runtime acceptance test does not imply 600 KiB dense attention or a 600 KiB pretraining sequence.


---

## 2026-12-17 canonical context specification reconciliation (latest)

This entry supersedes all earlier ledger statements that describe 614,400 bytes / 600 KiB as a current product ingress cap, model-context target, or release gate.

### Authoritative specification
- Canonical Transformer: 48 physical layers; 80-layer experiments remain research-only.
- Whole-request model context: 128K tokens is the first stable end-to-end acceptance milestone; 256K tokens is the formal first-generation design target; 512K is subsequent research; 1M is a long-term research ceiling.
- Raw current-user UTF-8 payload safety guard: configurable, default 4 MiB. This is an allocation-safety control, not a model capability.
- Aggregate retained raw-source evidence: configurable, default 64 MiB.
- Active Transformer window: 4,096 tokens. This is the bounded per-window computation size, not the total request budget.
- RoPE position ceiling: 1M is a configuration ceiling, not evidence of 1M-context support.
- Pretraining sample lengths are independent of runtime request budgets.

### Request-budget implementation status
Source audit at candidate HEAD `ada8106c76f8138202767fe766b6787ff5287b0b` confirms:
- `adgi/context_budget.py` counts the complete canonical serialized prompt once using the supplied tokenizer and includes output reserve.
- `LongContextRuntime.process_request()` invokes the gate before model execution, separately checks raw user payload bytes, verifies exact user text inclusion in the serialized prompt, and processes the complete serialized prompt through bounded windows.
- `process_text()` and `process_bytes()` are lower-level source APIs and do not enforce whole-request token budgeting. A serving/controller must call `process_request()`.
- Unit/runtime tests cover exact serialized prompt accounting, fail-closed overflow and production BPE merges across serialization boundaries.
- This is API-level integration evidence, not proof that a deployed external controller uses the API, nor proof of long-context semantic quality.

### Correct test order
1. Exact serialized-prompt budget and raw-byte guard contract tests (separate limits; no silent truncation; no state commit on rejection).
2. Bounded-window coverage tests using the production tokenizer: exact token coverage, no gaps/duplicates, correct position IDs and source evidence mapping.
3. Per-window forward hooks proving all 48 physical Transformer blocks execute for every window.
4. FullContextComputer tests separately: all-token coverage, local/global latent contribution, gradient flow, LCSI gate-off parity and gate-on logit influence.
5. 128K end-to-end test with a trained, identity-matched 48-layer checkpoint, provenance-qualified tokenizer, held-out long-range QA and named hardware resource measurements.
6. 256K repeat only after the 128K gate passes; 512K/1M remain research-only.
7. Pretraining/CMR four-arm and capacity experiments remain separate research gates; they do not substitute for runtime context acceptance.

### Exact-head CI snapshot
Candidate HEAD at this update: `ada8106c76f8138202767fe766b6787ff5287b0b`.
- ADGI test suite run `50039253352`: PENDING.
- ADGI Native Transformer run `50039253359`: IN_PROGRESS.
No CI success, 128K/256K capability, trained-model qualification, release or deployment is claimed by this entry.


---

## 2026-12-17 FullContextComputer budget-gate integration (latest source audit)

Candidate HEAD at this update: `ea3a16b098cb13f267b55fa543cfa31ef40f57ba`.

### Code changes
- Added a shared `calculate_context_budget_from_token_count()` validator so already-tokenized input can be budget-checked without a second tokenizer pass.
- `compute_manifest_context()` now enforces the configured whole-request token budget after its single full-source tokenizer call and before the first Transformer chunk forward. It reports prompt-token count, output reserve, total reserved tokens and remaining prompt budget.
- `forward_with_manifest_context()` propagates the context-window/output-reserve contract.
- `generate_with_manifest_context()` uses `max_new_tokens` as the output reserve.
- The manifest is required to contain the exact canonical serialized request, including system/history/user/retrieval/tool framing and content. The 4 MiB raw payload safety guard remains separate.
- Added tests for fail-closed overflow before any Transformer forward and exact budget telemetry; renamed the old 600KiB-named FullContext test to identify its actual 128K-token byte-tokenizer fixture.
- Added `test_context_budget.py` to Native CI; the FullContext test file already runs in that workflow.

### Required interpretation
This closes the API-level budget-check gap in the FullContext manifest adapter. It does not prove that an external serving/controller always supplies the canonical full serialization, and it does not prove 128K/256K semantic quality, production tokenizer provenance, or target-hardware performance. A real request integration must still demonstrate that the exact same canonical serialization is used for admission and model computation.

### Exact-head CI snapshot
- Push full test suite run `50040887145`: PENDING.
- Push package build/clean-install run `50040887056`: PENDING.
- PR full test suite run `50040900960`: PENDING.
- PR Native Transformer run `50040900996`: PENDING.
All results are scoped to this exact candidate HEAD. No test success, model-context capability, release or deployment is claimed.


---

## 2026-12-17 exact-token reuse and generation prompt identity hardening

Source audit after the prior budget-gate integration found two additional contract gaps:
1. `LongContextRuntime.process_request()` tokenized the canonical serialized prompt for admission, then `process_text()` tokenized the same prompt again for execution.
2. `generate_with_manifest_context()` checked the manifest token count but did not prove that the separate `prompt_input_ids` passed to `model.generate()` represented that same admitted serialization.

Implemented on candidate:
- `LongContextRuntime.process_request()` now tokenizes the canonical serialized prompt once, validates budget from that exact token count, and passes the same token IDs into evidence reconstruction and every model window. Byte-exact reconstruction remains fail-closed.
- `generate_with_manifest_context()` now validates positive `max_new_tokens`, tokenizes the canonical manifest once, requires every generation prompt row to equal that exact token stream, and checks prompt plus output reserve before changing model train/eval modes or executing Transformer layers.
- The same token tensor is passed into `compute_manifest_context()`; the manifest is verified and the token stream is reused without a second tokenizer call.
- Added regression tests for one-call tokenization, mismatched generation prompt rejection, and output-reserve overflow before module-mode changes.
- Updated the FullContext contract to state the exact prompt identity requirement.

This intentionally rejects callers that previously supplied a separate/partial prompt alongside a manifest while counting only the manifest. Such callers must assemble one canonical serialization and derive both manifest and generation IDs from it. This is a fail-closed compatibility tightening, not a silent fallback.

Candidate source/test HEAD: `3aa2fb00d6b1f3f6f6e4856ed9d8c572be945487`.
Exact-head push full-suite run `50042278822`: PENDING at ledger update time. No Native/package success or 128K/256K capability claim is made.


---

## 2026-12-17 4 GiB training precision decision and exact-head verification

Added `docs/ADGI_4GB_TRAINING_MEMORY_ACCOUNTING.md` defining separate accounting for parameters, gradients, optimizer states, activations, workspaces, allocator/runtime overhead and host offload. It records lower-bound arithmetic and a matched FP32-vs-8bit experiment gate.

Decision:
- FP32 AdamW remains the reference for the 48-layer profile and all four CMR ablation arms.
- No mandatory bitsandbytes/DeepSpeed dependency and no default optimizer change.
- 8-bit Adam is an opt-in experiment only after a real target-GPU baseline; simplified 35.48M estimate is about 213 MB saving (not 142 MB), before quantization metadata and runtime overhead.
- ZeRO-Offload memory figures must identify the stage and whether gradients as well as optimizer state are offloaded.
- Low CMR gradient magnitude alone does not prove 8-bit moments erase updates; compare with telemetry rather than banning by assumption.
- Before enabling AMP/low precision/8-bit optimizer/offload, add a normalized precision configuration to checkpoint identity and version the checkpoint schema. The current CMR v3 identity has no precision/offload fields.
- The canonical four-arm experiment must use one fixed precision/optimizer configuration across arms; precision comparisons are separate experiments.

The package run `50042324696` completed SUCCESS on exact code/test HEAD `5d2f51068c6735eb4a97a3e9ab8184524c0417ce`. The full suite `50042323828`, PR suite `50042330154` and Native run `50042330135` were CANCELLED by Actions orchestration, not failed tests and not passes.

Current candidate HEAD after the memory-accounting and ledger updates: `f20dc6b4b163d956f796cc0421816102b4f67073`.
- Push package build/clean install `50042916215`: PENDING.
- Push full suite `50042916379`: PENDING.
- PR full suite `50042925852`: PENDING.
- PR Native Transformer `50042925813`: PENDING.
No 4 GiB CUDA fit, 8-bit optimizer result, long-context quality result or release is claimed.


---

## 2026-12-17 CMR checkpoint precision identity v4

Implemented a versioned precision contract before introducing any mixed precision or optimizer-state quantization:
- `LONG_CONTEXT_CAUSAL_CHECKPOINT_SCHEMA` advanced from v3 to v4.
- The checkpoint identity now includes a validated `adgi-precision-config-v1` object distinguishing parameter storage dtype, autocast state/compute dtype, gradient dtype/scaling, optimizer-state dtype/quantization and offload target/policy.
- The opt-in multi-document CMR runner explicitly records the canonical FP32/no-autocast/no-scaling/no-quantization/no-offload configuration in its report and checkpoint identity.
- Added tests for precision identity mismatch and malformed precision config rejection.
- No AMP, 8-bit optimizer, FP8/INT4, or offload implementation was enabled. Legacy v3 checkpoints fail closed under the v4 loader; no silent migration.

Code/test commits:
- CMR checkpoint identity + tests: `7f5a75e050f33b4a2733c90b8d6c50fd23808c8d`
- Runner explicit FP32 identity: `3731f1c8d9ee8c0c3403a44a4c1bf7ed74d4aaee`

This is a schema/identity correctness prerequisite, not evidence of lower-precision training or a 4 GiB hardware fit.
