# Three-way experiment data protocol

The new `adgi.experiment_protocol` module validates disjoint TRAIN, VALIDATION, and SEALED_TEST observation IDs; hashes the canonical content of each partition; freezes candidate/configuration/code digests; and permits a single local unseal-record creation using exclusive file creation. Any partition mutation after freeze blocks unsealing. This provides tamper-evident local bookkeeping, not independent custody, secrecy, or cryptographic blinding. The output explicitly remains `NOT_INDEPENDENTLY_BLINDED` unless a genuinely separate custodian is used.


## Candidate-bound unseal hardening

Unseal now requires the exact frozen candidate manifest, configuration, and code commit and verifies all three before releasing SEALED_TEST. The protocol computes a sealed-content digest before freeze; it therefore records that digest access occurred and explicitly states that SEALED_TEST values were not used for candidate selection. This is not independent blinding or independent custody.

The integrated discovery path sends TRAIN and VALIDATION to candidate discovery, freezes the selected candidate manifest/configuration/code commit, and only then unseals SEALED_TEST. SEALED_TEST evaluation is report-only and cannot reorder, filter, or retrain candidates.


A candidate search or candidate manifest that is explicitly incomplete must not consume SEALED_TEST. The integrated discovery path now freezes the incomplete state for audit, returns `sealed_test_blocked_incomplete_candidate_manifest`, and does not create an unseal record. The experiment must be rerun with a complete candidate enumeration/manifest before the one-time sealed evaluation is allowed.


## Selection-scope and one-time consumption guarantees

The freeze record binds the caller-declared candidate-selection observation IDs and verifies that they are drawn only from TRAIN/VALIDATION and disjoint from SEALED_TEST. The generic freeze API explicitly does not claim it can prove arbitrary caller dataflow; the integrated discovery entrypoint additionally verifies that the discovery provenance matches the declared TRAIN and VALIDATION IDs.

Unsealing creates a digest-keyed exclusive consumption marker beside the freeze record. Reusing the same freeze digest with a different output path is rejected, and concurrent attempts are serialized by the filesystem's exclusive-create primitive. A crash after claiming the marker fails closed; local file custody still does not prevent an adversary from copying the entire freeze artifact to another directory.


## Adaptive representation three-way integration

The adaptive representation runtime now accepts explicit TRAIN, VALIDATION, and SEALED_TEST ID partitions. Candidate features and coefficients are generated from TRAIN, selected by VALIDATION, and frozen with the exact candidate manifest, configuration, code commit, and split digest before SEALED_TEST is released once. SEALED_TEST is evaluated against the frozen candidate order only; its results cannot alter candidate generation, filtering, ranking, or selection. Legacy two-way inputs remain explicitly labeled VALIDATION_ONLY_NOT_SEALED_TEST. An incomplete candidate enumeration is frozen for audit but cannot consume SEALED_TEST. The local protocol remains NOT_INDEPENDENTLY_BLINDED and does not provide external custody.


## Autonomous discovery mission three-way integration

Autonomous discovery missions may now declare TRAIN, VALIDATION, and SEALED_TEST partitions. The feedback loop receives TRAIN plus VALIDATION only; external feedback is admitted to TRAIN after full-batch preflight and cannot reuse IDs from any original partition. Validation screens candidate survival but does not influence candidate generation, probe design, or adaptive strategy. After the final round, the complete candidate manifest, final training set (including admitted feedback), validation set, configuration, and caller-supplied code SHA are frozen. SEALED_TEST is unsealed once and evaluated against that frozen candidate order. Incomplete searches and empty validation-survivor sets do not consume SEALED_TEST. The protocol is local and explicitly NOT_INDEPENDENTLY_BLINDED.


The autonomous mission freeze configuration also binds the prior strategy-experience snapshot and the realized per-round strategy execution history by digest. This prevents a later reviewer from confusing identical data partitions and candidate manifests with identical adaptive decision paths when the prior cognitive strategy ledger differed.


Autonomous three-way missions stage cognitive-state writes in a temporary sibling file. The staged state is atomically promoted only after the freeze/unseal/evaluation workflow succeeds or reaches an intentional no-unseal terminal state. If unsealing fails, or the original state file changes concurrently, the staged mission ledger is discarded and the pre-existing cognitive state is preserved. Freeze artifacts remain available for audit.
