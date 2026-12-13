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
