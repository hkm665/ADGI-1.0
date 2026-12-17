# ADGI immutable training versions and atomic promotion

## Scope

This subsystem binds one training run to an immutable, content-addressed package and provides an atomic registry pointer for controlled promotion and rollback. It is not a signature, independent custody system, or authorization service.

## Package manifest

`adgi.native_version_package` creates and verifies `MANIFEST.json`. Required artifacts are:

- model checkpoint;
- tokenizer artifact;
- base architecture/tokenizer fingerprint manifest;
- source manifest and training-data fingerprint;
- split manifest;
- training report;
- frozen evaluation protocol;
- evaluation report.

Optional artifacts include optimizer state, replay buffer, EWC state and parent checkpoint. Metadata binds the code commit, runtime versions, seed, base/tokenizer/data fingerprints, split, optimizer policy and evaluation protocol/report digests.

Artifact reads use one opened file snapshot, reject path traversal and symlinks, require regular files, and verify file identity before and after reading. The manifest is created without overwriting an existing manifest. Verification rechecks the manifest, all artifact digests and cross-artifact semantic links.

## Registry and lifecycle

`adgi.native_version_registry` stores immutable packages under their package digest, an append-only hash-chained event journal, and an atomically replaced `ACTIVE.json` pointer.

Promotion is compare-and-swap: callers must provide the expected active package digest (or `None` for first promotion). A stale writer is rejected. Rollback is a new audited generation pointing to an earlier verified package; it does not rewrite history. A pending intent can be reconciled after a crash or explicitly aborted with an audited event.

## Operational boundaries

- Package hashes provide integrity, not authenticity. A separately trusted signing/custody layer is still required before production deployment.
- Promotion requires independent evaluation and explicit authorization outside this library. Registry functions do not infer approval from a passing unit test.
- The active pointer is not a substitute for runtime health checks, rollout monitoring, or deployment rollback orchestration.
- The package registry does not by itself implement MRKE round transitions. Parent checkpoint and round metadata are included in package identity where supplied; the training CLI must separately validate lineage before continuing a later extraction round.

## Acceptance

The Native Transformer workflow runs fingerprint, forgetting-protocol, tokenizer-artifact, package-integrity and registry tests. Tests cover tampering, path traversal, symlinks/FIFOs, immutable manifest creation, idempotent registration, compare-and-swap, hash-chained event integrity, crash recovery, audited abort and rollback generations.


## Checkpoint-to-base identity gate

A package is not accepted merely because its checkpoint bytes have a valid SHA-256. The restricted weights-only loader verifies the native checkpoint schema, exact model configuration, parameter names/shapes/dtypes against the base fingerprint manifest, and tokenizer metadata against the packaged immutable tokenizer artifact. Corpus and ADGI training-identity fields are intentionally excluded from the tokenizer comparison because they belong to run lineage, not tokenizer identity.


## Checkpoint-to-base identity gate

A package is not accepted merely because its checkpoint bytes have a valid SHA-256. The restricted weights-only loader verifies the native checkpoint schema, exact model configuration, parameter names/shapes/dtypes against the base fingerprint manifest, and tokenizer metadata against the packaged immutable tokenizer artifact. Corpus and ADGI training-identity fields are intentionally excluded from the tokenizer comparison because they belong to run lineage, not tokenizer identity.
