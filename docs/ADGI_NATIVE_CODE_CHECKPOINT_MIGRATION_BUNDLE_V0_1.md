# Native codebook migration: durable checkpoint bundle (v0.1)

## Status and scope

Implemented as an **opt-in migration API and explicit CLI**. It is not wired into
ordinary training, automatic checkpoint loading, or automatic resume. No
production tokenizer/model-generation behavior is switched by this feature.

The migration path expands an append-only codebook while preserving the native
Transformer's existing parameters and Adam/AdamW optimizer state by stable code
ID. New dictionary output rows remain inactive until explicitly activated.
Migration does not establish semantic equivalence for newly added codes.

## Implemented components

- `adgi/codebook_registry.py`
  - validates root/child release manifests and append-only ancestry;
  - binds checkpoints to the release manifest and its SHA-256;
  - migrates the native Transformer model, copying unchanged state and mapping
    dictionary rows by stable code ID;
  - migrates Adam/AdamW moments by full parameter name, preserving old rows
    and initializing new-row moments to zero;
  - provides a staged in-memory model+optimizer migration transaction.
- `adgi/native_code_checkpoint_bundle.py`
  - publishes immutable generation directories with checkpoint, migration
    manifest, and bundle manifest;
  - records file SHA-256/size inventory and validates strict JSON;
  - stages on the destination filesystem, fsyncs files, atomically renames the
    generation, and updates `CURRENT` using compare-and-swap;
  - uses an exclusive writer lock and supports verification and rollback;
  - verifies checkpoint model-state and optimizer-state digests, optimizer
    parameter-group options, child release binding, reconstructed codec digest,
    model dictionary-code identity, and embedded best-checkpoint identity/state.
- `adgi/native_code_checkpoint_migration.py`
  - validates source checkpoint identity and source model/optimizer state against
    caller-supplied parent objects;
  - migrates last and embedded best-checkpoint model states and updates child
    release identity;
  - preserves the remaining checkpoint envelope and never overwrites the source;
  - supports no-write `dry_run` and durable publication.
- `experiments/adgi_model_output/migrate_native_code_checkpoint.py`
  - explicit CLI requiring source checkpoint, parent/child release manifests,
    child codebook metadata, destination root, and migration options;
  - current CLI supports the native trainer's canonical single optimizer
    parameter group and parameter order; unsupported group layouts fail closed.

## Durable generation and verification contract

A destination root contains:

```text
migration-root/
  CURRENT
  generations/
    <generation-id>/
      checkpoint.pt
      migration-manifest.json
      bundle-manifest.json
```

A generation is immutable after publication. The source checkpoint remains
untouched. The bundle manifest records each payload file's SHA-256 and byte
length. The migration manifest binds parent/child release identity, source
checkpoint identity, migration reports, optimizer parameter-group mapping and
options, and state digests. The verifier independently checks the serialized
checkpoint against those values rather than trusting only the outer file hash.

Publication stages files beneath the destination root, flushes them, reads them
back, verifies their contents, atomically renames the staging directory, and
then atomically replaces `CURRENT` after checking the expected prior pointer.
A failure before pointer replacement leaves the prior `CURRENT` unchanged.
A failure after replacement but before final durability confirmation is reported
as an uncertain publication outcome, not success. Orphan generation directories
are not active unless referenced by `CURRENT`.

## Important limitations

- The CLI currently requires the native trainer's canonical single optimizer
  parameter group. The lower-level library migration supports validated
  parameter-group layouts, but the CLI intentionally fails closed on other
  layouts.
- The migration API requires an embedded `best_checkpoint` snapshot. A legacy
  checkpoint whose best state exists only in a separate `best.pt` file is not
  yet supported by this migration entry point.
- The source checkpoint is loaded with PyTorch checkpoint deserialization.
  Only migrate checkpoint files from a trusted source; this is not a safe
  untrusted-file import format.
- POSIX directory fsync is attempted. On Windows, directory fsync is reported
  unsupported; do not interpret this as a power-loss durability guarantee.
- A crashed writer can leave a stale exclusive lock. Operator inspection and
  recovery are required; do not automatically delete a lock based only on age.
- Network filesystem durability and cross-filesystem atomic rename are outside
  the guarantee.
- SHA-256 manifests provide internal integrity and consistency, not a digital
  signature, publisher authorization, or external trust anchor.
- Migration is opt-in. A migrated checkpoint must still pass the ordinary
  strict loader and trainer resume validation before training resumes.

## Tests and CI

Focused tests cover immutable publication/read-back, tampering, compare-and-swap,
rollback, writer exclusion, path traversal rejection, dry-run, source immutability,
and end-to-end migration. The workflow also runs the migration CLI help/contract
smoke check.

For commit `783c1c042220b39e53c4109c2a07437066739fa2`, the latest observed CI
state was:
- durable checkpoint bundle/migration tests: passed in both push and PR jobs;
- migration CLI contract smoke check: passed in both jobs;
- Windows generation-lock job: passed in both jobs;
- remaining model, corpus, and scale regression steps: still running at the
  time of this documentation update.

These focused passes are not a claim that the complete workflow is green.
Synthetic corpus scale tests are engineering benchmarks, not real-corpus
performance evidence. Private source corpora and identifiers must not be
uploaded to public GitHub or CI.

## Acceptance boundary

This milestone does not authorize merge, release, deployment, automatic resume
integration, or activation of new dictionary rows. PR #273 remains Draft/Open.
