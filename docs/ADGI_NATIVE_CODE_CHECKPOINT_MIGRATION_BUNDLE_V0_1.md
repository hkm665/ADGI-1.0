# Native codebook migration: durable checkpoint bundle contract (design v0.1)

## Status

Design contract only. This document does not claim that durable checkpoint migration,
a migration CLI, or rollback support has been implemented. The currently validated
`migrate_native_code_training_state` API remains an in-memory transaction.

## Goal

Turn a validated parent-to-child codebook migration into a crash-consistent,
auditable checkpoint generation without mutating or replacing the source checkpoint.
The durable operation must preserve the complete training checkpoint envelope,
including optimizer/scheduler/RNG/history/configuration fields, while replacing
only the model and optimizer state plus codebook identity fields that must change.

The migration must remain opt-in. It must not be invoked automatically by ordinary
training or checkpoint loading.

## Immutable generation layout

A destination root contains immutable generation directories and one small pointer:

```text
migration-root/
  CURRENT
  generations/
    <generation-id>/
      checkpoint.pt
      migration-manifest.json
      bundle-manifest.json
```

- A generation ID is unique and never reused.
- The source checkpoint is read-only and remains available for rollback.
- A generation directory is never modified after publication.
- `CURRENT` contains exactly one validated generation ID and a newline.
- Readers resolve `CURRENT`, validate its syntax, then validate the selected
  bundle before loading any state.
- Orphan generation directories not referenced by `CURRENT` are safe leftovers
  from a crash before pointer publication; they are not considered active.

## Commit protocol

All staging must occur under the destination root, on the same filesystem as
`generations/` and `CURRENT`.

1. Validate source checkpoint schema, exact parent codec metadata/digest,
   optional release binding, model configuration, optimizer type, optimizer
   parameter groups, and source state digests. Do not mutate source objects.
2. Run the existing in-memory model+optimizer migration and build a complete
   destination checkpoint mapping. Preserve unrelated checkpoint fields
   byte-semantically where serialization permits; explicitly update model state,
   optimizer state, codebook metadata/digest, release binding, and migration
   provenance. Do not silently reset scheduler, RNG, history, or corpus identity.
3. Create a unique staging directory under `generations/`. Write checkpoint,
   migration manifest, and bundle manifest using exclusive creation. Flush each
   file and fsync it; fsync the staging directory after entries are created.
4. Reopen the serialized checkpoint and manifests from disk. Validate schema,
   child codebook/release binding, model dictionary-code identity, optimizer
   parameter-group structure, and all file/state digests. No publication occurs
   before this read-back succeeds.
5. Rename the staging directory to its final immutable generation name using
   same-filesystem atomic directory rename. Fsync `generations/`.
6. Write a temporary CURRENT pointer in the destination root, flush and fsync
   it, atomically replace CURRENT, then fsync the destination root directory.
   The pointer replacement is the publication/commit point.
7. Return success only after the pointer has been reread and the referenced
   generation has passed full verification.

If any step before pointer replacement fails, the previous CURRENT remains
unchanged. A fully renamed but unreferenced generation is an orphan, not a
partially committed active checkpoint. If failure occurs after pointer replacement
but before the final directory fsync, the operation must report an uncertain
durability outcome rather than claiming success; recovery re-reads CURRENT and
verifies the selected generation.

Atomic rename is only promised within one filesystem. Cross-device staging is
prohibited. Directory fsync support differs by platform/filesystem; unsupported
durability primitives must be surfaced explicitly in the report rather than
silently described as crash-proof. Network filesystems are outside the initial
guarantee unless separately tested.

## Manifest contracts

### migration-manifest.json

Schema: `adgi-native-code-checkpoint-migration-v1`.

Required fields:

- migration schema and generation ID;
- parent/child release IDs and codebook SHA-256 digests;
- source checkpoint SHA-256 and source schema;
- source/destination model-state SHA-256;
- source/destination optimizer-state SHA-256;
- canonical model/optimizer migration reports;
- optimizer implementation name and exact source/destination parameter-group
  layout/options summaries;
- preserved training envelope identity: model config, training config,
  corpus digest, epoch/history summary, scheduler presence, RNG-state presence;
- creation software/runtime identity;
- persistence protocol/version and explicit durability capability report;
- canonical payload SHA-256, excluding the digest field itself.

### bundle-manifest.json

Schema: `adgi-native-code-checkpoint-bundle-v1`.

Contains the generation ID and SHA-256 + byte length for every payload file.
It also records the migration-manifest payload digest. The bundle manifest is
validated independently from the checkpoint contents.

No manifest hash is a digital signature. Hashes establish internal integrity,
not publisher authorization or an external trust anchor.

## API and CLI contract

The first implementation should expose a library API before adding a CLI.
The API accepts the source checkpoint path, parent/child release manifests,
destination root, and explicit options. It must return a structured report.

- `dry_run=True`: performs every semantic validation and in-memory migration,
  reports expected output identity, and writes no files or pointers.
- normal mode: executes the commit protocol above.
- `verify`: independently verifies a generation without loading it for training.
- `rollback`: atomically changes CURRENT to a previously verified immutable
  generation. It never deletes or edits the newer generation.
- `resume`: not a special migration behavior; ordinary resume may use a
  migrated checkpoint only after the standard strict checkpoint loader and
  trainer resume validation pass.

The CLI must require explicit parent and child release manifests and must never
infer the child release from the current working tree.

## Acceptance tests

1. Successful migration produces a generation that round-trips the complete
   checkpoint envelope and loads strictly with the child codec.
2. Old dictionary rows and Adam/AdamW moments remain exact by stable code ID;
   new rows remain inactive and new optimizer moments are zero.
3. Scheduler, RNG, epoch, history, corpus digest, model config, training config,
   and best-checkpoint metadata are preserved or explicitly transformed by a
   schema-defined rule; no silent omission is allowed.
4. Dry-run leaves destination root, CURRENT, and source checkpoint unchanged.
5. Corrupt source checkpoint, wrong parent release, wrong child chain, unsupported
   optimizer, altered parameter-group layout, or invalid optimizer tensor fails
   before publication.
6. Injected failures during each write/fsync/read-back/rename stage leave the
   previous CURRENT unchanged. Orphan staging/final directories are harmless.
7. Corrupt checkpoint, migration manifest, bundle manifest, file size, or digest
   is rejected by verify and by the strict loader path.
8. Rollback only targets an existing fully verified generation and atomically
   restores its pointer; invalid targets leave CURRENT unchanged.
9. Two concurrent writers cannot publish over one another without an explicit
   compare-and-swap expectation on the prior CURRENT generation.
10. POSIX and Windows CI exercise supported atomic replacement semantics; any
    platform limitation is represented in the report and tests, not hidden.

## Non-goals and safety boundaries

- No automatic migration during normal training.
- No deletion of parent checkpoints or old generations.
- No automatic activation of newly added dictionary output rows.
- No claim that composition initialization establishes semantic equivalence.
- No claim that a self-hashed manifest is signed or trusted.
- No claim of power-loss durability on filesystems/platforms whose directory
  flush and rename guarantees have not been verified.
- No change to production tokenizer, `ADGINativeTransformer.forward`, or
  model-generation behavior in this milestone.


## Implementation progress (2026-12-20)

The first durable-bundle implementation is now present:

- `adgi/native_code_checkpoint_bundle.py`: immutable generation publication,
  SHA-256/size inventory, strict JSON manifest parsing, checkpoint read-back,
  same-filesystem staging rename, compare-and-swap `CURRENT`, exclusive writer
  lock, verification, and verified-generation rollback.
- `adgi/native_code_checkpoint_migration.py`: opt-in source-checkpoint
  orchestration. It verifies source codec identity, source model state, and
  source optimizer state against the supplied live objects; migrates both the
  last model/optimizer and the embedded best-checkpoint model; preserves the
  remaining checkpoint envelope; supports a no-write dry run; then publishes
  the immutable bundle.
- `tests/test_adgi_native_code_checkpoint_bundle.py`: bundle round-trip,
  integrity tampering, compare-and-swap, rollback, writer lock, traversal
  rejection, dry-run, source immutability, and end-to-end migration tests.

This is an opt-in library API, not a CLI and not automatic trainer behavior.
The caller still constructs the parent model and optimizer using the source
checkpoint's model/optimizer configuration before invoking migration. The
source checkpoint is never overwritten.

Durability boundary: file fsync and atomic replacement are used. POSIX
directory fsync is attempted and surfaced in the result. On Windows the
implementation reports directory fsync as unsupported rather than claiming
power-loss durability. A failure after CURRENT replacement is reported as an
uncertain publication outcome and requires a fresh verify/read of CURRENT.
The writer lock is exclusive; a process crash can leave a stale lock that
requires operator inspection/removal. Network filesystems are not covered by
the initial guarantee.

The first CI run for the new implementation is pending; no test-pass claim is
made until both workflow jobs finish.
