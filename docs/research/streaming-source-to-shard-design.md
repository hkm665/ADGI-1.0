# Streaming source-to-shard preparation: correctness-first design

## Status

Implementation status: the source reader, disk-backed normalized identity index,
raw-record preservation, and two-pass shard writer are implemented on the PR
branch. The active shard generation is now published through an atomic
`CURRENT` pointer. This remains subject to CI and failure-injection validation;
it is not yet a production release.

## Existing contract that must not regress

1. Reject malformed JSONL rows and non-object top-level values.
2. Require a non-empty string `document_id` and non-empty, non-whitespace
   string `text`.
3. Reject duplicate document IDs across the complete source.
4. Keep documents with equal normalized content in the same split.
5. Preserve every original JSON field and its value in output shards.
6. Keep deterministic split assignment and shard SHA-256 manifests.
7. Do not retain the corpus, all rows, or all document texts in RAM.

The current normalization contract is NFC followed by collapsing all
whitespace runs to one ASCII space and trimming the ends. Split assignment is
SHA-256 of that complete normalized UTF-8 text modulo 10,000.

## Why replacing `json.loads` with the current text-spool reader is not enough

`adgi.streaming_jsonl.iter_document_text_spools` can stream the required
`text` value to a UTF-32LE temporary file and skip unrelated values, but it
currently discards unrelated fields. The shard-preparation contract requires
those fields to survive. Reconstructing rows from only `document_id` and
`text` would silently corrupt existing datasets.

Also, hashing the UTF-32 spool directly is not equivalent to the current
normalization rule. NFC normalization can compose code points across input
chunk boundaries; a naive per-chunk normalization can produce a different
digest. A hash-only grouping key also weakens exact duplicate semantics unless
digest collisions are verified.

## Required implementation shape

### A. One-pass streaming JSONL scanner

Extend the chunk-fed JSON parser with an optional raw-record spool:

- Capture every consumed source character for the current JSON object into a
  disk-backed raw-record spool.
- Continue streaming the `text` string into its UTF-32LE spool.
- Parse and validate `document_id`; validate all other JSON values while
  skipping their contents without materializing large strings.
- Preserve original raw JSON bytes/characters exactly for second-pass output.
- Track physical source line numbers, including blank lines, in diagnostics.
- Yield a record handle containing document ID, text spool, scalar count, and
  raw-record spool. The consumer owns and closes both spools.

Do not change the existing three-field iterator contract used by training;
introduce a separate iterator or an explicit opt-in result type.

### B. Disk-backed normalized identity

Do not bind a complete normalized document string into SQLite.

For each document, stream its normalized UTF-8 representation into an
append-only temporary identity file and compute SHA-256 plus byte length.
Store only digest, length, split, and identity-file offset/length in SQLite.

A digest match is only a candidate match. Verify candidate identity bytes in
bounded chunks before grouping documents, so exact duplicate semantics do
not depend solely on collision probability.

The normalization stage must use a Unicode-correct incremental NFC algorithm
with documented safe normalization boundaries. A fixed-size overlap or
per-chunk `unicodedata.normalize` is not sufficient proof. If a proven
incremental normalizer is unavailable, retain a clearly bounded fallback or
version the split identity policy explicitly rather than silently changing
the existing contract.

### C. Two-pass shard emission

First pass:
- Stream-parse each record.
- Check document ID uniqueness in SQLite.
- Produce its normalized identity spool and deterministic split.
- Insert or verify the exact content group.

Second pass:
- Stream-parse the source again.
- Look up the already assigned split by normalized identity.
- Copy the raw-record spool to the appropriate temporary shard in bounded
  chunks. This preserves arbitrary metadata without creating a Python dict or
  serialized JSON string for the whole record.
- Update shard digest incrementally from the exact emitted bytes.

Keep atomic rename of completed shard files and manifest publication.

## Required tests before claiming completion

- A multi-megabyte `text` field with a deliberately small parser chunk size.
- A multi-megabyte unrelated nested string field; peak Python memory must not
  scale with that field's size.
- Metadata fields before and after `text`, including nested arrays/objects,
  preserved byte-for-byte in output.
- Escaped quotes, backslashes, control escapes, BMP and supplementary Unicode.
- NFC-equivalent strings split across parser chunk boundaries group together.
- Whitespace-equivalent strings group together.
- Distinct normalized texts remain separate.
- Forced digest-collision test double proves byte comparison prevents false
  grouping.
- Duplicate document IDs fail on either pass without publishing partial shards.
- Malformed JSON, truncated escapes, multiline records, and invalid surrogate
  pairs fail with physical line numbers.
- Deterministic shard bytes and manifest hashes across repeated runs.
- Failure injection during each pass leaves prior completed output untouched
  and removes temporary files.
- A memory regression test measures peak RSS or tracemalloc on increasing
  record sizes; the target is bounded parser memory plus bounded chunk buffers,
  not O(record length).

## Acceptance gate

The source-to-shard stage is considered streaming only when the parser,
normalizer, identity comparison, raw-record preservation, and shard writer all
operate with bounded in-memory buffers. A disk-backed text spool alone does
not satisfy this gate. Run the focused shard-preparation and streaming-JSONL
tests, then the full PR workflow on the resulting head. Until then, report this
as an open implementation task, not a completed optimization.


## 2026-12-20 implementation increment

Added `adgi/streaming_normalization.py` and focused tests. The helper reads
UTF-32LE scalar spools in fixed-size I/O chunks, closes normalization segments
at canonical starters, and keeps Hangul L/V/T composition sequences together
before applying Python's NFC implementation. It then applies the existing
Unicode-whitespace collapse rule while writing a normalized UTF-8 identity
spool and incrementally computing SHA-256 and byte length.

Important limitation: the current canonical-segment buffer can grow with an
adversarially long combining-mark sequence. It is not yet a strict worst-case
constant-memory normalizer. Do not describe the complete source-to-shard
pipeline as bounded-memory until this case is handled (for example with
disk-backed canonical ordering) and the raw-record parser is integrated into
both preparation passes. The new helper is not yet wired into
`prepare_native_corpus_shards.py`; exact identity comparison and collision
verification are still pending.


### NFC boundary hardening

The first implementation's starter-only boundary assumption was too weak:
some Unicode scalars with canonical combining class zero decompose under NFC
to a leading non-starter. A targeted counterexample (Tibetan U+0F73 followed
by another combining mark) exposed a mismatch against whole-string NFC.
The implementation now requires both (a) the candidate's NFC form to begin
with a starter and (b) NFC(pending + candidate) to equal NFC(pending) +
NFC(candidate), before closing a segment. A regression case was added.

The pending segment is now explicitly capped at 65,536 scalars by default and
fails closed if exceeded. This bounds RAM, but means an extreme legitimate
combining sequence is rejected rather than processed. This is an intentional
safety boundary until a disk-backed canonical-ordering implementation exists.


### Disk-backed exact identity index implementation

Added `adgi/disk_backed_identity.py`. It stores normalized UTF-8 bytes in an
append-only disk spool and stores only SHA-256, byte length, collision ordinal,
split and byte offset in SQLite. Equal digest/length candidates are compared
chunk-by-chunk against the disk spool before being treated as exact duplicates.
The split assignment uses the same first-64-bit SHA-256 modulo-10000 rule as
the previous implementation. Tests cover exact duplicates, forced digest
collisions, and spool-length mismatch.

This is an isolated primitive, not yet integrated into
`prepare_native_corpus_shards.py`. The current shard preparation still uses
`json.loads` per source record and still serializes parsed objects on output.
Do not claim the source-to-shard pipeline is fully streaming until both passes
use `iter_document_text_spools(include_raw=True)`, this index, and raw-record
spools, with publication rollback semantics tested.

## 2026-12-20 immutable generation publication

Shard output is written under `generations/.staging-*`. Each train/validation/test
file and its manifest are completed and fsynced before the staging directory
is renamed to an immutable `generation-*` directory. Only then is a small
`CURRENT` file written, fsynced, and atomically replaced. Readers resolve
`CURRENT` once and then read only that immutable directory, so a concurrent
generation switch cannot mix files from two generations.

The former top-level `train.jsonl`, `validation.jsonl`, `test.jsonl`, and
`manifest.json` paths remain compatibility mirrors. They are explicitly
non-authoritative; canonical readers must use `CURRENT`. Publishers acquire a
cross-process lock while refreshing all four mirrors and replacing `CURRENT`,
so concurrent writers cannot interleave their mirror updates. The
canonical `CURRENT` pointer is switched first; only after that succeeds are
the four compatibility mirrors refreshed from the newly active immutable
generation. If the pointer switch fails, the previous mirrors and previous
canonical generation remain active. If mirror refresh fails or the process
crashes during refresh, the canonical generation remains complete and active,
while legacy flat-file readers may see stale or mixed files. Mirror I/O failures
are reported as warnings rather than misreporting the canonical publication as
failed. Legacy readers requiring a consistent set must migrate to resolving
`CURRENT`; the flat paths cannot provide a multi-file atomic read.

Old generation directories are retained so readers already holding a
generation path are not invalidated. Garbage collection is intentionally
deferred until reader leases or an equivalent safe-retention policy exists.
A generation that has been created but fails before becoming `CURRENT` is
removed during normal exception cleanup; a crash can still leave an orphan
generation, which is safe but may consume disk space. Files and relevant
directories are fsynced where the platform supports directory fsync.

Acceptance still requires the PR CI suite and tests proving malformed input
does not replace the active generation, unsafe pointers are rejected, and the
trainer reads the generation selected by `CURRENT`.

## Reader leases and safe generation collection

The shared lifecycle lock serializes generation finalization (immutable directory
rename through CURRENT publication and compatibility mirror refresh), reader
lease acquisition, and generation collection. The publisher prepares and fsyncs
its staging directory outside the lock, but enters the lock before renaming it
into `generations/`. This prevents collection from racing with the interval in
which a complete generation exists but has not yet become `CURRENT`. A trainer acquires the
lock, resolves `CURRENT`, creates and fsyncs a lease record inside that
immutable generation, and only then releases the lock. The lease remains for
the complete training run and is removed on normal exit. The trainer reads the
pinned generation path rather than resolving `CURRENT` again, so a later
publisher cannot redirect an in-flight run.

The collector acquires the same lock, always retains `CURRENT`, retains at
least `keep_last` recent generations, and removes only generations with no
live lease. A local lease is considered dead only when `os.kill(pid, 0)`
proves the process no longer exists, and the lease's host identity matches the
current hostname, boot identity, and (on Linux) PID namespace. A lease from
another host/boot/PID namespace, a malformed lease, or an unreadable lease is
retained conservatively. This favors leaked
disk space over deleting data that might still be in use. Process-ID reuse can
also conservatively retain a stale lease; it cannot cause an active lease to be
mistaken for a dead process on the same host under the supported local-filesystem
assumption.

Run collection explicitly with
`python -m experiments.adgi_model_output.collect_native_corpus_generations
--output-dir PATH --keep-last 2`. Collection is not automatic. Do not use this
advisory-lock protocol as a distributed lease service on filesystems whose lock
semantics are not reliable. A hard process kill may leave a lease file; local
dead-PID detection makes it reclaimable, while unknown-host leases require
operator review. The lock and lease protocol must be validated on every
supported operating system and filesystem before production use.


A cross-process regression test starts a separate spawned Python process, pins
the current generation, and holds the lease while the parent publishes another
generation and runs collection. The test verifies that the pinned directory
survives the first collection, remains readable by the child, and becomes
collectable after the child exits and releases its lease. This exercises the
filesystem lock and PID liveness path across process boundaries rather than
only sharing in-process state.

A synthetic scale fixture scans 128 generations with two unknown-host lease
records each and verifies that all are retained. For a tunable filesystem
microbenchmark, run
`python -m experiments.adgi_model_output.benchmark_generation_gc
--generations 10000 --leases-per-generation 1`. The benchmark reports the
runtime platform, number of generations and lease records, elapsed scan time,
and generations per second. It intentionally uses unknown-host leases so the
collector measures conservative lease inspection without deleting fixture
generations. Results are filesystem- and platform-specific and must not be
treated as production capacity claims.
