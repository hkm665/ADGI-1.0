# Incremental immutable-generation storage prototype (2026-12-31)

## Motivation

The complete-generation publisher originally rewrote every optimizer-state tile even when only a small subset changed. The incremental path keeps each new generation's manifest complete and independently readable, while reusing unchanged parent shard payloads through same-filesystem hard links.

## Implemented behavior

In `DiskTensorGenerationStore.publish_tiles`:

1. Read and validate the current pointer's parent manifest digest while holding the exclusive publication lock.
2. Index parent shards by tensor key and logical tile start.
3. For each incoming tile, compare tensor shape/dtype/numel, interval end, and source tile SHA-256 against the corresponding parent shard.
4. If identical, verify the parent shard file's basename, size, and SHA-256, then hard-link it into the new generation directory.
5. If changed or absent, serialize and fsync a new shard file.
6. Publish a complete new manifest and atomically replace CURRENT using the existing protocol.
7. Record `storage_summary.reused_parent_shards` and `storage_summary.written_shards`, plus a per-shard `reused_from_parent` marker.

The new manifest remains complete: readers do not need to walk a parent chain to reconstruct tensor state. Only payload blocks are shared physically.

## Tests

- Publish a baseline, change exactly one tile, and assert unchanged shards share inode identity with the parent while the changed shard has a different inode.
- Load the new generation and compare the complete reconstructed tensor.
- Corrupt a parent shard that would otherwise be reused and assert incremental publication fails closed without advancing CURRENT.
- Exercise multiple update rounds and restore all tiles after an approximately 50% update.
- Exercise shared-reader/exclusive-publisher synchronization through the existing `.publish.lock`.

The first CI run [52970420581](https://github.com/hkm665/ADGI-1.0/actions/runs/52970420581) exposed a checksum-domain bug: serialized-file SHA-256 was compared with raw-tensor SHA-256, so reuse never triggered. The implementation now records `tensor_sha256` separately while retaining `sha256` for the serialized file. The corrected code is under [commit 02795a8](https://github.com/hkm665/ADGI-1.0/commit/02795a8dfcab4088a0c6b6a5dfd11b31a2129d8c), and [workflow run 52970572147](https://github.com/hkm665/ADGI-1.0/actions/runs/52970572147) completed successfully.

## Benchmark: one changed tile

Successful CPU workflow [52970708761](https://github.com/hkm665/ADGI-1.0/actions/runs/52970708761) used two FP32 moment tensors with 4,194,304 elements each, 1,048,576 elements (4 MiB) per durable tile, and eight total shards.

| Measurement | Result |
|---|---:|
| Parent shards reused | 7 of 8 |
| New shards written | 1 of 8 |
| Logical file bytes across both generations | 67,132,834 |
| Unique-inode file bytes across both generations | 37,764,446 |
| Incremental restore tiles validated | 8 of 8 |

The unique-inode byte count is lower than the logical sum because seven payload files are hard-linked between generations. This measures inode-level payload reuse, not filesystem physical block allocation.

## Benchmark: approximately 50% changed tiles

Successful CPU workflow [52970906619](https://github.com/hkm665/ADGI-1.0/actions/runs/52970906619) used the same two FP32 moment tensors and eight-shard layout. It published a third generation after changing two tiles in each tensor.

| Measurement | Result |
|---|---:|
| Changed tiles | 4 of 8 |
| Parent shards reused | 4 of 8 |
| New shards written | 4 of 8 |
| Incremental publish time | 0.183890 s |
| Logical file bytes across three generations | 100,699,229 |
| Unique-inode file bytes across three generations | 54,548,905 |
| Third-generation restore tiles validated | 8 of 8 |

The benchmark also revalidated all eight tiles in the one-tile update generation. The measured publish time is one hosted-run observation, not a general performance estimate. The results support the narrower conclusion that unchanged payload files were reused and changed payloads were newly written for these tested update ratios.

## Concurrency and lifecycle

- Readers that use `iter_current_tiles()`, `load_current()`, or `current_generation_metadata()` hold a shared POSIX `flock` while reading. Publication takes the same lock exclusively. A future collector must also take that lock exclusively before removing generation directories, so it cannot unlink generation paths while a cooperating reader is active.
- This is a cooperative process-level lock contract. It is not a distributed lease, and it does not protect readers that bypass the store API or manipulate files directly.
- Hard links require source and destination to be on the same filesystem and require filesystem support. This is a POSIX-local-filesystem experiment, not a network/object-store abstraction.
- No garbage collector, retention policy, reference-count index, or power-loss fault-injection suite is implemented. Do not delete generations as a space-reclamation strategy yet.
- The publisher still consumes and hashes every incoming tile to determine whether it changed. This reduces payload writes and fsyncs, but not the CPU work needed to inspect a full state snapshot.
- A process crash / power-loss guarantee beyond the existing POSIX fsync and atomic-rename assumptions has not been established.

## Scope boundary

CPU-only storage experiment. No optimizer stepping, native trainer integration, CUDA, distributed/multi-host behavior, bounded total host-memory guarantee, or production-readiness claim.


## Generation garbage-collection implementation (validation pending)

A first lock-safe collector has been added to `DiskTensorGenerationStore.collect_garbage(keep_latest=...)`.

- It takes the same `.publish.lock` exclusively, so cooperating publishers, metadata readers, streaming readers, and collectors serialize against deletion.
- It validates the CURRENT manifest digest before deleting anything.
- It always retains CURRENT and the newest requested number of generation directories.
- It removes only exact generation-directory names, skips symlinks and unrelated entries, and fsyncs the generations directory after removals.
- It returns the sorted generation IDs removed.
- Because each child generation has its own hard-link names for reused payloads, removing older generation directory entries should not remove payload inodes still linked by retained generations.

Tests cover retention validation, current-generation preservation in the presence of a newer orphan, multi-generation hard-link survival after old directory deletion, and waiting for a shared store lock.

The code and tests are committed in `0e4532a` and `4ecabea`. The first CI run [52971490682](https://github.com/hkm665/ADGI-1.0/actions/runs/52971490682) was cancelled before test results were available, so no correctness claim is made yet. A fresh workflow run is required.
