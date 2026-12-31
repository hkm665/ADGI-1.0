# Incremental immutable-generation storage prototype (2026-12-31)

## Motivation

The current complete-generation publisher rewrites every optimizer-state tile even when only a small subset changed. That preserves a simple self-contained generation format but makes checkpoint I/O proportional to the full state size.

The experimental incremental path keeps each new generation's manifest complete and independently readable, while reusing unchanged parent shard payloads through same-filesystem hard links.

## Implemented behavior

In `DiskTensorGenerationStore.publish_tiles`:

1. Read and validate the current pointer's parent manifest digest while holding the existing exclusive publication lock.
2. Index parent shards by tensor key and logical tile start.
3. For each incoming tile, compare tensor shape/dtype/numel, interval end, and source tile SHA-256 against the corresponding parent shard.
4. If identical, verify the parent shard file's basename, size, and SHA-256, then hard-link it into the new generation directory.
5. If changed or absent, serialize and fsync a new shard file.
6. Publish a complete new manifest and atomically replace CURRENT using the existing protocol.
7. Record `storage_summary.reused_parent_shards` and `storage_summary.written_shards`, plus a per-shard `reused_from_parent` marker.

The new manifest remains complete: readers do not need to walk a parent chain to reconstruct the tensor state. Only payload blocks are shared physically.

## Tests added

- Publish a baseline with four shards, change exactly one tile, publish a second generation, and assert three unchanged shards share inode identity with the parent while the changed shard has a different inode.
- Load the new generation and compare the complete reconstructed tensor.
- Corrupt a parent shard that would otherwise be reused and assert incremental publication fails closed without advancing CURRENT.

The tests are in `tests/test_disk_generation_store.py`. The first CI run [52970420581](https://github.com/hkm665/ADGI-1.0/actions/runs/52970420581) exposed a checksum-domain bug: serialized-file SHA-256 was compared with raw-tensor SHA-256, so reuse never triggered. The implementation now records `tensor_sha256` separately while retaining `sha256` for the serialized file. The corrected code is under [commit 02795a8](https://github.com/hkm665/ADGI-1.0/commit/02795a8dfcab4088a0c6b6a5dfd11b31a2129d8c), and [workflow run 52970572147](https://github.com/hkm665/ADGI-1.0/actions/runs/52970572147) completed successfully. Both new incremental-generation tests passed, along with the full CPU shard optimizer workflow. The follow-up benchmark now measures one-tile incremental publication and unique-inode storage; it is being validated in [workflow run 52970708761](https://github.com/hkm665/ADGI-1.0/actions/runs/52970708761).

## Important limits and lifecycle risks

- Hard links require source and destination to be on the same filesystem and require filesystem support. This is a POSIX-local-filesystem experiment, not a network/object-store abstraction.
- Parent and child generation directories contain separate names for shared inodes. Deleting either directory unlinks only that name; the data remains while another link exists. However, a future garbage collector must reason about live generations, open readers, and active publication before deleting directories.
- This does not yet implement generation retention, reader leases, reference counting, or garbage collection. Do not delete generations as a space-reclamation strategy yet.
- The publisher still consumes and hashes every incoming tile to determine whether it changed. This reduces payload writes and fsyncs, but not the CPU work needed to inspect a full state snapshot.
- The current manifest and shard checksum validation remains mandatory. A corrupt parent shard selected for reuse aborts publication.
- A process crash / power-loss guarantee beyond the existing POSIX fsync and atomic-rename assumptions has not been established.

## Expected benefit

If a checkpoint changes only a small fraction of optimizer tiles, unchanged payload data should not be rewritten. Actual disk-block savings depend on filesystem hard-link behavior and the fraction of changed tiles. The new storage summary is intended to make that fraction measurable.

No performance claim is made until CI and a repeated benchmark compare full rewrite against incremental publish at multiple changed-tile ratios.

## Scope boundary

CPU-only storage experiment. No optimizer stepping, native trainer integration, CUDA, distributed/multi-host behavior, or production readiness.


## Incremental benchmark extension

The benchmark now publishes a baseline, changes exactly one logical tile, publishes a second generation, and restores/verifies every tile in that second generation. It reports reused versus newly written shards, logical file bytes (which double-count hard links), and unique-inode file bytes (which deduplicate shared payload inodes). This is intended to quantify payload reuse; it does not measure filesystem block allocation, directory metadata, or garbage-collection cost. CI run 52970708761 is pending.
