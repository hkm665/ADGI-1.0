# CPU disk tile-size comparison (2026-12-31)

## Evidence

Two successful runs of the CPU shard optimizer workflow exercised the same synthetic state size: two FP32 moment tensors, 4,194,304 elements each (32 MiB total source moment state).

### 1 MiB tiles

- Workflow run: [52969893993](https://github.com/hkm665/ADGI-1.0/actions/runs/52969893993)
- Result: success; compile, shard storage, CPUShardAdamW, bounded cache, disk generation, cache adapter, and disk staging suites all passed.
- 4 MiB payload per tile; 4 tiles per tensor; 8 shard files total.
- Publish: 0.237142 s.
- Restore: 0.102546 s.
- Disk footprint: 33,565,519 bytes.
- RSS before publish: 340,848 KiB.
- RSS after publish: 365,452 KiB.
- RSS after restore: 408,496 KiB.
- Reported minimum file sync count: 10.

### 256 KiB tiles

- Workflow run: [52966438021](https://github.com/hkm665/ADGI-1.0/actions/runs/52966438021)
- 256 KiB payload per tile; 64 tiles per tensor; 128 shard files total.
- Publish: 176.259401 s.
- Restore: 353.975645 s.
- Disk footprint: 33,725,405 bytes.
- RSS before publish: 329,272 KiB.
- RSS after publish: 341,236 KiB.
- RSS after restore: 370,540 KiB.

The 256 KiB run is dramatically slower in this sample. It is not a controlled microbenchmark: hosted-runner contention and run-to-run noise are possible, so this is a signal to investigate rather than a universal scaling law. Still, 128 independently serialized, checksummed, fsynced shard files are an obvious avoidable source of metadata and sync overhead.

## Design implication

Keep **cache tile size** independent from **durable file/shard size**:

- Cache tiles can remain small and budget-driven for bounded resident memory and eviction.
- Durable shards should batch multiple cache tiles to reduce file count, serialization overhead, checksums, and fsyncs.
- The staging/index layer must retain logical tile identity and atomic generation ownership even when multiple logical tiles share a durable container.

Do not simply enlarge the cache tile size to improve disk throughput; that would conflate two different resource controls.

## Benchmark validation improvement

After run 52969893993, the benchmark was tightened to compare **every restored tile**, not only the first and last tile of each tensor. It now emits `validated_restore_tiles`. This change is committed separately and requires its own CI pass before treating the stricter benchmark as validated.

## Limits

Both measurements are CPU-only synthetic tests on GitHub-hosted runners. RSS includes runtime overhead, source tensors, and the full in-memory restored candidate. These runs do not prove reduced total host RAM, CUDA behavior, native trainer integration, or production readiness.
