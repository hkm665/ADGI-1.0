# CPU disk-generation tile benchmark (2026-12-31)

## Run

GitHub Actions CPU shard optimizer workflow: [52966438021](https://github.com/hkm665/ADGI-1.0/actions/runs/52966438021)

Job completed successfully. The job compiled the changed modules and tests, passed the CPU shard-store, CPUShardAdamW, and disk-generation test steps, and completed the synthetic tile checkpoint benchmark.

## Configuration

- Two FP32 moment tensors.
- 4,194,304 elements per moment tensor.
- Total source moment state: 33,554,432 bytes (32 MiB).
- Tile size: 65,536 elements (256 KiB per FP32 tile).
- Generation: 0.
- Benchmark command: `python scripts/benchmark_disk_generation_tiles.py --numel 4194304 --tile-numel 65536`.

## Measurements

| Metric | Result |
|---|---:|
| Disk bytes | 33,725,405 |
| Publish time | 176.259401 s |
| Restore time | 353.975645 s |
| RSS before publish | 329,272 KiB |
| RSS after publish | 341,236 KiB |
| RSS after restore | 370,540 KiB |
| RSS increase, before to after restore | 41,268 KiB |

The workflow completed the benchmark successfully. These timings are a single GitHub-hosted CPU-run observation and are not a throughput guarantee. The benchmark emits a PyTorch warning that NumPy is not installed; the benchmark itself still completed successfully.

## Interpretation

The test validates the exercised disk-generation tile publish/restore path and reports the resource cost for this particular configuration. It does **not** demonstrate reduced total host RAM:

- The source moment tensors remain resident.
- Restore constructs a complete in-memory candidate store before optimizer-state replacement.
- The RSS sample includes both source and restored candidate state, plus Python/PyTorch/runtime overhead.
- The 256 KiB tile payload bounds the individual tile transfer/serialization unit, not the total candidate-state residency.

The measured restore time (353.98 s) is also too high to treat this implementation as operationally efficient at this configuration. It is a concrete performance issue to investigate before increasing scale or connecting the path to optimizer stepping. Do not assume the earlier checksum hot-path speedup applies to this run: the tile size, shard count, and benchmark execution path differ substantially.

## Next engineering decision

Do not connect this full-candidate restore path to a memory-constrained training loop. The next design should restore into an external-backed candidate store or a byte-budgeted cache with explicit pin/lease semantics, so only a bounded working set is resident. The candidate must remain isolated until all manifest, parameter identity, shard checksum, and optimizer metadata validation succeeds.

Before implementation, inspect the benchmark's per-shard I/O and fsync costs and the disk store's tile serialization/deserialization path. The present run suggests that 64 tiles per moment tensor (128 total) with per-shard durable publication is expensive. Any batching or larger tile experiment must preserve checksum validation, immutable generation semantics, and atomic CURRENT publication. Repeat the same workload and report exact configuration and CI evidence.

## Scope boundary

CPU-only reference and local POSIX filesystem behavior on the GitHub-hosted runner. No CUDA, native trainer integration, power-loss durability, network filesystem, multi-host semantics, or production readiness is established.
