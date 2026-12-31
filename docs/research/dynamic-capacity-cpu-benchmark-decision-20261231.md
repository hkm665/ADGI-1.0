# Dynamic-Capacity CPU Benchmark Decision Record (2026-12-31)

## Status

Research evidence only. The expandable-representation prototype remains isolated from `NativeTransformer`. No CUDA/Triton kernel, GPU performance result, language-model quality result, or training integration is claimed.

- Branch: `chatgpt/expandable-token-representation-research-20261231`
- Tested code head: `69774b05ceb6b46ca5a88bb7dab707b458e7a650`
- Sparse FFN workflow: [Run 52965253698](https://github.com/hkm665/ADGI-1.0/actions/runs/52965253698), success.
- Main PR workflow: [Run 52965253708](https://github.com/hkm665/ADGI-1.0/actions/runs/52965253708), success.
- PR #377 remains Draft and unmerged.

## Correctness status

The sparse FFN workflow completed successfully, including the new regression test
`test_low_hard_capacity_keeps_router_vjp_for_inactive_eligible_coordinates`.
The test forces the hard route to R/4 while retaining soft router probability on
R/2 and 3R/4, then checks that the direct-probability VJP matches the dense
straight-through reference. This protects the distinction between the hard
forward support and the wider soft-gradient support.

The main PR workflow also completed successfully. Its NativeTransformer CPU job
passed the five-seed context causal ablation, two-factor composition experiment,
optimizer-sensitivity diagnostic, and uncertainty-aware missing-evidence
experiment. Those are synthetic context-mechanism results, not evidence of
natural-language capability and not evidence of dynamic-capacity kernel speed.

## CPU performance evidence

All numbers below are CPU-only median milliseconds from Run 52965253698. They
are microbenchmarks, not full Transformer step timings.

### Router VJP alternatives

| Fixture | Compact coordinate VJP | Grouped coordinate VJP | Direct probability VJP | Dense ST |
|---|---:|---:|---:|---:|
| batch 2, sequence 8, width 64, FFN 128 (forward + backward) | 2.360 | 1.046 | 1.114 | 0.565 |
| batch 2, sequence 32, width 128, FFN 256 (forward + backward) | 13.162 | 1.861 | 1.910 | 1.115 |

Direct probability VJP reduces the saved-tensor footprint relative to the
coordinate-mask variants in the separate memory smoke fixture, but it does not
make the Python reference faster than dense ST on CPU.

### Matched fixed-compact comparison under mask diversity

At active fraction 1/8, batch 2, sequence 32, width 128, FFN width 256:

| Actual unique patterns | Fixed compact fwd | Grouped dynamic fwd | Fixed compact bwd | Grouped dynamic bwd |
|---:|---:|---:|---:|---:|
| 1 | 0.0487 | 0.1249 | 0.2916 | 0.4993 |
| 4 | 0.0483 | 0.2676 | 0.3000 | 1.0564 |
| 8 | 0.0464 | 0.4447 | 0.3029 | 1.7770 |
| 28 | 0.0496 | 1.2933 | 0.3144 | 5.0213 |

At active fraction 1/4, the same pattern-diversity trend remains: fixed compact
forward stays around 0.0497 ms and backward around 0.30–0.314 ms, while grouped
dynamic forward rises from 0.131 ms (one pattern) to 1.293 ms (28 patterns), and
backward rises from 0.487 ms to 5.021 ms.

These measurements are small CPU fixtures. They do not predict GPU performance.
They do, however, expose a concrete overhead in the current Python grouped
reference: row grouping, indexing, and repeated grouped projections become
increasingly expensive as mask diversity rises.

## Decision

1. Keep fixed-width compact (D1) as the performance baseline. Dynamic capacity
   has not beaten it at matched average active capacity in the current CPU
   reference.
2. Keep direct probability VJP as a memory-oriented correctness candidate, not
   as a speedup claim.
3. Do not add Python-level bucketing complexity as a presumed optimization.
   The next accelerator candidate must fuse or substantially reduce route
   grouping, index movement, and launch overhead.
4. Any GPU candidate must be compared against D1 at matched average active
   capacity, as well as D0 dense ST, with complete forward+backward and
   end-to-end costs.
5. Do not add a required Triton dependency to the standard-library-only base
   environment. An accelerator backend must remain optional and retain the
   CPU/reference path.

## Next implementation gate

Before writing a CUDA/Triton kernel, establish an available target accelerator
and a CI runner capable of executing it. The current prototype workflow installs
CPU-only PyTorch on `ubuntu-latest`; it cannot validate a GPU kernel. Until a
real GPU runner is available, continue with static kernel design and CPU
correctness tests only. Do not present CPU timings as GPU evidence.

## Explicit non-claims

- No measured GPU speedup or memory reduction.
- No full-model training throughput improvement.
- No natural-language quality improvement.
- No NativeTransformer forward-path integration.
- No proof that learned dynamic allocation is more useful than fixed compact
  capacity on a real language task.
