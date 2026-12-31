# Capacity-allocation compute accounting contract

**Status:** analytical budget contract for the pre-training budget pilot. No training or speed result is claimed.

## Scope

This contract prevents equal active-coordinate counts from being mistaken for equal executed compute. It applies only to the isolated shared-basis SwiGLU experiment; it does not alter NativeTransformer.

For each valid token with (k_i) active representation coordinates and FFN hidden width (H), count the three linear projections (gate, up, down) as:

[
M_{FFN}=3Hsum_i k_i
]

For fixed A1 with (k=R/2), and dynamic A2/A3 with exact mean (R/2), compact FFN linear MACs match exactly when the same (H), valid-token count, and projection shapes are used.

A router with input width (D) and three output logits adds:

[
M_{router}=3DN
]

This is additional work, not part of the FFN budget. Sorting, softmax, comparisons, indexing, gather/scatter, elementwise SiLU and gate-up multiplication must be reported separately or measured. Never claim these are free.

## Execution modes

- **dense_masked:** GEMMs still execute at full (R), regardless of mask sparsity. Count (3HNR) FFN MACs. No sparse-compute claim is allowed.
- **compact:** execute projections only for selected coordinates. Count (3Hsum_i k_i), and report at least minimum gather/scatter traffic. This is an analytical count; actual kernel/runtime costs require profiling.
- **fixed compact A1:** all valid positions use the same (R/2) coordinates.
- **dynamic compact A2:** router assigns variable (k_i), with exact mean (R/2).
- **shuffled compact A3:** preserve A2's exact per-batch histogram and budget while permuting assignments across valid positions.

A1 and A2 therefore match FFN linear MACs by construction, but A2 has extra router and selection overhead. Report both FFN-only and total counted MACs; do not silently subtract router work. A3 should execute the same router/scoring path when measuring end-to-end treatment/control overhead, while stopping task gradients through its shuffled assignment.

## Required report fields

For each arm, seed, batch and aggregate:
- valid token count and active-coordinate histogram;
- total/mean active coordinates and active fraction;
- FFN linear MACs, router linear MACs, and total counted MACs;
- gather/scatter bytes, sorting/softmax/indexing overhead, and measured forward/backward wall time;
- dense-masked versus compact execution mode;
- actual hardware, dtype, batch/sequence shape and profiler method.

## Gate

The accounting unit tests validate formulas and prevent dense masks from being reported as compute savings. They do not prove a kernel realizes the compact MAC count. Before language-model quality training, implement a compact execution path with reference-equivalent forward/gradient behavior and profile it against fixed compact A1 and dense A0 on target hardware. No efficacy claim may be based on this counter alone.
