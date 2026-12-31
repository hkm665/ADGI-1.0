# Dynamic-capacity compact FFN backward compute contract

**Status:** analytical operation contract for the isolated custom-autograd pilot. Counts are linear-projection MAC estimates, not profiler measurements. The contract does not claim end-to-end speedup.

## 1. Current implementation

`adgi/experimental_compact_dynamic_capacity_ffn.py` has:
- compact hard-mask forward: gather active input columns and output rows, then execute gate/up/down projections only on active coordinates;
- manually derived first-order backward;
- compact parameter-gradient accumulation for gate/up active columns and down active rows;
- compact FFN-input gradient when the mask is fixed and has no gradient path;
- exact straight-through (ST) mask VJP within the router's declared maximum 3R/4 nested-prefix support when the mask requires a gradient.

For a learned router, exact ST mask gradients require derivatives for inactive-but-eligible coordinates too. The router's three soft prefix masks have maximum support 3R/4, so coordinates beyond that boundary have identically zero mask derivative. The implementation computes:
- `delta_support = W_down[:3R/4, :] @ hidden`;
- `vjp_support = W_gate[:, :3R/4].T @ grad_gate + W_up[:, :3R/4].T @ grad_up`;
- `grad_mask[:3R/4] = grad_output[:3R/4] * delta_support + ffn_input[:3R/4] * vjp_support`, with the remaining coordinates exactly zero.

The active FFN-input gradient is selected from `vjp_support`. This preserves the exact dense-ST router gradient while omitting coordinates whose soft-mask derivative is mathematically zero.

## 2. Linear-projection MAC accounting

Let:
- N = number of valid positions;
- R = maximum shared representation width;
- H = SwiGLU hidden width;
- k_i = active coordinate count at position i;
- K = sum_i k_i.

Count one multiply-accumulate as one MAC. Exclude SiLU, elementwise products, mask construction, sorting, softmax, gather/scatter, allocator/runtime, and router projection unless explicitly stated.

### Compact fixed-capacity arm (A1, no trainable router mask)

Forward:
- gate/up/down: 3 H K.

Backward:
- recompute gate/up activations: 2 H K;
- hidden gradient through active down rows: H K;
- gate/up/down parameter gradients: 3 H K;
- input gradient through active gate/up columns: 2 H K.

Total forward + backward: **11 H K**.

### Compact learned-dynamic arm (A2, exact ST router gradient)

Forward:
- gate/up/down: 3 H K.

Backward:
- recompute gate/up activations: 2 H K;
- hidden gradient through active down rows: H K;
- gate/up/down parameter gradients: 3 H K;
- exact support-limited ST mask VJP: (9/4) H N R (one down projection plus two gate/up transposes, each restricted to the 3R/4 support).

The active input gradient is selected from the support-limited VJP and is not counted again.

Total forward + backward: **9 H K + (9/4) H N R**, plus router projection and routing overhead.

### Dense ST reference

With forward activations retained by ordinary autograd:
- forward: 3 H N R;
- backward hidden gradient: H N R;
- parameter gradients: 3 H N R;
- input VJP: 2 H N R;
- output-side mask derivative: H N R.

Total forward + backward: **10 H N R**.

These formulas describe this reference implementation's explicit matrix operations. Backend fusion, checkpointing, saved activations, and kernel choice can change measured runtime and memory traffic.

## 3. Consequence at the matched mean capacity

At mean active width R/2, K = N R/2:

- A1 fixed compact: 5.5 H N R;
- A2 learned dynamic compact with exact ST router VJP: 6.75 H N R, plus router projection/sort/index/gather/scatter;
- dense ST reference: 10 H N R.

Under this analytical count, A2 uses 32.5% fewer FFN linear MACs than dense ST, but **22.73% more than A1 fixed compact**, before router overhead. This is a meaningful cost of preserving the exact dense-ST router gradient. It means the dynamic router has not yet demonstrated a compute advantage over the matched fixed-capacity baseline.

Do not use these analytical ratios as measured speedup claims. A target-hardware profiler is required.

## 4. Next research decision

Keep the exact-ST implementation as the correctness reference. If a lower-cost router gradient is explored, treat it as a new estimator/algorithm arm, not an optimization that is assumed gradient-equivalent. It must be separately specified, tested, and compared against the exact-ST reference on held-out learning metrics.

Before any quality training:
- cloud CI must pass fixed-mask and learned-router gradient equivalence;
- report A1/A2 linear MACs, router MACs, sorting/indexing, gather/scatter bytes, and actual forward/backward wall time separately;
- compare A1 fixed compact, A2 learned dynamic, and A3 shuffled exact-histogram controls at the same mean active width;
- keep NativeTransformer and formal training paths unchanged until the mechanics and budget gates are approved.
