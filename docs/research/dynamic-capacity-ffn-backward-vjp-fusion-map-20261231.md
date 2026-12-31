# Dynamic-Capacity FFN Backward VJP Fusion Map (2026-12-31)

## Purpose

This note is the implementation-level companion to `fused-dynamic-capacity-ffn-kernel-contract-20261231.md`. It records which backward quantities may be fused and which have different coordinate support. It is a static derivation against the current dense straight-through (ST) reference and compact PyTorch references, not a kernel implementation or hardware result.

## Reference function

For one token position, let the hard-forward / soft-backward mask be m in R^R, with hard values in {0,1}. Let x be the FFN input, r the residual, and Wg, Wu, Wd the shared SwiGLU weights:

```
a = Wg (x ⊙ m)
b = Wu (x ⊙ m)
h = SiLU(a) ⊙ b
d = Wd h
y = r + m ⊙ d
```

Let q = dL/dy. Define:

```
q_d = q ⊙ m_hard
q_h = Wd^T q_d
q_a = q_h ⊙ b ⊙ SiLU'(a)
q_b = q_h ⊙ SiLU(a)
v = Wg^T q_a + Wu^T q_b
```

The first-order gradients are:

- residual: dL/dr = q;
- FFN input: dL/dx = m_hard ⊙ v;
- gate weights: dL/dWg = q_a (x ⊙ m_hard)^T;
- up weights: dL/dWu = q_b (x ⊙ m_hard)^T;
- down weights: dL/dWd = q_d h^T;
- ST mask: dL/dm = q ⊙ d + x ⊙ v.

The last equation is the important distinction: the mask derivative has an output-mask term and an input-mask term. It is not restricted to the hard-active prefix. The input gradient, in contrast, is restricted to hard-active coordinates.

## Three-level nested-prefix reduction

Let R be divisible by four, Q=R/4, and the soft mask be:

```
m = p0 * prefix(Q) + p1 * prefix(2Q) + p2 * prefix(3Q)
```

The three prefix masks are nested. For c = q ⊙ d + x ⊙ v, define:

```
s0 = sum(c[0:Q])
s1 = sum(c[Q:2Q])
s2 = sum(c[2Q:3Q])
```

Then the exact gradient with respect to the three router probabilities is:

```
dL/dp0 = s0
dL/dp1 = s0 + s1
dL/dp2 = s0 + s1 + s2
```

The router's ordinary softmax backward maps this probability gradient to router-logit gradients. Coordinates at and beyond 3Q have zero soft-mask derivative under the current three-level router.

## Support asymmetry that fusion must preserve

For a token assigned hard capacity k:

1. The active forward path uses only x[0:k], Wg[:,0:k], Wu[:,0:k], and Wd[0:k,:].
2. The FFN input gradient is written only to x[0:k]. It is zero outside that prefix.
3. The FFN parameter gradients accumulate only into the active parameter slices.
4. The router probability gradient still needs c[0:3Q], including coordinates k:3Q. Those coordinates can be hard-inactive for this token while remaining eligible under a different soft capacity level.
5. Padding rows (k=0) contribute no router gradient and no FFN input/parameter gradient; their residual gradient remains q.

A kernel that computes only the active prefix for item 2 and then reuses that truncated result for item 4 is incorrect. It would omit the ST derivative through candidate coordinates that are not selected in the hard forward pass.

## Candidate GPU execution schedule

The first practical candidate should be a small multi-kernel schedule, not an assumed single-kernel fusion:

### Forward

- Route and stable-bucket valid rows by k in {Q,2Q,3Q}; retain row indices and inverse indices.
- For each non-empty bucket, compute gate/up projections for its compact prefix.
- Fuse SiLU and elementwise product.
- Compute down projection and residual prefix writeback.
- Preserve residual values outside the selected prefix.
- Restore original row order if the output was written in bucket order.

### Backward

- Gather upstream gradients for each bucket and compute q_d, q_h, q_a, q_b for the hard-active output/input path.
- Accumulate gate/up/down parameter gradients for active slices. Use deterministic reduction only when required by the execution contract; otherwise report the chosen atomic/reduction strategy and its reproducibility.
- Write FFN input gradients only to active input prefixes.
- Independently compute c over the full eligible 3Q support for the router VJP. This path may need a wider projection/reduction than the active FFN input-gradient path.
- Reduce c into three chunk sums and return three probability gradients per token.
- Mask padding rows to zero in the router and FFN gradients.

## Save-versus-recompute decision

The forward may save a, b, h, or recompute them in backward. No option is assumed superior.

For each candidate, report:
- saved bytes per valid token for a, b, h and any bucket metadata;
- recompute MACs and memory reads;
- peak allocated and reserved memory;
- forward, backward, and combined latency;
- parameter-gradient accumulation cost;
- any additional 3Q-support VJP cost.

The current Python references recompute gate/up/hidden during backward. A fused implementation may save selected activations or recompute them, but the choice must be measured on target hardware. The router VJP support work must not be hidden inside a generic 'backward' number.

## Static audit findings

The current direct-probability implementation follows the support asymmetry above:

- hard-active bucket projections generate hidden activations and active parameter/input gradients;
- `delta_support` and `vjp_support` cover the full 3R/4 eligible router support;
- the three chunk sums are returned directly as probability gradients;
- padding rows have active width zero and are skipped by the capacity-bucket loop.

The existing float64 tests compare outputs and gradients for residual, FFN input, all three FFN matrices, and router logits against the dense ST reference. They also cover mixed capacity levels, padding, zero capacity, malformed probabilities, and invalid prefix masks.

This audit is limited to the current first-order semantics. It does not establish higher-order gradient support, GPU race-freedom, deterministic parallel reductions, numerical stability for every dtype, or performance.

## Required kernel-specific tests before implementation acceptance

- Each hard capacity level with router gradients enabled.
- A hard-low-capacity row whose router soft probabilities assign nonzero mass to higher levels; verify the inactive-but-eligible coordinates contribute to dL/dp.
- Mixed capacity buckets and padding in the same launch.
- Compare the three returned probability gradients and resulting router-logit gradients against dense ST.
- Compare parameter gradients under the exact chosen reduction order/tolerance.
- Verify input gradients are exactly zero outside each row's hard-active prefix.
- Verify output residual coordinates outside the hard-active prefix are bitwise unchanged when the contract promises exact preservation.
- Test repeated bucket rows, empty buckets, and all-padding batches.

No CUDA/Triton kernel is added in this change. NativeTransformer and formal training remain untouched.
