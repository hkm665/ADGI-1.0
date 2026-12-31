# Direct router-probability VJP contract for compact dynamic-capacity FFN

**Status:** isolated correctness prototype; pending exact-head cloud CI. No speedup or quality claim.

## 1. Motivation

The existing compact ST path returns a per-coordinate mask gradient with shape `[B,T,R]`. The router's soft mask is formed from only three capacity probabilities and three nested-prefix masks. Its backward immediately reduces that coordinate gradient to three probability gradients.

For capacity prefixes (c_0=R/4), (c_1=R/2), and (c_2=3R/4), the exact probability gradient is:

[
\frac{\partial L}{\partial p_j}
=
\sum_{r<c_j}\frac{\partial L}{\partial m_r}.
]

There is no requirement to materialize the full `[B,T,R]` mask-gradient tensor if the compact FFN knows this three-level prefix structure.

## 2. Exact chunk aggregation

For each position, split the eligible support into three consecutive chunks of width (R/4). Let:

[
g_r = \bar y_r\,\delta_r + x_r\,v_r,
]

where (ar y) is the upstream output gradient, (delta=W_{down}h), and
(v=W_{gate}^{T}\bar g+W_{up}^{T}\bar u) is the derivative through the masked FFN input.

For chunk (q\in\{0,1,2\}), compute the scalar:

[
s_q=\sum_{r\in q}g_r.
]

Then the exact gradients for the three nested-prefix probabilities are:

[
[\partial L/\partial p_0,\partial L/\partial p_1,\partial L/\partial p_2]
=
[s_0,\ s_0+s_1,\ s_0+s_1+s_2].
]

The returned ([...,3]) probability gradient flows through the router's existing softmax graph, so the temperature and logits derivatives remain those of ordinary autograd. This is algebraic aggregation, not a new gradient estimator.

The active FFN-input gradient is still gathered only at active coordinates. The chunk-local VJP values can be reused to write those active input gradients; no second projection is needed.

## 3. Implementation boundary

New API:
- `compact_router_st_swiglu_residual(..., hard_mask, probabilities)`

It:
- uses `hard_mask` for discrete compact forward;
- accepts the same three softmax probabilities that construct the router's nested-prefix soft mask;
- returns exact gradients directly to those probabilities;
- validates that hard masks are supported nested prefixes;
- does not construct a full-width ST-mask gradient tensor.

The original `compact_st_swiglu_residual(..., hard_mask, st_mask)` remains unchanged as a dense-reference-compatible API. Keep both during the pilot so tests can compare the new direct probability VJP against the old exact path and the dense ST reference.

## 4. Cost and memory claims

The direct probability VJP does **not** reduce the leading linear-projection MAC count: it still needs the exact derivatives over every coordinate eligible under the maximum 3R/4 prefix. It changes the aggregation and intermediate representation:
- removes the per-position ([R]) mask-gradient output from the custom autograd boundary;
- replaces the full support mask-gradient vector with three scalar chunk reductions;
- returns only three probability gradients per position;
- may reduce intermediate storage and autograd graph work.

The current Python implementation performs chunked operations and may be slower due to loop/kernel-launch overhead. A fused GPU kernel is needed to test whether this algebraic form improves runtime. Report measured forward/backward latency, peak allocated memory, and actual kernel counts separately from MAC estimates.

## 5. Acceptance gates

- compare output and gradients for residual, FFN input, gate/up/down weights, and router logits against the dense ST reference in float64;
- include padding, empty/zero capacity, all three capacity levels, and repeated masks;
- reject non-prefix hard masks and malformed probability inputs;
- verify exact-head cloud CI;
- benchmark old exact ST-mask VJP and direct probability VJP on target hardware before making any performance claim.

No NativeTransformer integration, formal training, or checkpoint-schema change is authorized by this prototype.
