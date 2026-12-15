# ADGI Dynamic MoE: Core-FFN Experiment Design

Status: implementation gate / experiment specification. This document does not claim a capability gain.

## Objective

Test whether conditional expert computation improves ADGI's ability to specialize across heterogeneous language, reasoning, code, and dialogue tasks without degrading generalization or creating brittle routing. This is a core-model experiment: the routing decision is made from the Transformer hidden state inside the feed-forward sublayer, not by an external tool router.

Keep Native Transformer, grouped-query causal attention, RoPE, RMSNorm, residual layout, tokenizer, and existing cognitive-state pathways intact. MoE is an optional replacement for the FFN sublayer only.

## Experimental arms

A. Dense SwiGLU baseline (current implementation).
B. Sparse MoE FFN with 4 experts, top-2 routing.
C. Sparse MoE FFN with 8 experts, top-2 routing.
D. Dense FFN with matched active parameter/FLOP budget where feasible.
E. MoE + LCSI only after B/C independently pass.

Do not switch the default model to MoE. The dense path remains the control and fallback.

## Routing contract

For each token hidden state x:

1. Compute router logits r = W_r RMSNorm(x) in fp32 for stable softmax.
2. Compute router probabilities p = softmax(r).
3. Select top-k experts (initial k=2); normalize selected probabilities to sum to one per token.
4. Dispatch each token to selected experts, apply each expert's SwiGLU, and combine weighted expert outputs.
5. Preserve token order and batch/sequence shape exactly. No token may be silently dropped.

Initial implementation should be dropless and capacity-unbounded within the existing sequence limit. Capacity-limited dispatch is a separate experiment because token dropping can confound quality comparisons.

## Optimization objectives

Use the ordinary language-model next-token loss plus two explicitly reported auxiliary terms:

- Load-balancing loss: E * sum_e(f_e * mean_token(p_e)), where f_e is the fraction of top-k assignments sent to expert e.
- Router z-loss: mean(logsumexp(r)^2).

Expose raw components and coefficients in the training output. Coefficients must be configurable and default to zero for dense mode. Never hide auxiliary losses inside an undocumented scalar.

## Initialization and compatibility

- num_experts=1 must retain the exact existing dense SwiGLU path and state-dict key layout.
- MoE config must be explicit and serialized in NativeTransformerConfig.
- Router and expert weights use the repository's normal Linear initialization; router bias is disabled initially to avoid a fixed expert preference.
- A checkpoint configured for MoE must contain every router/expert tensor. Missing or partial expert state must fail closed.
- Do not silently load a dense checkpoint as a trained MoE checkpoint. If a dense-to-MoE warm start is later explored, make it a separate named conversion that copies dense FFN weights into every expert and records conversion provenance.
- Existing dense checkpoints and default inference must remain byte-for-byte compatible at initialization.

## Required tests

1. num_experts=1 reproduces current dense outputs and checkpoint key layout.
2. Top-k indices and weights are deterministic under eval mode.
3. Every token is assigned to exactly k experts; no token loss or reordering.
4. Expert output equals the weighted sum of independently evaluated selected experts.
5. Router and expert parameters receive gradients; unselected experts receive no token-path gradient for that batch.
6. Load-balancing and z-loss are finite, differentiable, and separately reported.
7. Invalid k, expert count, non-finite logits, and malformed config are rejected.
8. Save/load round-trip preserves router decisions and logits.
9. Dense checkpoint load remains unchanged; incomplete MoE checkpoint is rejected.
10. Cached generation parity is unchanged because routing is applied only to the current token FFN.

## Evaluation protocol

Use the same tokenizer, initialization family, data order, optimizer schedule, token budget, context budget, seeds, and held-out task families across arms. Report both equal-training-token and approximately equal-compute comparisons.

Measure:
- held-out loss/perplexity by task family;
- CCL multi-turn semantic-frame accuracy and natural-language response quality separately;
- code generation and structured-output validity;
- expert assignment entropy, per-expert load, dead-expert rate, and routing stability across paraphrases;
- load-balance loss, z-loss, gradient norms, throughput, peak memory, and inference latency;
- transfer to unseen task families and retention on source-task anchors.

Run routing interventions: disable router (dense control), force one expert, permute expert IDs, and perturb router logits. A result is not accepted if aggregate scores improve while one or more task families collapse or if routing is unstable under meaning-preserving paraphrase.

## Promotion gate

Keep MoE experimental unless it beats the dense control on pre-registered held-out metrics across multiple seeds, shows healthy expert utilization, preserves safety/epistemic boundaries, and justifies its additional memory/latency/complexity. Otherwise retain dense SwiGLU and use the findings to improve data/task mixture or training instead.

## Implementation boundary

The first code increment should implement the optional FFN module and unit tests only. Training-loop integration, expert parallelism, capacity limits, router-conditioned memory, and MoE/LCSI co-training are later increments gated by the first experiment.
