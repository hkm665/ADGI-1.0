# ADGI Native Sparse MoE — First Experimental Primitive

> **Historical design note; superseded by [Native Transformer Sparse MoE Integration](NATIVE_TRANSFORMER_MOE_INTEGRATION.md).** The standalone-prototype description below predates integration into `TransformerBlock` and the Native training objective. Use the integration document and current code as the implementation source of truth.

## Why this line exists

This document records the original standalone MoE primitive and its initial research rationale. The current Native Transformer can optionally integrate `NativeTopKMoE` as its feed-forward architecture; dense SwiGLU remains the default.

This is distinct from ADGI's existing system-level expert workflow router. System experts are versioned business/task workflows; neural MoE experts are parameterized subnetworks inside token computation. They must not be conflated.

## Implemented research primitive

adgi.native_moe.NativeTopKMoE is a standalone, opt-in feed-forward module:

- A learned linear router produces per-token expert probabilities.
- Top-k routing selects one or two experts per valid token.
- Top-1 retains the selected router probability as its gate weight so task loss can train the router; top-k>1 renormalizes selected weights before combining expert outputs.
- Experts use conventional SwiGLU feed-forward networks.
- Padding is excluded from routing, expert execution, load statistics and auxiliary loss; padded output vectors are zero.
- A differentiable probability/load-balancing auxiliary loss is returned separately from task loss.
- Router entropy, expert importance and load fractions are exposed for collapse diagnostics.
- `expert_assignment_counts` explicitly counts token-to-expert assignments (each token contributes `top_k` assignments); the legacy `expert_token_counts` key is retained as an alias. `routed_token_count` is the number of unique valid tokens.
- `active_expert_count`, max/min load fraction and `load_concentration = num_experts * sum(load_fraction^2)` expose hard assignment collapse, including deterministic ties where router probabilities are uniform.
- Expert outputs are accumulated in the input tensor dtype so CPU/CUDA autocast output dtypes do not collide with the routing buffer.
- Inputs are checked for finite floating-point values and must reside on the same device as the MoE parameters.
- A configurable valid-token ceiling bounds dispatch work.

The module never silently adds auxiliary loss to the language-model loss. A future integration must add it explicitly and record its coefficient in training/checkpoint metadata. The default Native Transformer remains dense and checkpoint-compatible.

## Deliberate first-version limits

- No expert capacity dropping: every valid token receives exactly top-k experts. This avoids silent token loss while routing behavior is measured.
- No expert parallelism or distributed all-to-all.
- No learned expert creation/deletion or router update controller.
- No claim that experts become semantically specialized.
- No production inference optimization or speedup claim.

## Required ablations

On the same base checkpoint, corpus, token budget, optimizer schedule and random seeds compare: dense SwiGLU baseline; MoE top-1; MoE top-2; MoE without auxiliary balance loss; and MoE with at least two balance coefficients.

Report validation loss/perplexity, downstream held-out task accuracy, wall-clock throughput, peak memory, total and active parameters, expert-load entropy, max/min expert load, dead-expert rate, routing stability across paraphrases, and variance across seeds. Sparse activation alone does not guarantee a wall-clock win.

## Promotion gate

Only integrate into TransformerBlock after exact-head tests pass, dense-path identity/checkpoint tests pass, and the ablation shows a repeatable held-out quality or cost advantage without routing collapse or unacceptable regression. This first PR is a mechanism prototype, not evidence of improved intelligence.
