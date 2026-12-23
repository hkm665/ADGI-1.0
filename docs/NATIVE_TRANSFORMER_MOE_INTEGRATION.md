# Native Transformer Sparse MoE Integration — Experimental

## Status

Sparse Mixture-of-Experts is now an optional feed-forward architecture inside the Native Transformer. The default remains the existing dense SwiGLU FFN. This is a model-architecture experiment, not evidence that MoE improves ADGI language capability or training efficiency.

## Configuration

- `ffn_type="swiglu"` (default): unchanged dense FFN.
- `ffn_type="moe"`: replace each block's dense FFN with `NativeTopKMoE`.
- `moe_num_experts`: number of SwiGLU experts (default 4).
- `moe_top_k`: experts selected per valid token (default 2).
- `moe_aux_loss_coefficient`: router load-balance auxiliary-loss coefficient (default 0.01).
- `moe_max_routed_tokens`: hard upper bound on valid tokens routed in one block invocation (default 16,384).

All fields are validated. Dense remains the baseline and does not instantiate experts or router parameters.

## Native forward/training integration

Each Transformer block passes its normalized hidden states and current-position validity mask to the sparse router. In cached decoding, self-attention receives a mask spanning cached keys plus the current token; MoE dispatch receives only the current hidden-state positions. Padding tokens are not routed. Valid tokens are never silently dropped; exceeding the configured routed-token budget fails closed.

The model aggregates per-layer router auxiliary losses by mean and returns:
- `language_model_loss`: ordinary next-token cross entropy;
- `moe_aux_loss`: mean auxiliary load-balance loss across MoE layers;
- `loss`: their sum, used by the existing trainer.

The output also includes per-layer router telemetry: expert assignment counts, load fractions, router importance/entropy, active expert count, and load concentration. Training history records language-model and auxiliary losses separately so a reduction in the combined objective is not misread as language-model acquisition.

Top-1 routing retains its selected probability as the gate weight; renormalizing top-1 to 1 would sever the task-loss gradient to the router. Top-k greater than one normalizes selected weights.

## Continual-learning composition

The Native trainer can combine MoE task loss with optional EWC and approved replay:
- `loss = language_model_loss + moe_aux_loss + ewc_penalty`;
- Fisher estimation uses `language_model_loss` rather than the auxiliary router-balance term;
- EWC is bound to the exact trainable parameter snapshot and stores Fisher/anchor tensors in the Native checkpoint;
- approved replay examples may include typed LCSI records and are sampled deterministically by `replay_seed + epoch_index`;
- replay buffer state and epoch cursor are saved with the model, optimizer and EWC state, and resume rejects changed replay count/seed or missing state.

`configure_native_lcsi_trainability` has explicit opt-ins for LoRA adapter and MoE router/expert parameters. In a composite run, call it after LoRA injection so the intended trainable parameter set is exactly the LCSI reader + requested LoRA adapters + requested MoE router/experts. EWC Fisher must be estimated after this trainability policy is applied.

## Checkpoint contract

The checkpoint model config binds dense-vs-MoE FFN family and all expert/router settings. Pre-MoE configs without these fields are interpreted as dense SwiGLU. A dense checkpoint cannot load into a MoE model, and a MoE checkpoint must match the exact expert count, top-k and routing configuration. Existing LCSI checkpoint migration remains separate and only permits the wholly absent LCSI parameter namespace.

## Validation added

- Dense default remains expert-free.
- MoE model forward returns finite LM and router losses.
- Padding is excluded from routed-token counts.
- Task language-model loss has a nonzero router gradient for top-1.
- Full-sequence and cached logits agree; generation exercises the cached path.
- Invalid expert counts, top-k and auxiliary coefficients are rejected.
- Standard trainer reports separate LM/auxiliary losses and round-trips the exact MoE checkpoint.
- Existing primitive tests cover top-1/top-k gradients, load telemetry, all-padding input, capacity bounds, dtype/device and autocast behavior.

## Promotion experiment required

Compare dense SwiGLU and MoE from the same pretrained checkpoint, tokenizer, corpus, sequence length, optimizer/token budget and seeds. Measure held-out language-model loss/perplexity, task-family acquisition and retention, router specialization, active-expert diversity, load concentration, throughput, memory, latency, and parameter/active-FLOP cost. Include top-1/top-2 and expert-count ablations. MoE remains experimental unless reproducible gains survive compute-matched and parameter-aware comparisons without collapse or regressions.
