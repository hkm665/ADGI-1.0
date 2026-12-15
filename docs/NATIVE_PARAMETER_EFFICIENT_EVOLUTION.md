# ADGI Native Parameter-Efficient Evolution — LoRA

## Research question

Can ADGI evolve through small, independently versioned parameter deltas while keeping the foundational Transformer weights frozen? This is a complementary axis to selective knowledge assimilation and continual-learning regularization.

## Implemented

- `LoRALinear`: frozen base linear projection plus trainable low-rank residual branch.
- `inject_lora_adapters`: freezes the full base model and injects adapters only into explicitly selected Linear paths (default: attention Q and V projections).
- Adapter-only serialization: stores A/B tensors and rank/alpha/dropout metadata, not a second copy of the base model.
- Strict loading contract: adapter must match base checkpoint SHA-256, model config, tokenizer metadata, exact target module names, rank and tensor shapes.
- Load order is intentional: load the untouched base checkpoint first, inject the same LoRA target paths/rank/alpha, then load the adapter artifact. Injection wraps each selected Linear under a `.base` child, so an ordinary base checkpoint must not be loaded into an already-injected model.
- Weights-only load and finite-value checks.
- Smoke tests verify zero-initialized adapters preserve original logits, standard Native training updates adapter tensors while frozen base parameters remain byte-identical, and adapter artifacts round-trip with strict base/config/tokenizer/dropout checks.
- LCSI trainability can explicitly compose the LCSI readers with injected LoRA A/B parameters through `configure_native_lcsi_trainability(train_lora_adapters=True)`; the backbone and shared embeddings remain frozen unless separately opted in.

## Why this may matter for an evolvable model

- A stable foundational parameter set can remain frozen.
- New domains or learning stages can be represented as separate adapters.
- Adapters can be versioned, evaluated, rolled back, or activated by explicit policy without merging them into the base model.
- This creates a practical experiment for separating foundational capability from domain/task-specific parameter updates.

## Limitations and required experiments

- This is not yet a production adapter router, multi-adapter composition engine, or merge/unmerge implementation.
- A low-rank adapter may not have enough capacity for broad language learning; rank and target-layer ablations are required.
- Separate adapters do not automatically prevent conflicting behaviors when multiple adapters are active.
- Compare full fine-tuning, LoRA ranks/layer targets, EWC, replay, and combinations under matched compute/data.
- Measure new-task acquisition, old-task retention, general-domain regression, calibration, adapter size, latency and activation interference on sealed task families.
- No capability gain is claimed from the smoke test.
