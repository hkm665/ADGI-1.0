# ADGI 4GB Training Memory and Precision Decision — 2026-12-17

Status: engineering decision / measurement plan. This document does not claim that low-precision training is implemented or validated.

## 1. Decision

Do not add FP8/INT4 weight quantization or an 8-bit optimizer to the canonical training path yet.

The first priority is to measure and reduce the actual activation peak, then close the training-entrypoint integration gaps. The current native pretraining path is full-parameter AdamW; the separate CMR runner is also AdamW. The repository has activation checkpointing in `LongContextCausalTrainer`, but no numerical precision/quantization implementation. LoRA primitives exist, but the normal `adgi.native_pretrain` CLI does not expose or invoke them.

For the current ~35.48M-parameter scale, fp32 parameter + gradient + Adam moments are approximately:

| Component | Bytes / parameter | Approximate size |
|---|---:|---:|
| Parameters | 4 | 141.9 MB |
| Gradients | 4 | 141.9 MB |
| Adam first + second moments | 8 | 283.8 MB |
| Subtotal | 16 | 567.7 MB |

This subtotal excludes activations, temporary attention/MLP buffers, CUDA context, allocator fragmentation, dataloader/pinned memory and CMR state. At 300M parameters the same subtotal is 4.8 GB, so optimizer-state compression becomes much more material at larger model scales.

An idealized 8-bit Adam estimate stores two moment values in roughly 2 bytes/parameter, giving about 10 bytes/parameter total (fp32 weights + fp32 gradients + 8-bit moments): approximately 355 MB at 35.48M and 3.0 GB at 300M. Actual implementations add block scales/metadata and may have minimum-size exceptions; measure the installed optimizer rather than treating these as exact VRAM figures. At 35.48M, the theoretical saving is only about 213 MB. It cannot be assumed to solve a long-sequence activation peak.

## 2. What the techniques actually reduce

- Activation checkpointing: reduces retained forward activations by recomputing selected forward segments during backward. This is already implemented in the CMR trainer behind `activation_checkpointing`; it must be measured for speed/RAM/VRAM trade-offs on the target device.
- LoRA: reduces trainable parameters, their gradients and optimizer state. It does not automatically remove the need to retain/recompute intermediate activations required to propagate adapter gradients through the frozen backbone.
- 8-bit Adam: compresses optimizer moments, not model weights or activations.
- FP8/BF16 compute: changes arithmetic/storage paths and may reduce activation or weight memory depending on the exact kernels and hardware; it is not equivalent to INT4 inference quantization.
- QLoRA/INT4 frozen base: an adapter-training design, not full-parameter pretraining. It must not be presented as a way to train all base weights.

Savings from two methods may be additive only when they reduce distinct live allocations. When they target the same allocation, do not add their headline savings. Benchmark the combined configuration and report actual peak allocated/reserved memory.

## 3. CMR precision guard

Keep CMR writer/compressor/reducer/reader parameters and their optimizer state in fp32 for the first controlled baseline. The current CMR gradients are sufficiently small that quantization error must not be introduced without a paired experiment.

If a lower-precision optimizer is later tested, use explicit parameter groups only if the selected optimizer's documented API supports per-group precision controls. Do not copy an unverified `bnb_8bit=True` option into the code. Verify optimizer state tensor dtypes after the first real update and save them in the report.

## 4. Checkpoint identity requirements before mixed precision or quantized optimizer

A training checkpoint must identify the precision contract independently of the architecture fingerprint. At minimum record and validate:

- `parameter_dtype`: actual model parameter/storage dtype;
- `compute_dtype`: actual matmul/forward compute dtype;
- `gradient_dtype`: actual gradient accumulation dtype;
- `optimizer_name`;
- `optimizer_state_dtype` (or per-parameter-group mapping);
- `autocast_enabled` and `autocast_dtype`;
- `quantization_scheme`, block size, scale dtype and library/version when applicable;
- `gradient_scaling` policy and scaler state when applicable.

For mixed parameter groups, store a canonical, sorted per-group manifest bound to optimizer state. Resume must fail closed if the precision/optimizer contract differs. Current CMR checkpoint identity includes an optional `optimizer_config`, but the runner currently records only optimizer name, learning rate and weight decay; it does not yet attest optimizer-state precision. Native training identity similarly does not yet declare a numerical precision policy. This is a prerequisite before introducing quantized optimizer state.

## 5. LoRA integration audit

The repository has `inject_lora_adapters()` and `configure_native_lcsi_trainability(..., train_lora_adapters=True)` primitives with unit coverage. However:

- `adgi.native_pretrain` has no LoRA CLI options;
- its default path calls `train_native_transformer()` without injecting adapters or selecting trainable parameter groups;
- the default trainer constructs AdamW over `model.parameters()`;
- adapter checkpoint/resume must inject the exact adapter topology before state restoration and bind rank, alpha, dropout, target module names, base checkpoint digest and trainable/frozen policy into training identity.

Therefore LoRA is a tested component, not yet an integrated native-pretraining mode. Do not describe it as an available memory-saving training mode until this lifecycle is implemented and tested end to end.

## 6. Required 4GB profiling matrix

Use one frozen model config, tokenizer, corpus/split, sequence length, batch size, seed and optimizer update budget. Profile at least:

1. fp32 full fine-tune, checkpointing off;
2. fp32 full fine-tune, checkpointing on;
3. fp32 LoRA adapter tune, checkpointing off;
4. fp32 LoRA adapter tune, checkpointing on;
5. only if a supported GPU/kernel stack exists: 8-bit Adam with fp32 CMR groups, compared against fp32 AdamW;
6. only if supported and semantically justified: BF16/FP16 compute, with explicit loss-scaling policy where required.

For every run record: peak CUDA allocated and reserved bytes, peak host RSS, parameter/gradient/optimizer-state bytes by dtype, activation-checkpoint policy, tokens/sec, step latency, loss, finite-gradient checks, per-module gradient and parameter-relative update norms, and exact hardware/software versions. Repeat enough steps to include optimizer-state allocation and steady-state peaks. A CPU-only smoke test is not a 4GB GPU acceptance test.

Promotion requires: no non-finite values; successful checkpoint save/resume under the exact precision identity; matched-token held-out loss within a predeclared tolerance; no CMR parameter group silently converted to low precision; and measured memory reduction large enough to justify throughput/quality trade-offs.

## 7. Immediate implementation order

1. Preserve the current fp32 AdamW path as the reference baseline.
2. Add precision/optimizer-state telemetry and identity fields before adding a low-precision optimizer.
3. Profile activation checkpointing and chunk/batch/gradient-horizon settings on the actual 4GB device.
4. Implement an explicit opt-in LoRA training lifecycle (CLI, parameter-group selection, adapter checkpoint/resume and exact identity) as a separate experiment, without changing full-pretraining defaults.
5. Only then test 8-bit Adam or mixed precision if the measured memory ledger shows optimizer/activation savings are worth their engineering and quality costs.

No quantized training, LoRA CLI integration, 4GB acceptance, CMR quality gain, or long-context capability is claimed by this decision record.
