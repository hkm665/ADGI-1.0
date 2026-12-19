# ADGI 4 GiB training memory accounting and precision decision

Status: engineering contract and measurement plan. No 4 GiB target-GPU fit, 8-bit optimizer benefit, or low-precision quality result is claimed.

## 1. Account for separate memory terms

A training run must report these terms independently:

1. Parameter storage: resident model parameter tensors and any FP32 master-weight copy.
2. Gradients: resident gradient tensors for trainable parameters, including accumulation behavior.
3. Optimizer state: actual state tensors (Adam first/second moments, step counters, quantization scales/metadata), split by device.
4. Activations: saved forward intermediates required by backward; report peak with and without activation checkpointing.
5. Temporary workspaces: attention/MLP kernels, logits, communication buffers and transient tensors.
6. Allocator/runtime overhead: PyTorch allocated and reserved peaks, CUDA context, library workspaces, fragmentation and other processes.
7. Host memory/offload: CPU-resident optimizer state, gradients, pinned staging buffers and transfer volume/time.

Do not infer peak GPU memory from parameter count alone. Record torch.cuda.max_memory_allocated, max_memory_reserved, current allocated/reserved, device total/free memory, process/device identity, peak host RSS, and step time after warmup. Synchronize before sampling. Record the exact model profile, sequence/chunk size, batch/microbatch, gradient horizon, activation-checkpoint policy, optimizer, dtypes, accumulation steps and software versions.

## 2. Illustrative lower-bound arithmetic

For a 35,484,416-parameter full-FP32 model with all parameters trainable and ordinary AdamW:

| Component | Bytes / parameter | Approximate bytes | Decimal MB |
|---|---:|---:|---:|
| FP32 parameters | 4 | 141,937,664 | 141.9 |
| FP32 gradients | 4 | 141,937,664 | 141.9 |
| FP32 Adam m + v | 8 | 283,875,328 | 283.9 |
| Total before activations/workspaces | 16 | 567,750,656 | 567.8 |

A simplified 8-bit-moment estimate is 4 B parameters + 4 B gradients + 2 B optimizer moments = 10 B/parameter, or about 354.8 MB. The idealized saving is about 212.9 MB (203 MiB), not 142 MB. Actual 8-bit optimizers add block scales/metadata and may keep small tensors in higher precision; measure actual state tensors and peak allocations.

For 300M parameters, the same simplified estimates are 4.8 GB for FP32 parameters+gradients+Adam moments and 3.0 GB with 8-bit moments. These are storage lower bounds, not evidence that the full training step fits in a 4 GiB GPU.

ZeRO-Offload figures depend on stage and exact offload targets. If FP32 parameters remain on GPU while gradients and optimizer state are offloaded, the parameter floor is about 4 B/parameter (141.9 MB for 35.48M). If gradients remain on GPU too, the floor is about 8 B/parameter (283.9 MB). Report stage, parameter/gradient dtypes, optimizer implementation and offloaded tensors; never label one number simply “ZeRO-Offload”.

## 3. Current candidate facts

- The opt-in multi-document CMR runner uses torch.optim.AdamW for the trainer parameters.
- The v3 CMR checkpoint identity binds optimizer configuration but does not yet bind a normalized numerical-precision/offload configuration.
- LongContextCausalTrainer supports optional chunk-forward activation checkpointing. This is not proof that the default native-pretraining path uses activation checkpointing.
- LoRA components and trainability detection exist, but the reviewed native training entry point does not call inject_lora_adapters; this is not yet a complete LoRA training workflow.
- No target 4 GiB CUDA profile, FP32-vs-8-bit optimizer comparison, or precision-related held-out quality result is established here.

## 4. Decision for the canonical 48-layer profile

Keep FP32 AdamW as the reference optimizer and preserve the 48-layer baseline. Do not introduce mandatory bitsandbytes or DeepSpeed dependencies based on arithmetic estimates.

The first 4 GiB engineering pass should measure and reduce the largest observed term:
- If activations dominate: test microbatch 1, bounded chunk length, gradient accumulation and activation checkpointing in the actual training entry point.
- If optimizer state is a material fraction of peak: test an opt-in 8-bit optimizer against FP32 AdamW with identical initialization, data order, target-token budget, optimizer-step count and held-out evaluation.
- If transfers/offload dominate: profile PCIe/CPU step time before adopting ZeRO-Offload; compare only a fully specified stage and offload policy.
- Do not combine optimizer-state compression and optimizer-state offload as though their savings were additive.

A small gradient magnitude alone does not establish that 8-bit moments erase a CMR update. Keep CMR FP32 as the control; any low-bit CMR optimizer use is an isolated experiment with per-module gradient, moment and parameter-update telemetry.

## 5. Precision identity required before feature introduction

Before enabling AMP, FP16/BF16/FP8, 8-bit optimizer state or offload in a resumable training path, add a normalized precision configuration to checkpoint identity and checkpoint schema. At minimum distinguish:

- parameter storage dtype;
- forward/autocast enabled state and compute dtype;
- gradient dtype and gradient-scaling policy;
- optimizer implementation/version and optimizer-state representation/dtype;
- GradScaler configuration and state, when used;
- offload policy and target device, when used.

Do not compress these meanings into one compute_dtype field. A changed precision or offload configuration must fail closed on resume unless an explicit, tested migration exists. Preserve optimizer/scaler state as part of the checkpoint payload.

## 6. Required matched experiment

Only run an 8-bit optimizer experiment after a baseline profile on the actual target GPU:
- same 48-layer model initialization, tokenizer, corpus/split, document order and seed;
- same effective training target tokens, optimizer-step count, batch/chunk/TBPTT settings and learning-rate schedule;
- FP32 AdamW control versus opt-in 8-bit moments;
- record actual optimizer-state tensor bytes by device, peak allocated/reserved CUDA memory, peak RSS, step throughput, non-finite events, gradient/update norms by module, train/held-out loss and task quality;
- repeat at least three seeds before any promotion claim.

Promotion requires a material measured memory/throughput benefit with no unacceptable held-out quality regression. A smoke run or successful CI only validates plumbing.

## 7. Implemented checkpoint precision identity (CMR schema v4)

The opt-in multi-document CMR path now writes an explicit `adgi-precision-config-v1` object into run telemetry and the CMR checkpoint identity. Its FP32 baseline declares parameter storage, forward autocast state/compute dtype, gradient dtype/scaling, optimizer-state dtype/quantization and offload policy separately.

The causal checkpoint schema is now v4. The v4 loader requires an exact identity match; v3 checkpoints are not silently reinterpreted as v4. Existing callers that omit a precision configuration receive the canonical FP32/no-autocast/no-scaling/no-quantization/no-offload contract. Any future non-default precision run must pass its full explicit precision object on both save and load.

This is identity plumbing only. It does not enable AMP, low-bit optimizer states, offload or any quantized model tensors.
