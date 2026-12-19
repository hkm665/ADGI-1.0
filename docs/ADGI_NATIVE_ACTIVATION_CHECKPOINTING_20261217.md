# Native Transformer Activation Checkpointing

Status: opt-in implementation; correctness CI pending; target-GPU memory acceptance not run.

## Scope

`NativeTransformerConfig.activation_checkpointing` defaults to `false`. When enabled, the ordinary `ADGINativeTransformer.forward()` training path checkpoints each dense SwiGLU Transformer block using PyTorch non-reentrant checkpointing with RNG preservation.

The checkpoint path is selected only when the model is in training mode, autograd is enabled, `use_cache=False`, and no `past_key_values` prefix is supplied. Training calls that consume a precomputed KV prefix fall back to the ordinary block path so the cached keys/values and combined attention mask remain identical. Evaluation, generation, and KV-cache paths continue to use the ordinary block forward path. The recurrent LCSI state tensor is passed as an explicit checkpoint input so its gradient is preserved. Per-layer module binding prevents recomputation from accidentally using a later loop iteration's block.

MoE is rejected at configuration validation while this feature is enabled. Its auxiliary-loss and router-statistics outputs need a separate, explicitly tested checkpoint contract; this implementation does not silently drop or recompute those outputs.

## Correctness evidence required

The Native Transformer tests compare checkpointed and baseline loss/logits and parameter gradients, including gradients with respect to LCSI state inputs. Additional tests cover opt-in default behavior, explicit MoE rejection, evaluation parity, KV-cache execution, training with a past-KV prefix and `use_cache=False`, and dropout RNG/gradient parity.

These are software correctness tests, not evidence of reduced VRAM on a 4 GiB GPU. Memory acceptance requires a named target device and matched baseline/checkpointed runs reporting peak allocated and reserved VRAM, host RSS, step time, sequence length, batch size, model profile, optimizer, and software versions.

## Operational boundary

Activation checkpointing trades additional forward recomputation for reduced saved-activation memory. It does not reduce parameter, gradient, or Adam-state storage. Keep FP32 AdamW and all default training semantics unchanged until measured target-device evidence justifies another policy.
