"""Strict Qwen2.5-Instruct to ADGI Native Transformer weight conversion.

The conversion preserves the source 24-layer function while exposing 48 physical
ADGI blocks: each source block is followed by an exact identity residual block.
No source weights are resized, averaged, or discarded.
"""
from __future__ import annotations

from typing import Any

from .native_transformer import NativeTransformerConfig, build_model


def convert_qwen25_instruct_to_adgi48(
    source_model: Any, *, max_seq_len: int = 4096,
):
    """Map a Qwen2.5-0.5B-Instruct model into 48 ADGI blocks.

    Source blocks occupy even target indices. Odd target blocks are exact
    identity residuals (zero attention output and zero SwiGLU down projection).
    This preserves the source model's logits before any ADGI/SFT update.
    """
    import torch

    source_config = source_model.config
    required = {
        "model_type": "qwen2",
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
    }
    for field, expected in required.items():
        actual = getattr(source_config, field, None)
        if actual != expected:
            raise ValueError(f"unsupported Qwen source config {field}: expected {expected!r}, got {actual!r}")
    if getattr(source_config, "rope_scaling", None) not in (None, {}):
        raise ValueError("Qwen source must use unscaled RoPE")
    if getattr(source_config, "use_sliding_window", False):
        raise ValueError("Qwen source sliding-window attention is not supported")
    if getattr(source_config, "hidden_act", None) != "silu":
        raise ValueError("Qwen source must use SiLU SwiGLU")
    if len(source_model.model.layers) != 24:
        raise ValueError("Qwen source must expose exactly 24 decoder blocks")

    source_embedding = source_model.model.embed_tokens.weight
    if not torch.equal(source_model.lm_head.weight, source_embedding):
        raise ValueError("Qwen source embeddings are not tied as declared")
    for index, layer in enumerate(source_model.model.layers):
        attention = layer.self_attn
        if any(getattr(attention, name).bias is None for name in ("q_proj", "k_proj", "v_proj")):
            raise ValueError(f"Qwen source layer {index} is missing Q/K/V biases")
        if getattr(attention.o_proj, "bias", None) is not None:
            raise ValueError("Qwen source output projection bias is not supported")

    config = NativeTransformerConfig(
        vocab_size=151936,
        d_model=896,
        n_layers=48,
        n_heads=14,
        n_kv_heads=2,
        d_ff=4864,
        max_seq_len=max_seq_len,
        max_position_embeddings=int(source_config.max_position_embeddings),
        rope_theta=float(source_config.rope_theta),
        dropout=0.0,
        norm_eps=float(source_config.rms_norm_eps),
        tie_embeddings=True,
        enable_lcsi=False,
        activation_checkpointing=False,
        qkv_bias=True,
        ffn_type="swiglu",
    )
    config.validate()
    source_parameter = next(source_model.parameters())
    target = build_model(config).to(device=source_parameter.device, dtype=source_parameter.dtype)
    target.eval()

    def copy_parameter(destination, origin, label):
        if destination.shape != origin.shape:
            raise ValueError(
                f"shape mismatch for {label}: target {tuple(destination.shape)}, "
                f"source {tuple(origin.shape)}"
            )
        destination.copy_(origin)

    with torch.no_grad():
        copy_parameter(target.token_embedding.weight, source_embedding, "token_embedding")
        copy_parameter(target.final_norm.weight, source_model.model.norm.weight, "final_norm")
        # These embeddings are not added on the ordinary token path. Keeping
        # them zero avoids injecting an untrained type signal into future paths.
        target.context_type_embedding.weight.zero_()

        for source_index, source_layer in enumerate(source_model.model.layers):
            target_index = source_index * 2
            target_layer = target.layers[target_index]
            source_attention = source_layer.self_attn
            target_attention = target_layer.attention
            for name in ("q_proj", "k_proj", "v_proj"):
                copy_parameter(
                    getattr(target_attention, name).weight,
                    getattr(source_attention, name).weight,
                    f"layers.{source_index}.attention.{name}.weight",
                )
                copy_parameter(
                    getattr(target_attention, name).bias,
                    getattr(source_attention, name).bias,
                    f"layers.{source_index}.attention.{name}.bias",
                )
            copy_parameter(
                target_attention.o_proj.weight,
                source_attention.o_proj.weight,
                f"layers.{source_index}.attention.o_proj.weight",
            )
            copy_parameter(
                target_layer.attn_norm.weight,
                source_layer.input_layernorm.weight,
                f"layers.{source_index}.attn_norm.weight",
            )
            copy_parameter(
                target_layer.ffn_norm.weight,
                source_layer.post_attention_layernorm.weight,
                f"layers.{source_index}.ffn_norm.weight",
            )
            for name in ("gate_proj", "up_proj", "down_proj"):
                copy_parameter(
                    getattr(target_layer.feed_forward, name).weight,
                    getattr(source_layer.mlp, name).weight,
                    f"layers.{source_index}.feed_forward.{name}.weight",
                )

            # The odd block is an exact residual identity for every input:
            # attention output = 0 and SwiGLU output = 0.
            identity_layer = target.layers[target_index + 1]
            identity_layer.attention.o_proj.weight.zero_()
            identity_layer.feed_forward.down_proj.weight.zero_()

    if target.lm_head.weight is not target.token_embedding.weight:
        raise AssertionError("ADGI target did not preserve tied input/output embeddings")
    if any(not torch.isfinite(parameter).all().item() for parameter in target.parameters()):
        raise ValueError("converted ADGI model contains non-finite parameters")

    mapping = {
        "source_architecture": "Qwen2ForCausalLM",
        "source_layers": 24,
        "target_physical_layers": 48,
        "source_layer_target_indices": list(range(0, 48, 2)),
        "identity_layer_target_indices": list(range(1, 48, 2)),
        "identity_policy": "zero_attention_o_proj_and_swiglu_down_proj",
        "source_weights_resized": False,
        "source_weights_averaged": False,
        "source_weights_discarded": False,
        "function_preserving_by_identity_insertion": True,
    }
    return target, mapping
