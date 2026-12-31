"""Estimate vocabulary-dependent parameter and output-logit costs for ADGI's dense baseline.

This is an analytical calculator, not a runtime benchmark. It models the current
12-layer dense SwiGLU/GQA architecture and deliberately rejects unsupported
experimental branches rather than silently miscounting them.
"""
from __future__ import annotations

import argparse
import json


def estimate_cost(
    *,
    vocab_size: int,
    d_model: int = 128,
    n_layers: int = 12,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    d_ff: int = 352,
    context_types: int = 6,
    tie_embeddings: bool = True,
) -> dict[str, int | bool]:
    values = (vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_ff, context_types)
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in values):
        raise ValueError("all dimensions must be positive integers")
    if vocab_size < 4:
        raise ValueError("vocab_size must include four reserved IDs")
    if d_model % n_heads or n_heads % n_kv_heads:
        raise ValueError("head counts must divide model width")
    if not isinstance(tie_embeddings, bool):
        raise ValueError("tie_embeddings must be bool")

    head_dim = d_model // n_heads
    kv_width = n_kv_heads * head_dim
    # q/o projections each map d_model -> d_model; k/v map d_model -> kv_width.
    attention_per_layer = 2 * d_model * d_model + 2 * d_model * kv_width
    # SwiGLU has gate, up and down matrices, all bias-free in native_transformer.py.
    ffn_per_layer = 3 * d_model * d_ff
    # Two RMSNorm scale vectors per block.
    norms_per_layer = 2 * d_model
    transformer_params = n_layers * (
        attention_per_layer + ffn_per_layer + norms_per_layer
    )
    shared_non_vocab_params = transformer_params + d_model + context_types * d_model
    embedding_params = vocab_size * d_model
    output_params = 0 if tie_embeddings else vocab_size * d_model
    total = shared_non_vocab_params + embedding_params + output_params

    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "tie_embeddings": tie_embeddings,
        "embedding_matrix_parameters": embedding_params,
        "unique_output_matrix_parameters": output_params,
        "non_vocabulary_parameters": shared_non_vocab_params,
        "total_unique_parameters": total,
        "output_logits_multiply_accumulates_per_token": vocab_size * d_model,
        "output_logits_flops_per_token_approx": 2 * vocab_size * d_model,
        "fp32_logits_bytes_per_position": vocab_size * 4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[32768, 65536, 131072])
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=352)
    parser.add_argument("--untie-embeddings", action="store_true")
    args = parser.parse_args()
    results = [
        estimate_cost(
            vocab_size=size,
            d_model=args.d_model,
            n_layers=args.layers,
            n_heads=args.heads,
            n_kv_heads=args.kv_heads,
            d_ff=args.d_ff,
            tie_embeddings=not args.untie_embeddings,
        )
        for size in args.vocab_sizes
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

# Cloud CI validates this analytical estimate against actual model instances.
