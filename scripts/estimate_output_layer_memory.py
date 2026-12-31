#!/usr/bin/env python3
"""Analytic output-projection memory ledger (estimates, not measured peak memory)."""
from __future__ import annotations

import argparse
import json


DTYPE_BYTES = {"fp16": 2, "bf16": 2, "fp32": 4, "fp64": 8}


def mib(nbytes: int) -> float:
    return nbytes / (1024.0 ** 2)


def build_ledger(*, vocab: int, d_model: int, positions: int,
                 position_chunk: int, vocab_tile: int,
                 parameter_dtype: str, activation_dtype: str,
                 gradient_dtype: str, accumulator_dtype: str,
                 optimizer_state_dtype: str, include_adamw: bool,
                 optimizer_tile_size: int = 65536) -> dict:
    dims = (vocab, d_model, positions, position_chunk, vocab_tile,
            optimizer_tile_size)
    if any(x <= 0 for x in dims):
        raise ValueError("all dimensions and tile sizes must be positive")
    dtypes = (parameter_dtype, activation_dtype, gradient_dtype,
              accumulator_dtype, optimizer_state_dtype)
    if any(x not in DTYPE_BYTES for x in dtypes):
        raise ValueError("unsupported dtype")
    if position_chunk > positions:
        position_chunk = positions
    if vocab_tile > vocab:
        vocab_tile = vocab

    weight_elements = vocab * d_model
    hidden_elements = positions * d_model
    dense_logits_elements = positions * vocab
    position_logits_elements = position_chunk * vocab
    streaming_logits_elements = position_chunk * vocab_tile
    optimizer_moments = 2 if include_adamw else 0
    optimizer_tile_elements = min(optimizer_tile_size, weight_elements)

    entries = {
        "output_weight": weight_elements * DTYPE_BYTES[parameter_dtype],
        "output_weight_gradient": weight_elements * DTYPE_BYTES[gradient_dtype],
        "adamw_first_and_second_moments": (
            optimizer_moments * weight_elements * DTYPE_BYTES[optimizer_state_dtype]
        ),
        "tiled_adamw_denominator_temporary": (
            optimizer_tile_elements * DTYPE_BYTES[optimizer_state_dtype]
            if include_adamw else 0
        ),
        "saved_hidden_states": hidden_elements * DTYPE_BYTES[activation_dtype],
        "hidden_gradient": hidden_elements * DTYPE_BYTES[gradient_dtype],
        "targets_int64": positions * 8,
        "dense_full_logits_lower_bound": dense_logits_elements * DTYPE_BYTES[activation_dtype],
        "position_chunk_logits_upper_bound": position_logits_elements * DTYPE_BYTES[activation_dtype],
        "streaming_tile_logits_upper_bound": streaming_logits_elements * DTYPE_BYTES[activation_dtype],
        # Backward holds FP32/FP64 logits and probabilities for a tile at once.
        "streaming_backward_logits_and_probabilities": (
            2 * streaming_logits_elements * DTYPE_BYTES[accumulator_dtype]
        ),
        # Low-precision F.linear output may briefly coexist with its widened accumulator copy.
        "streaming_backward_low_precision_projection_tile": (
            streaming_logits_elements * DTYPE_BYTES[activation_dtype]
            if DTYPE_BYTES[activation_dtype] < DTYPE_BYTES[accumulator_dtype] else 0
        ),
        "position_chunk_full_weight_grad_accumulator": (
            weight_elements * DTYPE_BYTES["fp32"]
            if accumulator_dtype == "fp32" else weight_elements * DTYPE_BYTES["fp64"]
        ),
        "streaming_fp32_or_fp64_weight_grad_tile": (
            vocab_tile * d_model * DTYPE_BYTES[accumulator_dtype]
        ),
        "hidden_gradient_accumulator": hidden_elements * DTYPE_BYTES[accumulator_dtype],
    }
    return {
        "dimensions": {
            "vocab": vocab, "d_model": d_model, "positions": positions,
            "position_chunk": position_chunk, "vocab_tile": vocab_tile,
            "optimizer_tile_size": optimizer_tile_size,
        },
        "dtypes": {
            "parameter": parameter_dtype, "activation_compute_assumption": activation_dtype,
            "returned_gradient": gradient_dtype, "accumulator": accumulator_dtype,
            "optimizer_state": optimizer_state_dtype,
        },
        "adamw_included": include_adamw,
        "output_parameter_gradient_adamw_bytes": (
            entries["output_weight"] + entries["output_weight_gradient"]
            + entries["adamw_first_and_second_moments"]
        ),
        "output_parameter_gradient_adamw_mib": round(mib(
            entries["output_weight"] + entries["output_weight_gradient"]
            + entries["adamw_first_and_second_moments"]
        ), 4),
        "components_bytes": entries,
        "components_mib": {k: round(mib(v), 4) for k, v in entries.items()},
        "notes": [
            "Component rows are alternatives or overlapping live allocations; do not sum every row into a single peak.",
            "Dense/position/streaming logits rows are alternative intermediate bounds.",
            "The full output-weight gradient is returned in every method. In position-chunked mode, when gradient dtype equals accumulator dtype, the full accumulator is itself the returned gradient; if they differ, casting can temporarily require both.",
            "Streaming keeps a full returned gradient plus one FP32/FP64 vocabulary-tile accumulator; the tile is additional temporary storage.",
            "Streaming backward also holds a vocabulary-tile logits tensor and probability tensor together; the ledger reports their combined accumulator-dtype footprint separately from the forward logits bound.",
            "For low-precision projection, a compute-dtype projection tile may briefly coexist with its widened accumulator copy during conversion.",
            "AdamW moments are assumed to be two full tensors with the selected optimizer-state dtype; actual optimizer implementation may differ.",
            "The tiled AdamW denominator temporary is one explicit square-root tile in the optimizer-state dtype; it is an analytic bound, not a measured saving versus foreach/fused optimizer kernels.",
            "Excludes Transformer activations, attention, allocator fragmentation, CUDA workspaces, kernel temporaries, and optimizer implementation overhead.",
            "Analytic ledger only; it is not a measured PyTorch or CUDA peak.",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab", type=int, required=True)
    p.add_argument("--d-model", type=int, required=True)
    p.add_argument("--positions", type=int, required=True)
    p.add_argument("--position-chunk", type=int, default=32)
    p.add_argument("--vocab-tile", type=int, default=1024)
    p.add_argument("--parameter-dtype", choices=DTYPE_BYTES, default="fp32")
    p.add_argument("--activation-dtype", choices=DTYPE_BYTES, default="fp32")
    p.add_argument("--gradient-dtype", choices=DTYPE_BYTES, default="fp32")
    p.add_argument("--accumulator-dtype", choices=("fp32", "fp64"), default="fp32")
    p.add_argument("--optimizer-state-dtype", choices=DTYPE_BYTES, default="fp32")
    p.add_argument("--optimizer-tile-size", type=int, default=65536)
    p.add_argument("--no-adamw", action="store_true")
    args = p.parse_args()
    result = build_ledger(
        vocab=args.vocab, d_model=args.d_model, positions=args.positions,
        position_chunk=args.position_chunk, vocab_tile=args.vocab_tile,
        parameter_dtype=args.parameter_dtype, activation_dtype=args.activation_dtype,
        gradient_dtype=args.gradient_dtype, accumulator_dtype=args.accumulator_dtype,
        optimizer_state_dtype=args.optimizer_state_dtype,
        include_adamw=not args.no_adamw,
        optimizer_tile_size=args.optimizer_tile_size,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
