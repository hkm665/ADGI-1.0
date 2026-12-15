"""Orthogonal initialization-vs-data-order diagnostic for the content-only seed failure.

Diagnostic only: no acceptance threshold or production model behavior is changed.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_conditioning_experiment import (
    BATCH_SIZE, LEARNING_RATE, STEPS, evaluate, make_batch,
)
from scripts.experiment_trace import TRACE_STEPS, training_snapshot

INIT_SEEDS = (1729, 2718, 31415, 42424, 65537)
DATA_SEEDS = (1729, 42424, 65537)
EVAL_SEED = 65636


def parameter_digest(model) -> str:
    digest = hashlib.sha256()
    for parameter in model.parameters():
        raw = parameter.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
        digest.update(bytes(raw.tolist()))
    return digest.hexdigest()


def initialize_model(init_seed: int):
    torch.manual_seed(init_seed)
    random.seed(init_seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
    )
    return build_model(config)


def gradient_snapshot(model, step: int):
    """Capture signal-path gradients before global clipping."""
    def norm(tensor):
        return float(torch.linalg.vector_norm(tensor.detach()).cpu().item())

    embedding_grad = model.token_embedding.weight.grad
    type_grad = model.context_type_embedding.weight.grad
    block = model.layers[0]
    return {
        "step": step,
        "content_embedding_rows_40_41": norm(embedding_grad[[40, 41]]),
        "target_embedding_rows_20_30": norm(embedding_grad[[20, 30]]),
        "context_type_row_0": norm(type_grad[0]),
        "attention_q": norm(block.attention.q_proj.weight.grad),
        "attention_k": norm(block.attention.k_proj.weight.grad),
        "attention_v": norm(block.attention.v_proj.weight.grad),
        "attention_o": norm(block.attention.o_proj.weight.grad),
        "ffn_gate": norm(block.feed_forward.gate_proj.weight.grad),
        "ffn_up": norm(block.feed_forward.up_proj.weight.grad),
        "ffn_down": norm(block.feed_forward.down_proj.weight.grad),
        "final_norm": norm(model.final_norm.weight.grad),
    }


def canonical_batch_indices(targets: torch.Tensor, order_name: str) -> torch.Tensor:
    class_a = torch.nonzero(targets == 20, as_tuple=False).flatten()
    class_b = torch.nonzero(targets == 30, as_tuple=False).flatten()
    if class_a.numel() != class_b.numel():
        raise ValueError("canonical batch ordering requires balanced classes")
    if order_name == "grouped":
        return torch.cat((class_a, class_b))
    if order_name in {"interleaved", "interleaved_reverse"}:
        first, second = (class_a, class_b) if order_name == "interleaved" else (class_b, class_a)
        return torch.stack((first, second), dim=1).flatten()
    if order_name.startswith("block_"):
        parts = order_name.split("_")
        block_size = int(parts[1])
        reverse = len(parts) == 3 and parts[2] == "reverse"
        if len(parts) not in (2, 3) or block_size < 1 or block_size > class_a.numel():
            raise ValueError(f"unsupported canonical batch order: {order_name}")
        first, second = (class_a, class_b) if not reverse else (class_b, class_a)
        pieces = []
        for offset in range(0, class_a.numel(), block_size):
            pieces.extend((
                first[offset:offset + block_size],
                second[offset:offset + block_size],
            ))
        return torch.cat(pieces)
    if order_name == "balanced_shuffle":
        generator = torch.Generator().manual_seed(314159)
        a_order = class_a[torch.randperm(class_a.numel(), generator=generator)]
        b_order = class_b[torch.randperm(class_b.numel(), generator=generator)]
        labels = torch.cat((torch.zeros_like(class_a), torch.ones_like(class_b)))
        pattern = torch.randperm(labels.numel(), generator=generator)
        positions = labels.index_select(0, pattern)
        a_cursor = b_cursor = 0
        ordered = []
        for label in positions.tolist():
            if label == 0:
                ordered.append(a_order[a_cursor])
                a_cursor += 1
            else:
                ordered.append(b_order[b_cursor])
                b_cursor += 1
        return torch.stack(ordered)
    raise ValueError(f"unsupported canonical batch order: {order_name}")


def run_cell(init_seed: int, data_seed: int, *, steps: int = STEPS, capture_trace: bool = True, canonicalize_batch: bool = False, canonical_batch_order: str = "grouped"):
    model = initialize_model(init_seed)
    initial_digest = parameter_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    generator = torch.Generator().manual_seed(data_seed + 1)
    trace = [] if capture_trace else None
    capture_signal_path = (init_seed == 1729 and data_seed == DATA_SEEDS[0]) or init_seed == 65537
    signal_gradients = [] if capture_trace and capture_signal_path else None
    first_batch_targets = None
    last_loss = None
    last_grad_norm = None

    for step in range(steps):
        x, y, tokens, types = make_batch(BATCH_SIZE, generator)
        if canonicalize_batch:
            # Every synthetic batch has the same 16:16 class composition. Compare
            # different deterministic row orders without changing the sample multiset.
            order = canonical_batch_indices(y[:, 2], canonical_batch_order)
            x, y, tokens, types = (value.index_select(0, order) for value in (x, y, tokens, types))
        if first_batch_targets is None:
            first_batch_targets = y[:, 2].tolist()
        labels = y.clone()
        labels[:, 0] = -100
        model.train()
        output = model(
            x, labels=labels,
            context_input_ids=tokens,
            context_type_ids=torch.zeros_like(types),
        )
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        if signal_gradients is not None and step + 1 in TRACE_STEPS:
            signal_gradients.append(gradient_snapshot(model, step + 1))
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(output["loss"].detach().cpu().item())
        last_grad_norm = float(grad_norm.detach().cpu().item())
        if trace is not None and step + 1 in TRACE_STEPS:
            trace.append(training_snapshot(model, step + 1, output["loss"], grad_norm))

    metrics = evaluate(model, "content_only", EVAL_SEED)
    return {
        "init_seed": init_seed,
        "data_seed": data_seed,
        "batch_order_normalized": canonicalize_batch,
        "canonical_batch_order": canonical_batch_order if canonicalize_batch else None,
        "initial_parameter_sha256": initial_digest,
        "first_batch_targets": first_batch_targets,
        "training_loss_last_batch": last_loss,
        "gradient_norm_last_batch": last_grad_norm,
        "evaluation": metrics,
        "training_trace": trace,
        "signal_path_gradient_trace": signal_gradients,
    }



def summarize_factorial_outcomes(rows, canonical_order_rows, *, threshold=0.95):
    """Separate initialization, data-order and canonical row-order effects."""
    if not rows:
        raise ValueError("factorial rows must not be empty")
    by_initialization = {}
    for init_seed in sorted({int(row["init_seed"]) for row in rows}):
        cells = [row for row in rows if int(row["init_seed"]) == init_seed]
        outcomes = {
            str(int(row["data_seed"])): bool(
                float(row["evaluation"]["accuracy"]) >= threshold
            )
            for row in cells
        }
        by_initialization[str(init_seed)] = {
            "data_order_passes": outcomes,
            "all_data_orders_pass": all(outcomes.values()),
            "all_data_orders_fail": not any(outcomes.values()),
        }

    data_order_effect = any(
        len(set(item["data_order_passes"].values())) > 1
        for item in by_initialization.values()
    )
    canonical_order_outcomes = {}
    for order_name, order_rows in canonical_order_rows.items():
        canonical_order_outcomes[order_name] = {
            (int(row["init_seed"]), int(row["data_seed"])): bool(
                float(row["evaluation"]["accuracy"]) >= threshold
            )
            for row in order_rows
        }
    canonical_order_effect = False
    canonical_cells = {
        cell
        for outcomes in canonical_order_outcomes.values()
        for cell in outcomes
    }
    for cell in canonical_cells:
        values = {
            outcomes[cell]
            for outcomes in canonical_order_outcomes.values()
            if cell in outcomes
        }
        if len(values) > 1:
            canonical_order_effect = True
            break

    stalled = [
        int(seed) for seed, outcome in by_initialization.items()
        if outcome["all_data_orders_fail"]
    ]
    robust = [
        int(seed) for seed, outcome in by_initialization.items()
        if outcome["all_data_orders_pass"]
    ]
    initialization_specific_stall = bool(stalled and robust)
    canonical_rescue = any(
        passed
        for outcomes in canonical_order_outcomes.values()
        for (init_seed, _data_seed), passed in outcomes.items()
        if init_seed in stalled
    ) if stalled else False
    return {
        "accuracy_threshold": threshold,
        "by_initialization": by_initialization,
        "initialization_stalled_seeds": stalled,
        "initialization_robust_seeds": robust,
        "initialization_specific_stall": initialization_specific_stall,
        "data_order_changes_outcome": data_order_effect,
        "canonical_batch_order_changes_outcome": canonical_order_effect,
        "canonical_batch_order_rescues_any_stalled_cell": canonical_rescue,
        "interpretation": (
            "Initialization-specific stall across tested data orders; "
            "canonical batch row-order permutations did not rescue it."
            if initialization_specific_stall and not data_order_effect
               and not canonical_order_effect and not canonical_rescue
            else "Mixed or inconclusive seed interaction; inspect per-cell outcomes."
        ),
        "scope": (
            "Descriptive evidence for this synthetic task and tested seeds only; "
            "not a universal initialization diagnosis or an NLP capability result."
        ),
    }

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False

    rows = [
        run_cell(init_seed, data_seed)
        for init_seed in INIT_SEEDS
        for data_seed in DATA_SEEDS
    ]
    # Control: hold initialization fixed and normalize each balanced batch's row
    # order. If these cells become identical, the original split is attributable
    # to order-sensitive floating-point reductions in this synthetic setup.
    canonical_order_rows = {
        order_name: [
            run_cell(65537, data_seed, capture_trace=(data_seed == DATA_SEEDS[0]),
                     canonicalize_batch=True, canonical_batch_order=order_name)
            for data_seed in DATA_SEEDS
        ]
        for order_name in (
            "grouped", "interleaved", "interleaved_reverse",
            "block_2", "block_2_reverse", "block_4", "block_4_reverse",
            "block_8", "block_8_reverse", "balanced_shuffle",
        )
    }
    canonicalized_rows = canonical_order_rows["grouped"]
    interleaved_rows = canonical_order_rows["interleaved"]

    grouped = {}
    for init_seed in INIT_SEEDS:
        cells = [row for row in rows if row["init_seed"] == init_seed]
        grouped[str(init_seed)] = {
            "initialization_sha256": cells[0]["initial_parameter_sha256"],
            "data_order_results": {
                str(row["data_seed"]): {
                    "clean_accuracy": row["evaluation"]["accuracy"],
                    "clean_loss": row["evaluation"]["loss"],
                    "last_training_loss": row["training_loss_last_batch"],
                }
                for row in cells
            },
        }

    result = {
        "schema_version": "adgi-context-seed-orthogonality-v1",
        "experiment": "content_only_initialization_vs_data_order_factorial",
        "purpose": (
            "Separate model initialization seed from minibatch-order seed to "
            "diagnose the previously failing content_only seed. Synthetic task only."
        ),
        "init_seeds": list(INIT_SEEDS),
        "data_order_seeds": list(DATA_SEEDS),
        "fixed_evaluation_seed": EVAL_SEED,
        "training_steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "per_cell": rows,
        "canonicalized_per_cell": canonicalized_rows,
        "interleaved_per_cell": interleaved_rows,
        "canonical_order_sweep": canonical_order_rows,
        "by_initialization": grouped,
        "factorial_outcome_summary": summarize_factorial_outcomes(rows, canonical_order_rows),
        "interpretation_limits": [
            "This is a synthetic optimization diagnostic, not an NLP capability benchmark.",
            "No model architecture, optimizer, learning rate, training step count, or acceptance gate is changed.",
            "The matrix distinguishes initialization and data-order sensitivity but does not prove a general cause beyond this task.",
            "Canonical batch-order comparisons keep the class multiset and initial parameters fixed; they do not isolate floating-point reduction order from every other row-order-sensitive effect.",
        ],
    }
    path = Path("artifacts/context_seed_orthogonality_diagnostic.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
