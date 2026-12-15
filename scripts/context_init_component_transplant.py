"""Component-wise initialization transplant diagnostic for the content-only failure.

This is a synthetic optimization diagnostic, not an NLP capability benchmark.
It does not change model code, optimizer settings, training steps, or acceptance gates.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_conditioning_experiment import (
    BATCH_SIZE, LEARNING_RATE, STEPS, evaluate, make_batch,
)

BAD_INIT = 65537
REFERENCE_INIT = 1729
# Match the exact failing cell from the five-seed factorial: init=65537, data=65537.
# Earlier DATA_SEED=1729 made the baseline pass and invalidated the transplant comparison.
DATA_SEED = BAD_INIT
EVAL_SEED = BAD_INIT + 99


def build(seed: int):
    torch.manual_seed(seed)
    config = NativeTransformerConfig(
        vocab_size=64, d_model=32, n_layers=1, n_heads=4,
        n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0,
    )
    return build_model(config)


def digest(model) -> str:
    h = hashlib.sha256()
    for parameter in model.parameters():
        raw = parameter.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
        h.update(bytes(raw.tolist()))
    return h.hexdigest()


def transplant(model, donor, intervention: str) -> None:
    """Copy only the named parameter family from the good reference init."""
    with torch.no_grad():
        if intervention in ("content_rows", "content_and_target_rows"):
            row_ids = torch.tensor([40, 41], dtype=torch.long, device=model.token_embedding.weight.device)
            model.token_embedding.weight.index_copy_(
                0, row_ids, donor.token_embedding.weight.index_select(0, row_ids)
            )
        if intervention in ("target_rows", "content_and_target_rows"):
            row_ids = torch.tensor([20, 30], dtype=torch.long, device=model.token_embedding.weight.device)
            model.token_embedding.weight.index_copy_(
                0, row_ids, donor.token_embedding.weight.index_select(0, row_ids)
            )
        if intervention == "context_type_row0":
            model.context_type_embedding.weight[0].copy_(
                donor.context_type_embedding.weight[0]
            )
        if intervention == "attention":
            model.layers[0].attention.load_state_dict(
                donor.layers[0].attention.state_dict()
            )
        if intervention == "feed_forward":
            model.layers[0].feed_forward.load_state_dict(
                donor.layers[0].feed_forward.state_dict()
            )
        if intervention == "norms":
            model.layers[0].attn_norm.load_state_dict(
                donor.layers[0].attn_norm.state_dict()
            )
            model.layers[0].ffn_norm.load_state_dict(
                donor.layers[0].ffn_norm.state_dict()
            )
            model.final_norm.load_state_dict(donor.final_norm.state_dict())
        if intervention == "non_embedding_stack":
            model.layers.load_state_dict(donor.layers.state_dict())
            model.final_norm.load_state_dict(donor.final_norm.state_dict())
        if intervention == "full_reference":
            model.load_state_dict(donor.state_dict())
    if model.lm_head.weight.data_ptr() != model.token_embedding.weight.data_ptr():
        raise AssertionError("tied input/output embedding alias was broken")


def run_training(model, data_seed: int = DATA_SEED):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    generator = torch.Generator().manual_seed(data_seed + 1)
    last_loss = None
    for _ in range(STEPS):
        x, y, tokens, types = make_batch(BATCH_SIZE, generator)
        labels = y.clone()
        labels[:, 0] = -100
        model.train()
        output = model(
            x, labels=labels, context_input_ids=tokens,
            context_type_ids=torch.zeros_like(types),
        )
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(output["loss"].detach().cpu().item())
    metrics = evaluate(model, "content_only", EVAL_SEED)
    return {
        "clean_accuracy": metrics["accuracy"],
        "clean_loss": metrics["loss"],
        "last_training_loss": last_loss,
    }


def parameter_family_stats(model):
    weight = model.token_embedding.weight.detach()
    content = weight[[40, 41]].float()
    target = weight[[20, 30]].float()
    cosine = torch.nn.functional.cosine_similarity(
        content[:, None, :], target[None, :, :], dim=-1
    )
    return {
        "content_row_norms": torch.linalg.vector_norm(content, dim=-1).cpu().tolist(),
        "target_row_norms": torch.linalg.vector_norm(target, dim=-1).cpu().tolist(),
        "content_target_cosine": cosine.cpu().tolist(),
        "context_type_row0_norm": float(torch.linalg.vector_norm(
            model.context_type_embedding.weight[0].detach().float()
        ).cpu().item()),
    }


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False

    reference = build(REFERENCE_INIT)
    interventions = (
        "baseline", "content_rows", "target_rows", "content_and_target_rows",
        "context_type_row0", "attention", "feed_forward", "norms",
        "non_embedding_stack", "full_reference",
    )
    rows = []
    for name in interventions:
        model = build(BAD_INIT)
        if name != "baseline":
            transplant(model, reference, name)
        rows.append({
            "intervention": name,
            "initial_parameter_sha256": digest(model),
            "initial_parameter_families": parameter_family_stats(model),
            "evaluation": run_training(model),
        })

    result = {
        "schema_version": "adgi-context-init-component-transplant-v1",
        "experiment": "content_only_componentwise_initialization_transplant",
        "bad_initialization_seed": BAD_INIT,
        "reference_initialization_seed": REFERENCE_INIT,
        "fixed_data_order_seed": DATA_SEED,
        "training_generator_seed": DATA_SEED + 1,
        "fixed_evaluation_seed": EVAL_SEED,
        "comparison_contract": {
            "matches_failed_factorial_cell": DATA_SEED == BAD_INIT,
            "bad_initialization_seed": BAD_INIT,
            "reference_initialization_seed": REFERENCE_INIT,
            "data_order_seed": DATA_SEED,
            "evaluation_seed": EVAL_SEED,
        },
        "training_steps": STEPS,
        "learning_rate": LEARNING_RATE,
        "interventions": rows,
        "interpretation_limits": [
            "Synthetic task only; not an NLP capability benchmark.",
            "A successful transplant identifies a sufficient parameter-family intervention in this setup, not a universal root cause.",
            "A failed single-family transplant does not rule out interactions among parameter families.",
            "No acceptance thresholds or production model behavior are changed.",
        ],
    }
    path = Path("artifacts/context_init_component_transplant.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
