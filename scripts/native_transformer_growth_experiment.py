"""Reproducible 48->49 ADGI Transformer function-preservation experiment.

This is an isolated research candidate. It does not alter the canonical model.
"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path

import torch

from adgi.native_transformer import (
    NativeTransformerConfig,
    TransformerBlock,
    build_model,
)


def make_config(layers: int = 48) -> NativeTransformerConfig:
    config = NativeTransformerConfig(
        vocab_size=64,
        d_model=32,
        n_layers=layers,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=16,
        max_position_embeddings=32,
        dropout=0.0,
        tie_embeddings=True,
    )
    config.validate()
    return config


def insert_identity_block(parent, position: int):
    child = copy.deepcopy(parent)
    child.config = replace(parent.config, n_layers=len(parent.layers) + 1)
    block = TransformerBlock(child.config)
    torch.nn.init.zeros_(block.attention.o_proj.weight)
    torch.nn.init.zeros_(block.feed_forward.down_proj.weight)
    child.layers.insert(position, block)
    if child.config.n_layers != len(child.layers):
        raise AssertionError("candidate config depth must match actual layer count")
    return child, block


def run_seed(seed: int) -> dict:
    torch.manual_seed(seed)
    config = make_config(48)
    parent = build_model(config).eval()
    tokens = torch.randint(4, config.vocab_size, (2, 9))

    with torch.no_grad():
        reference = parent(tokens)["logits"]

    identity = {}
    for position in (0, 24, 48):
        child, _ = insert_identity_block(parent, position)
        child.eval()
        with torch.no_grad():
            candidate = child(tokens)["logits"]
        difference = candidate - reference
        identity[str(position)] = {
            "max_abs_logit_difference": float(difference.abs().max().item()),
            "relative_logit_difference": float(
                (difference.norm() / reference.norm().clamp_min(1e-12)).item()
            ),
        }

    # Stage A: only residual output projections are trainable. All parent
    # parameters and new-block upstream projections are frozen.
    child, block = insert_identity_block(parent, 24)
    for parameter in child.parameters():
        parameter.requires_grad_(False)
    block.attention.o_proj.weight.requires_grad_(True)
    block.feed_forward.down_proj.weight.requires_grad_(True)
    stage_a_parameters = [
        block.attention.o_proj.weight,
        block.feed_forward.down_proj.weight,
    ]
    optimizer_a = torch.optim.AdamW(
        stage_a_parameters, lr=1e-3, weight_decay=0.1
    )
    child.train()
    optimizer_a.zero_grad(set_to_none=True)
    stage_a_loss = child(tokens, labels=tokens)["loss"]
    stage_a_loss.backward()

    upstream_names = (
        "attention.q_proj.weight",
        "attention.k_proj.weight",
        "attention.v_proj.weight",
        "feed_forward.gate_proj.weight",
        "feed_forward.up_proj.weight",
    )
    upstream_before = {
        name: dict(block.named_parameters())[name].detach().clone()
        for name in upstream_names
    }
    upstream_grad_none = all(
        dict(block.named_parameters())[name].grad is None
        for name in upstream_names
    )
    stage_a_output_grad_norms = {
        "attention_o": float(block.attention.o_proj.weight.grad.norm().item()),
        "ffn_down": float(block.feed_forward.down_proj.weight.grad.norm().item()),
    }
    optimizer_a.step()
    output_projection_norms_after_stage_a = {
        "attention_o": float(block.attention.o_proj.weight.detach().norm().item()),
        "ffn_down": float(block.feed_forward.down_proj.weight.detach().norm().item()),
    }
    if not all(value > 0.0 for value in output_projection_norms_after_stage_a.values()):
        raise AssertionError("Stage A must move both residual output projections away from zero")
    upstream_unchanged_after_stage_a = all(
        torch.equal(upstream_before[name], dict(block.named_parameters())[name].detach())
        for name in upstream_names
    )

    # Stage B: activate upstream projections only after output projections
    # have moved away from zero, then verify gradient reaches all branches.
    for parameter in block.parameters():
        parameter.requires_grad_(True)
    optimizer_b = torch.optim.AdamW(
        block.parameters(), lr=2e-4, weight_decay=0.01
    )
    optimizer_b.zero_grad(set_to_none=True)
    stage_b_loss = child(tokens, labels=tokens)["loss"]
    stage_b_loss.backward()
    stage_b_upstream_grad_norms = {
        name: float(dict(block.named_parameters())[name].grad.norm().item())
        for name in upstream_names
    }

    return {
        "seed": seed,
        "identity_by_insertion_position": identity,
        "stage_a": {
            "loss": float(stage_a_loss.item()),
            "output_projection_grad_norms": stage_a_output_grad_norms,
            "upstream_grad_is_none": upstream_grad_none,
            "upstream_parameters_unchanged_after_adamw_step": upstream_unchanged_after_stage_a,
            "output_projection_norms_after_stage_a": output_projection_norms_after_stage_a,
        },
        "stage_b": {
            "loss": float(stage_b_loss.item()),
            "upstream_grad_norms": stage_b_upstream_grad_norms,
        },
        "total_parameter_count_parent": sum(p.numel() for p in parent.parameters()),
        "total_parameter_count_candidate": sum(p.numel() for p in child.parameters()),
        "trainable_parameter_count_candidate_after_stage_b": sum(p.numel() for p in child.parameters() if p.requires_grad),
        "candidate_config_layers": child.config.n_layers,
        "candidate_actual_layers": len(child.layers),
    }


def run_adamw_decay_control() -> dict:
    torch.manual_seed(9001)
    config = make_config(2)
    model = build_model(config)
    block = TransformerBlock(config)
    torch.nn.init.zeros_(block.attention.o_proj.weight)
    torch.nn.init.zeros_(block.feed_forward.down_proj.weight)
    model.layers.insert(1, block)
    tokens = torch.randint(4, config.vocab_size, (2, 9))
    parameter = block.attention.q_proj.weight
    before = parameter.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    optimizer.zero_grad(set_to_none=False)
    model(tokens, labels=tokens)["loss"].backward()
    grad_norm = float(parameter.grad.norm().item())
    optimizer.step()
    return {
        "upstream_gradient_norm": grad_norm,
        "upstream_parameter_delta_from_adamw_decay": float(
            (parameter.detach() - before).norm().item()
        ),
        "demonstrates_zero_grad_is_not_grad_none": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/native_transformer_growth_experiment.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    seeds = (11, 22, 33)
    payload = {
        "experiment": "ADGI 48-to-49 function-preserving insertion",
        "scope": "48-layer architecture, d_model=32, d_ff=64, GQA, SwiGLU, dropout=0",
        "seeds": [run_seed(seed) for seed in seeds],
        "adamw_zero_gradient_decay_control": run_adamw_decay_control(),
        "decision_boundary": (
            "Numerical initialization and staged-gradient evidence only; "
            "not evidence of improved task capability or full checkpoint migration."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
