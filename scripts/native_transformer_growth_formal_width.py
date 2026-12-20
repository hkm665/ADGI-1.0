"""Formal-width short-sequence 48->49 ADGI Transformer growth check.

Uses the canonical 48-layer width/head/FFN architecture while shortening only
the active sequence and vocabulary for a bounded CPU structural experiment.
This is not a task-capability or long-context benchmark.
"""
from __future__ import annotations

import copy
import json
import platform
import resource
import time
from dataclasses import replace
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, TransformerBlock, build_model


def peak_rss_bytes() -> int:
    # Linux reports ru_maxrss in KiB; GitHub Actions runner is Linux.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value * 1024)


def main() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(20261221)
    config = NativeTransformerConfig.adgi_48l_profile(
        vocab_size=64,
        d_model=256,
        n_heads=8,
        n_kv_heads=4,
        d_ff=704,
        max_seq_len=4,
        max_position_embeddings=32,
        dropout=0.0,
        ffn_type="swiglu",
    )
    config.validate()

    started = time.perf_counter()
    parent = build_model(config).eval()
    tokens = torch.tensor([[1, 7, 11, 19], [1, 13, 23, 31]], dtype=torch.long)
    with torch.no_grad():
        parent_logits = parent(tokens)["logits"]

    child = copy.deepcopy(parent)
    child.config = replace(config, n_layers=49)
    block = TransformerBlock(child.config)
    torch.nn.init.zeros_(block.attention.o_proj.weight)
    torch.nn.init.zeros_(block.feed_forward.down_proj.weight)
    child.layers.insert(24, block)
    if child.config.n_layers != len(child.layers) or child.config.n_layers != 49:
        raise AssertionError("formal-width candidate must have exactly 49 configured and actual layers")

    child.eval()
    with torch.no_grad():
        grown_logits = child(tokens)["logits"]
    delta = grown_logits - parent_logits
    max_abs = float(delta.abs().max().item())
    relative = float((delta.norm() / parent_logits.norm().clamp_min(1e-12)).item())
    if not torch.equal(grown_logits, parent_logits):
        raise AssertionError(f"identity insertion changed logits: max_abs={max_abs}")

    # Stage A: train only the two zero-initialized residual output projections.
    for parameter in child.parameters():
        parameter.requires_grad_(False)
    block.attention.o_proj.weight.requires_grad_(True)
    block.feed_forward.down_proj.weight.requires_grad_(True)
    stage_a_parameters = [block.attention.o_proj.weight, block.feed_forward.down_proj.weight]
    optimizer = torch.optim.AdamW(stage_a_parameters, lr=1e-3, weight_decay=0.1)
    child.train()
    optimizer.zero_grad(set_to_none=True)
    stage_a_loss = child(tokens, labels=tokens)["loss"]
    stage_a_loss.backward()
    stage_a_grad_norms = {
        "attention_o": float(block.attention.o_proj.weight.grad.norm().item()),
        "ffn_down": float(block.feed_forward.down_proj.weight.grad.norm().item()),
    }
    upstream_names = (
        "attention.q_proj.weight", "attention.k_proj.weight", "attention.v_proj.weight",
        "feed_forward.gate_proj.weight", "feed_forward.up_proj.weight",
    )
    upstream = dict(block.named_parameters())
    if any(upstream[name].grad is not None for name in upstream_names):
        raise AssertionError("Stage A unexpectedly propagated gradients into frozen upstream projections")
    optimizer.step()
    output_norms = {
        "attention_o": float(block.attention.o_proj.weight.detach().norm().item()),
        "ffn_down": float(block.feed_forward.down_proj.weight.detach().norm().item()),
    }
    if not all(v > 0.0 for v in output_norms.values()):
        raise AssertionError("Stage A did not activate both output projections")

    # Stage B: only the new block is trainable; verify upstream paths activate.
    for parameter in block.parameters():
        parameter.requires_grad_(True)
    optimizer_b = torch.optim.AdamW(block.parameters(), lr=2e-4, weight_decay=0.01)
    optimizer_b.zero_grad(set_to_none=True)
    stage_b_loss = child(tokens, labels=tokens)["loss"]
    stage_b_loss.backward()
    stage_b_grad_norms = {name: float(upstream[name].grad.norm().item()) for name in upstream_names}
    if not all(v > 0.0 for v in stage_b_grad_norms.values()):
        raise AssertionError("Stage B failed to activate one or more upstream branches")

    payload = {
        "experiment": "formal-width ADGI 48-to-49 function-preserving insertion",
        "scope": "canonical 48-layer width and GQA/SwiGLU architecture; short sequence only",
        "config": config.to_dict(),
        "candidate_config_layers": child.config.n_layers,
        "candidate_actual_layers": len(child.layers),
        "insertion_position": 24,
        "seed": 20261221,
        "identity": {
            "bitwise_equal": torch.equal(grown_logits, parent_logits),
            "max_abs_logit_difference": max_abs,
            "relative_logit_difference": relative,
        },
        "stage_a": {
            "loss": float(stage_a_loss.item()),
            "output_projection_grad_norms": stage_a_grad_norms,
            "upstream_grad_is_none": True,
            "output_projection_norms_after_step": output_norms,
        },
        "stage_b": {
            "loss": float(stage_b_loss.item()),
            "upstream_grad_norms": stage_b_grad_norms,
        },
        "parameters": {
            "parent": sum(p.numel() for p in parent.parameters()),
            "candidate": sum(p.numel() for p in child.parameters()),
            "new_block": sum(p.numel() for p in block.parameters()),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": peak_rss_bytes(),
        },
        "decision_boundary": (
            "Structural function-preservation and staged-gradient evidence only. "
            "Short-sequence CPU run; not a capability, long-context, throughput, "
            "checkpoint-migration, or full-training validation."
        ),
    }
    output = Path("artifacts/native_transformer_growth_formal_width.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
