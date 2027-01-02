"""Synthetic diagnostic for recurrent context-memory retention.

This is NOT a language-model benchmark. It trains a bottleneck and a tiny
reader on key/value fact streams, then measures delayed retrieval. Results
must be labelled synthetic and must not be used as evidence of language
capability or real-world memory quality.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F

from adgi.experimental_context_bottleneck import LearnedContextBottleneck
from adgi.experimental_memory_serialization import (
    deserialize_quantized_memory,
    fake_quantize_memory_states,
    quantize_memory_states,
    serialize_quantized_memory,
)


@dataclass
class Result:
    mode: str
    seed: int
    steps: int
    updates: int
    slots: int
    train_loss: float
    heldout_mse: float
    heldout_value_cosine: float
    total_parameters: int
    active_parameters: int
    storage_format: str
    serialized_bytes_total: int
    storage_bytes_per_example: float
    fp32_bytes_per_example: int
    fp32_to_stored_ratio: float
    final_quantization_max_abs_error: float
    label: str = "synthetic_diagnostic_only"


class FactReader(nn.Module):
    def __init__(self, width: int, key_width: int, value_width: int):
        super().__init__()
        self.query = nn.Linear(key_width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, value_width)

    def forward(self, memory: torch.Tensor, query_key: torch.Tensor) -> torch.Tensor:
        q = self.query(query_key).unsqueeze(1)
        k = self.key(memory)
        weights = torch.softmax((q * k).sum(-1) / (memory.shape[-1] ** 0.5), dim=-1)
        read = torch.sum(memory * weights.unsqueeze(-1), dim=1)
        return self.value(read)


def make_batch(batch: int, updates: int, key_width: int, value_width: int,
               device: torch.device):
    keys = F.normalize(torch.randn(batch, updates, key_width, device=device), dim=-1)
    values = torch.randn(batch, updates, value_width, device=device)
    facts = torch.cat((keys, values), dim=-1)
    target_index = torch.randint(0, updates, (batch,), device=device)
    target_key = keys[torch.arange(batch, device=device), target_index]
    target_value = values[torch.arange(batch, device=device), target_index]
    return facts, target_key, target_value


def active_parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.grad is not None)


def run_mode(mode: str, seed: int, steps: int, updates: int, slots: int,
             batch_size: int, device: torch.device, storage_format: str) -> Result:
    random.seed(seed)
    torch.manual_seed(seed)
    key_width = value_width = 16
    width = key_width + value_width
    bottleneck = LearnedContextBottleneck(width, slots, n_heads=4).to(device)
    reader = FactReader(width, key_width, value_width).to(device)
    parameters = list(bottleneck.parameters()) + list(reader.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=2e-3)
    last_loss = float("nan")
    final_quantization_error = 0.0

    for _ in range(steps):
        facts, query, target = make_batch(batch_size, updates, key_width,
                                          value_width, device)
        memory = torch.zeros(batch_size, slots, width, device=device)
        for index in range(updates):
            memory = bottleneck.update_memory(
                memory, facts[:, index:index + 1], query_mode=mode
            )
            if storage_format == "int8":
                unquantized_memory = memory
                memory, quantized, scales = fake_quantize_memory_states(memory)
                reconstructed = quantized.to(torch.float32) * scales
                final_quantization_error = float(
                    (unquantized_memory.detach().to(torch.float32) - reconstructed).abs().max()
                )
        prediction = reader(memory, query)
        loss = F.mse_loss(prediction, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach())

    # Independent held-out episodes. No optimizer updates occur here.
    bottleneck.eval()
    reader.eval()
    with torch.no_grad():
        facts, query, target = make_batch(max(batch_size * 8, 256), updates,
                                          key_width, value_width, device)
        memory = torch.zeros(facts.shape[0], slots, width, device=device)
        for index in range(updates):
            memory = bottleneck.update_memory(
                memory, facts[:, index:index + 1], query_mode=mode
            )
            if storage_format == "int8":
                unquantized_memory = memory
                memory, quantized, scales = fake_quantize_memory_states(memory)
                final_quantization_error = float(
                    (unquantized_memory.to(torch.float32) - quantized.to(torch.float32) * scales).abs().max()
                )
        if storage_format == "int8":
            quantized, scales = quantize_memory_states(memory)
            blob = serialize_quantized_memory(quantized, scales)
            serialized_bytes = len(blob)
            memory, _, _ = deserialize_quantized_memory(
                blob, device=device, dtype=memory.dtype
            )
        else:
            serialized_bytes = memory.numel() * memory.element_size()
        prediction = reader(memory, query)
        mse = F.mse_loss(prediction, target).item()
        cosine = F.cosine_similarity(prediction, target, dim=-1).mean().item()

    total = sum(p.numel() for p in parameters)
    active = active_parameter_count(bottleneck) + active_parameter_count(reader)
    fp32_bytes = int(memory.shape[0] * slots * width * 4)
    bytes_per_example = serialized_bytes / memory.shape[0]
    ratio = fp32_bytes / serialized_bytes if serialized_bytes else float("inf")
    return Result(mode, seed, steps, updates, slots, last_loss, mse, cosine,
                  total, active, storage_format, serialized_bytes,
                  bytes_per_example, slots * width * 4, ratio,
                  final_quantization_error)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+",
                        choices=("static", "memory_conditioned", "memory_gated"),
                        default=("static", "memory_conditioned", "memory_gated"))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1729, 2718, 31415))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--storage-format", choices=("int8", "fp32"), default="int8",
                        help="Use recurrent int8 fake quantization or retain fp32 memory.")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional path for a machine-readable JSON result.")
    args = parser.parse_args()
    if args.steps <= 0 or args.updates <= 0 or args.slots <= 0 or args.batch_size <= 0:
        parser.error("steps, updates, slots, and batch-size must be positive")
    device = torch.device(args.device)
    results = [asdict(run_mode(mode, seed, args.steps, args.updates,
                               args.slots, args.batch_size, device,
                               args.storage_format))
               for seed in args.seeds for mode in args.modes]
    report = {"benchmark": "synthetic_key_value_retention",
              "warning": "synthetic diagnostic only; not language evidence",
              "storage_accounting": "int8 includes exact header, float32 per-slot scales, and int8 payload; fp32 counts tensor payload bytes only",
              "budget_comparison": "all update modes in a run share slots, width, and storage format",
              "results": results}
    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
