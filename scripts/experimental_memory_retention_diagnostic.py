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
from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F

from adgi.experimental_context_bottleneck import LearnedContextBottleneck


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
             batch_size: int, device: torch.device) -> Result:
    random.seed(seed)
    torch.manual_seed(seed)
    key_width = value_width = 16
    width = key_width + value_width
    bottleneck = LearnedContextBottleneck(width, slots, n_heads=4).to(device)
    reader = FactReader(width, key_width, value_width).to(device)
    parameters = list(bottleneck.parameters()) + list(reader.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=2e-3)
    last_loss = float("nan")

    for _ in range(steps):
        facts, query, target = make_batch(batch_size, updates, key_width,
                                          value_width, device)
        memory = torch.zeros(batch_size, slots, width, device=device)
        for index in range(updates):
            memory = bottleneck.update_memory(
                memory, facts[:, index:index + 1], query_mode=mode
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
        prediction = reader(memory, query)
        mse = F.mse_loss(prediction, target).item()
        cosine = F.cosine_similarity(prediction, target, dim=-1).mean().item()

    total = sum(p.numel() for p in parameters)
    active = active_parameter_count(bottleneck) + active_parameter_count(reader)
    return Result(mode, seed, steps, updates, slots, last_loss, mse, cosine,
                  total, active)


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
    args = parser.parse_args()
    if args.steps <= 0 or args.updates <= 0 or args.slots <= 0 or args.batch_size <= 0:
        parser.error("steps, updates, slots, and batch-size must be positive")
    device = torch.device(args.device)
    results = [asdict(run_mode(mode, seed, args.steps, args.updates,
                               args.slots, args.batch_size, device))
               for seed in args.seeds for mode in args.modes]
    print(json.dumps({"benchmark": "synthetic_key_value_retention",
                      "warning": "synthetic diagnostic only; not language evidence",
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
