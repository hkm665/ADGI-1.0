"""Factorized typed-context readout diagnostic.

This is an isolated mechanism probe, not a replacement for the PR #184 baseline.
It tests whether explicit output-slot queries can learn to copy shared value IDs
from records selected by type, while preserving one-call two-token generation.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (1729, 2718, 31415, 42424, 65537)
PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))
HELDOUT = tuple(PAIRS[i % 4] for i in range(len(SEEDS)))
VALUE_IDS = (40, 41)
OUTPUT_IDS = (20, 21)
TYPE_TASK, TYPE_EVIDENCE = 1, 2
MIN_ACCURACY = 0.95
STEPS = 1200


def encode_records(content: int, channel: int, permutation: int):
    records = [(VALUE_IDS[content], TYPE_TASK), (VALUE_IDS[channel], TYPE_EVIDENCE)]
    if permutation not in (0, 1):
        raise ValueError("permutation must be 0 or 1")
    if permutation:
        records.reverse()
    return records


def decode_records(records):
    if len(records) != 2:
        raise ValueError("exactly two records required")
    result = {}
    for value_id, type_id in records:
        if value_id not in VALUE_IDS:
            raise ValueError("unknown value ID")
        field = "content" if type_id == TYPE_TASK else "channel" if type_id == TYPE_EVIDENCE else None
        if field is None or field in result:
            raise ValueError("unknown or duplicate record type")
        result[field] = VALUE_IDS.index(value_id)
    if set(result) != {"content", "channel"}:
        raise ValueError("one record of each type required")
    return result["content"], result["channel"]


def copy_oracle(records):
    """Strictly decode only the encoded (value,type) records."""
    content, channel = decode_records(records)
    return [OUTPUT_IDS[content], OUTPUT_IDS[channel]]


@dataclass(frozen=True)
class ReadoutConfig:
    d_model: int = 32
    n_heads: int = 4
    dropout: float = 0.0

    def validate(self):
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads:
            raise ValueError("d_model must be positive and divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1)")


class FactorizedTypedReadout(nn.Module):
    """Two role queries cross-attend to shared-value, typed records.

    Both output positions share one binary output head. The second query also
    receives the first generated value embedding, so inference is autoregressive.
    """

    def __init__(self, config: ReadoutConfig = ReadoutConfig()):
        super().__init__()
        config.validate()
        self.config = config
        self.value_embedding = nn.Embedding(2, config.d_model)
        self.type_embedding = nn.Embedding(2, config.d_model)
        self.role_embedding = nn.Embedding(2, config.d_model)
        self.query = nn.Parameter(torch.empty(2, config.d_model))
        self.attention = nn.MultiheadAttention(
            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(config.d_model, 2, bias=False)
        nn.init.normal_(self.query, std=0.02)

    def encode(self, records: torch.Tensor):
        if records.ndim != 3 or records.shape[1:] != (2, 2):
            raise ValueError("records must have shape [batch, 2, (value_bit,type_bit)]")
        values = records[:, :, 0]
        types = records[:, :, 1]
        if torch.any((values < 0) | (values > 1)) or torch.any((types < 0) | (types > 1)):
            raise ValueError("record bits must be binary")
        return self.value_embedding(values) + self.type_embedding(types)

    def step_logits(self, memory: torch.Tensor, role: int, previous: torch.Tensor | None = None):
        batch = memory.shape[0]
        q = self.query[role].view(1, 1, -1).expand(batch, 1, -1)
        q = q + self.role_embedding.weight[role].view(1, 1, -1)
        if previous is not None:
            q = q + self.value_embedding(previous).unsqueeze(1)
        attended, _ = self.attention(q, memory, memory, need_weights=False)
        return self.output(self.norm(q + attended)).squeeze(1)

    def forward(self, records: torch.Tensor, targets: torch.Tensor | None = None):
        memory = self.encode(records)
        first = self.step_logits(memory, 0)
        if targets is None:
            first_bit = first.argmax(dim=-1)
        else:
            first_bit = targets[:, 0]
        second = self.step_logits(memory, 1, first_bit)
        logits = torch.stack((first, second), dim=1)
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, 2), targets.reshape(-1)
        )
        return {"logits": logits, "loss": loss}

    @torch.no_grad()
    def generate(self, records: torch.Tensor):
        """One API call returns both fields; second step consumes first prediction."""
        memory = self.encode(records)
        first = self.step_logits(memory, 0).argmax(dim=-1)
        second = self.step_logits(memory, 1, first).argmax(dim=-1)
        return torch.stack((first, second), dim=1)


def make_records(pairs, permutations):
    rows = []
    for (content, channel), permutation in zip(pairs, permutations):
        rows.append([
            [VALUE_IDS.index(value), 0 if type_id == TYPE_TASK else 1]
            for value, type_id in encode_records(content, channel, permutation)
        ])
    return torch.tensor(rows, dtype=torch.long)


def train_seed(seed: int, heldout, steps: int = STEPS):
    torch.manual_seed(seed)
    random.seed(seed)
    model = FactorizedTypedReadout()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
    train_pairs = [pair for pair in PAIRS if pair != heldout]
    rng = torch.Generator().manual_seed(seed + 11)
    model.train()
    for _ in range(steps):
        pairs, perms = [], []
        for pair in train_pairs:
            pairs.extend([pair] * 10)
            perms.extend([0] * 5 + [1] * 5)
        order = torch.randperm(len(pairs), generator=rng).tolist()
        pairs = [pairs[i] for i in order]
        perms = [perms[i] for i in order]
        records = make_records(pairs, perms)
        targets = torch.tensor(pairs, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = model(records, targets)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def evaluate_seed(model, pair):
    rows = []
    for permutation in (0, 1):
        records = make_records([pair], [permutation])
        predicted = model.generate(records)[0].tolist()
        expected = list(pair)
        rows.append({
            "permutation": permutation,
            "predicted_bits": predicted,
            "expected_bits": expected,
            "content_correct": predicted[0] == expected[0],
            "channel_correct": predicted[1] == expected[1],
            "joint_correct": predicted == expected,
        })
    return rows


def run_experiment(steps: int = STEPS):
    results = []
    for seed, heldout in zip(SEEDS, HELDOUT):
        model = train_seed(seed, heldout, steps)
        rows = evaluate_seed(model, heldout)
        results.append({
            "seed": seed,
            "heldout": list(heldout),
            "heldout_permutations": rows,
            "heldout_joint_accuracy": sum(r["joint_correct"] for r in rows) / 2,
        })
    return {
        "experiment": "factorized_typed_context_readout_diagnostic",
        "scope": "synthetic mechanism diagnostic; not natural-language generalization",
        "steps": steps,
        "seeds": list(SEEDS),
        "heldout_schedule": [list(x) for x in HELDOUT],
        "copy_oracle": {
            "all_pairs_both_permutations_pass": all(
                copy_oracle(encode_records(*pair, permutation)) == [OUTPUT_IDS[pair[0]], OUTPUT_IDS[pair[1]]]
                for pair in PAIRS for permutation in (0, 1)
            )
        },
        "results": results,
        "mean_heldout_joint_accuracy": sum(x["heldout_joint_accuracy"] for x in results) / len(results),
        "min_accuracy_gate": MIN_ACCURACY,
        "accepted": all(x["heldout_joint_accuracy"] >= MIN_ACCURACY for x in results),
    }


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2, sort_keys=True))
