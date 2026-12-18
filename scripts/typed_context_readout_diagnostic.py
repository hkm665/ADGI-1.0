"""Four-value factorized typed-context readout diagnostic.

Independent synthetic mechanism probe aligned to PR #184's 4x4 perfect-matching
held-out protocol. The copy oracle consumes encoded (value,type) records only.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

FACTOR_VALUES = (0, 1, 2, 3)
COMBINATIONS = tuple((c, h) for c in FACTOR_VALUES for h in FACTOR_VALUES)
HELDOUT_BY_SEED = (
    ((0, 0), (1, 1), (2, 2), (3, 3)),
    ((0, 1), (1, 2), (2, 3), (3, 0)),
    ((0, 2), (1, 3), (2, 0), (3, 1)),
    ((0, 3), (1, 0), (2, 1), (3, 2)),
    ((0, 0), (1, 2), (2, 3), (3, 1)),
)
SEEDS = (1729, 2718, 31415, 42424, 65537)
VALUE_IDS = (40, 41, 42, 43)
OUTPUT_IDS = (20, 21, 22, 23)
TYPE_TASK, TYPE_EVIDENCE = 1, 2
MIN_ACCURACY = 0.95
STEPS = 1200
REPEATS_PER_PAIR = 10


def encode_records(content: int, channel: int, permutation: int):
    if content not in FACTOR_VALUES or channel not in FACTOR_VALUES:
        raise ValueError("factor value outside four-value inventory")
    if permutation not in (0, 1):
        raise ValueError("permutation must be 0 or 1")
    records = [(VALUE_IDS[content], TYPE_TASK), (VALUE_IDS[channel], TYPE_EVIDENCE)]
    return list(reversed(records)) if permutation else records


def decode_records(records):
    """Decode field identity from each intact type-tagged value record."""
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
    """Strict oracle: no gold pair/field variables enter this function."""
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
    """Two role queries cross-attend to shared-value, typed records."""

    def __init__(self, config: ReadoutConfig = ReadoutConfig()):
        super().__init__()
        config.validate()
        self.value_embedding = nn.Embedding(len(FACTOR_VALUES), config.d_model)
        self.type_embedding = nn.Embedding(2, config.d_model)
        self.role_embedding = nn.Embedding(2, config.d_model)
        self.query = nn.Parameter(torch.empty(2, config.d_model))
        self.attention = nn.MultiheadAttention(
            config.d_model, config.n_heads, dropout=config.dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.output = nn.Linear(config.d_model, len(FACTOR_VALUES), bias=False)
        nn.init.normal_(self.query, std=0.02)

    def encode(self, records: torch.Tensor):
        if records.ndim != 3 or records.shape[1:] != (2, 2):
            raise ValueError("records must have shape [batch, 2, (value_index,type_index)]")
        values, types = records[:, :, 0], records[:, :, 1]
        if torch.any((values < 0) | (values >= len(FACTOR_VALUES))):
            raise ValueError("value indices outside four-value inventory")
        if torch.any((types < 0) | (types >= 2)):
            raise ValueError("type indices must be 0 or 1")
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
        first_value = first.argmax(dim=-1) if targets is None else targets[:, 0]
        second = self.step_logits(memory, 1, first_value)
        logits = torch.stack((first, second), dim=1)
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, len(FACTOR_VALUES)), targets.reshape(-1)
        )
        return {"logits": logits, "loss": loss}

    @torch.no_grad()
    def generate(self, records: torch.Tensor):
        memory = self.encode(records)
        first = self.step_logits(memory, 0).argmax(dim=-1)
        second = self.step_logits(memory, 1, first).argmax(dim=-1)
        return torch.stack((first, second), dim=1)


def make_records(pairs, permutations):
    rows = []
    for pair, permutation in zip(pairs, permutations):
        rows.append([
            [VALUE_IDS.index(value_id), 0 if type_id == TYPE_TASK else 1]
            for value_id, type_id in encode_records(*pair, permutation)
        ])
    return torch.tensor(rows, dtype=torch.long)


def split_for_seed(heldout):
    heldout = tuple(tuple(p) for p in heldout)
    if len(heldout) != 4 or len(set(heldout)) != 4:
        raise ValueError("heldout must contain four distinct pairs")
    if {p[0] for p in heldout} != set(FACTOR_VALUES) or {p[1] for p in heldout} != set(FACTOR_VALUES):
        raise ValueError("heldout must be a perfect matching")
    if any(p not in COMBINATIONS for p in heldout):
        raise ValueError("unknown heldout pair")
    train = tuple(p for p in COMBINATIONS if p not in set(heldout))
    for value in FACTOR_VALUES:
        if len({h for c, h in train if c == value}) != 3:
            raise AssertionError("content factor does not retain three distinct partners")
        if len({c for c, h in train if h == value}) != 3:
            raise AssertionError("channel factor does not retain three distinct partners")
    return train, heldout


def train_seed(seed: int, heldout, steps: int = STEPS):
    if steps <= 0:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    random.seed(seed)
    model = FactorizedTypedReadout()
    initial = {id(parameter): parameter.detach().clone() for parameter in model.parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.0)
    train_pairs, _ = split_for_seed(heldout)
    pairs, permutations = [], []
    for pair in train_pairs:
        pairs.extend([pair] * REPEATS_PER_PAIR)
        permutations.extend([0] * (REPEATS_PER_PAIR // 2))
        permutations.extend([1] * (REPEATS_PER_PAIR // 2))
    rng = torch.Generator().manual_seed(seed + 11)
    model.train()
    for _ in range(steps):
        order = torch.randperm(len(pairs), generator=rng).tolist()
        batch_pairs = [pairs[i] for i in order]
        batch_perms = [permutations[i] for i in order]
        records = make_records(batch_pairs, batch_perms)
        targets = torch.tensor(batch_pairs, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = model(records, targets)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    def row_evidence(parameter):
        grad = parameter.grad
        return {
            "gradient_nonzero": [
                grad is not None and torch.count_nonzero(grad[row]).item() > 0
                for row in range(parameter.shape[0])
            ],
            "parameter_changed": [
                not torch.equal(initial[id(parameter)][row], parameter.detach()[row])
                for row in range(parameter.shape[0])
            ],
        }

    row_diagnostics = {
        "value_embedding": row_evidence(model.value_embedding.weight),
        "type_embedding": row_evidence(model.type_embedding.weight),
        "role_embedding": row_evidence(model.role_embedding.weight),
        "output_role_queries": row_evidence(model.query),
        "shared_output_head": row_evidence(model.output.weight),
    }
    attention_gradient = {
        name: parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0
        for name, parameter in model.attention.named_parameters()
    }
    attention_changed = {
        name: not torch.equal(initial[id(parameter)], parameter.detach())
        for name, parameter in model.attention.named_parameters()
    }
    required_rows_pass = all(
        all(evidence["gradient_nonzero"]) and all(evidence["parameter_changed"])
        for evidence in row_diagnostics.values()
    )
    attention_pass = all(attention_gradient.values()) and all(attention_changed.values())
    diagnostics = {
        "optimizer_steps": steps,
        "training_pairs": len(train_pairs),
        "training_examples_per_step": len(pairs),
        "row_level_gradient_and_update_evidence": row_diagnostics,
        "attention_gradient_by_parameter": attention_gradient,
        "attention_parameter_change_by_parameter": attention_changed,
        "all_value_type_role_query_and_output_rows_receive_gradients_and_update": required_rows_pass,
        "all_attention_parameters_receive_gradients_and_update": attention_pass,
    }
    model.eval()
    return model, diagnostics


@torch.no_grad()
def evaluate_pairs(model, pairs):
    rows = []
    for pair in pairs:
        for permutation in (0, 1):
            records = make_records([pair], [permutation])
            memory = model.encode(records)
            first_logits = model.step_logits(memory, 0)
            first_predicted = first_logits.argmax(dim=-1)
            second_autoregressive_logits = model.step_logits(memory, 1, first_predicted)
            gold_first = torch.tensor([pair[0]], dtype=torch.long)
            second_gold_first_logits = model.step_logits(memory, 1, gold_first)
            predicted = model.generate(records)[0].tolist()
            rows.append({
                "pair": list(pair),
                "permutation": permutation,
                "predicted_class_indices": predicted,
                "expected_class_indices": list(pair),
                "predicted_token_ids": [OUTPUT_IDS[index] for index in predicted],
                "expected_token_ids": [OUTPUT_IDS[index] for index in pair],
                "content_correct": predicted[0] == pair[0],
                "channel_correct": predicted[1] == pair[1],
                "joint_correct": predicted == list(pair),
                "second_correct_given_gold_first": second_gold_first_logits.argmax(dim=-1).item() == pair[1],
                "second_correct_given_predicted_first": second_autoregressive_logits.argmax(dim=-1).item() == pair[1],
            })
    return rows


def parameter_counts(model):
    modules = {
        "value_embedding": model.value_embedding,
        "type_embedding": model.type_embedding,
        "role_embedding": model.role_embedding,
        "typed_cross_attention": model.attention,
        "layer_norm": model.norm,
        "shared_output_head": model.output,
    }
    counts = {
        name: sum(parameter.numel() for parameter in module.parameters())
        for name, module in modules.items()
    }
    counts["output_role_queries"] = model.query.numel()
    counts["total"] = sum(parameter.numel() for parameter in model.parameters())
    return counts


def runtime_metadata():
    event_payload = {}
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if event_path and Path(event_path).is_file():
        try:
            event_payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            event_payload = {}
    pull_request = event_payload.get("pull_request", {})
    return {
        "python_version": sys.version,
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_event_pull_request_head_sha": pull_request.get("head", {}).get("sha"),
        "github_event_pull_request_base_sha": pull_request.get("base", {}).get("sha"),
        "github_event_pull_request_number": pull_request.get("number"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "github_ref": os.environ.get("GITHUB_REF"),
    }


def run_experiment(steps: int = STEPS):
    results = []
    for seed, heldout in zip(SEEDS, HELDOUT_BY_SEED):
        train_pairs, heldout_pairs = split_for_seed(heldout)
        model, training_diagnostics = train_seed(seed, heldout, steps)
        seen_rows = evaluate_pairs(model, train_pairs)
        heldout_rows = evaluate_pairs(model, heldout_pairs)
        results.append({
            "seed": seed,
            "heldout_pairs": [list(p) for p in heldout_pairs],
            "training_diagnostics": training_diagnostics,
            "seen": {
                "examples": len(seen_rows),
                "content_accuracy": sum(r["content_correct"] for r in seen_rows) / len(seen_rows),
                "channel_accuracy": sum(r["channel_correct"] for r in seen_rows) / len(seen_rows),
                "joint_accuracy": sum(r["joint_correct"] for r in seen_rows) / len(seen_rows),
                "second_given_gold_first_accuracy": sum(r["second_correct_given_gold_first"] for r in seen_rows) / len(seen_rows),
                "second_given_predicted_first_accuracy": sum(r["second_correct_given_predicted_first"] for r in seen_rows) / len(seen_rows),
                "predictions": seen_rows,
            },
            "heldout": {
                "examples": len(heldout_rows),
                "content_accuracy": sum(r["content_correct"] for r in heldout_rows) / len(heldout_rows),
                "channel_accuracy": sum(r["channel_correct"] for r in heldout_rows) / len(heldout_rows),
                "joint_accuracy": sum(r["joint_correct"] for r in heldout_rows) / len(heldout_rows),
                "second_given_gold_first_accuracy": sum(r["second_correct_given_gold_first"] for r in heldout_rows) / len(heldout_rows),
                "second_given_predicted_first_accuracy": sum(r["second_correct_given_predicted_first"] for r in heldout_rows) / len(heldout_rows),
                "predictions": heldout_rows,
            },
        })
    oracle_rows = [
        {"pair": list(pair), "permutation": permutation,
         "predicted_token_ids": copy_oracle(encode_records(*pair, permutation)),
         "expected_token_ids": [OUTPUT_IDS[pair[0]], OUTPUT_IDS[pair[1]]]}
        for pair in COMBINATIONS for permutation in (0, 1)
    ]
    oracle_pass = all(r["predicted_token_ids"] == r["expected_token_ids"] for r in oracle_rows)
    seen_pass = all(row["seen"]["joint_accuracy"] >= MIN_ACCURACY for row in results)
    heldout_pass = all(row["heldout"]["joint_accuracy"] >= MIN_ACCURACY for row in results)
    training_contract_pass = all(
        row["training_diagnostics"]["all_value_type_role_query_and_output_rows_receive_gradients_and_update"]
        and row["training_diagnostics"]["all_attention_parameters_receive_gradients_and_update"]
        for row in results
    )
    matching_schedule_unique = len({frozenset(matching) for matching in HELDOUT_BY_SEED}) == len(HELDOUT_BY_SEED)
    accepted = oracle_pass and matching_schedule_unique and seen_pass and heldout_pass and training_contract_pass
    per_pair = {}
    for pair in COMBINATIONS:
        key = f"{pair[0]}{pair[1]}"
        per_pair[key] = [
            {"seed": row["seed"], "heldout": key in {
                f"{p[0]}{p[1]}" for p in row["heldout_pairs"]
            }, "joint_correct": [
                p["joint_correct"] for p in row["heldout"]["predictions"]
                if p["pair"] == list(pair)
            ]}
            for row in results
        ]
    return {
        "environment": runtime_metadata(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "schema_version": "adgi-factorized-typed-readout-v3",
        "experiment": "four_value_factorized_typed_context_readout",
        "scope": "synthetic typed-copy mechanism diagnostic; not natural-language generalization",
        "steps_per_seed": steps,
        "seeds": list(SEEDS),
        "factor_values": list(FACTOR_VALUES),
        "heldout_schedule": [[list(p) for p in h] for h in HELDOUT_BY_SEED],
        "training_pairs_per_seed": 12,
        "training_examples_per_pair_per_step": REPEATS_PER_PAIR,
        "training_permutation_counts_per_pair": {"0": REPEATS_PER_PAIR // 2, "1": REPEATS_PER_PAIR // 2},
        "model_config": {"d_model": 32, "n_heads": 4, "dropout": 0.0, "value_classes": 4, "type_classes": 2, "output_role_queries": 2},
        "parameter_counts": parameter_counts(FactorizedTypedReadout()),
        "parameter_count_scope": "lightweight standalone factorized readout; not parameter-matched to decoder-only NativeTransformer",
        "scientific_scope": "tests whether explicit type-factorized readout solves this synthetic typed-copy split; not evidence of natural-language composition or production LCSI integration",
        "optimizer_config": {"name": "AdamW", "learning_rate": 0.006, "weight_decay": 0.0, "gradient_clip_norm": 1.0},
        "output_contract": {
            "order": ["content", "channel"],
            "neural_output_representation": "class indices 0..3; generate() does not return vocabulary token IDs",
            "output_class_indices": list(FACTOR_VALUES),
            "class_index_to_token_id": {str(index): OUTPUT_IDS[index] for index in FACTOR_VALUES},
            "shared_output_token_ids": list(OUTPUT_IDS),
            "copy_oracle_output_representation": "vocabulary token IDs",
            "generation_api_calls_per_pair_per_permutation": 1,
            "second_field_conditioning": "first predicted class index",
        },
        "heldout_probes_per_seed": 8,
        "heldout_gate_interpretation": "0.95 over 8 deterministic probes requires 8/8 correct; not a confidence interval",
        "copy_oracle": {"all_16_pairs_both_permutations_pass": oracle_pass, "predictions": oracle_rows},
        "matching_schedule_unique": matching_schedule_unique,
        "per_seed": results,
        "per_pair_across_seeds": per_pair,
        "mean_heldout_joint_accuracy": sum(r["heldout"]["joint_accuracy"] for r in results) / len(results),
        "minimum_per_seed_heldout_joint_accuracy": min(r["heldout"]["joint_accuracy"] for r in results),
        "acceptance_threshold": MIN_ACCURACY,
        "acceptance_gates": {
            "copy_oracle_all_pairs_both_orders": oracle_pass,
            "heldout_matchings_are_unique": matching_schedule_unique,
            "seen_joint_accuracy_each_seed": seen_pass,
            "heldout_joint_accuracy_each_seed": heldout_pass,
            "all_parameters_receive_gradients_and_update_each_seed": training_contract_pass,
        },
        "accepted": accepted,
    }


if __name__ == "__main__":
    result = run_experiment()
    artifact_path = Path("artifacts/typed_context_readout_diagnostic.json")
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("FACTORISED_READOUT_ACCEPTANCE=" + ("ACCEPTED" if result["accepted"] else "NOT_ACCEPTED"))
    if not result["accepted"]:
        raise SystemExit(2)
