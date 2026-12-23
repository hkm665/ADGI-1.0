"""Uncertainty-aware compositional context experiment.

The model must predict a singleton when both factors are present, a uniform
two-candidate distribution when one independent factor is hidden, and a
uniform four-candidate distribution when both are hidden. Synthetic mechanism
research only; this is not a natural-language understanding benchmark.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from adgi.native_transformer import NativeTransformerConfig, build_model

SEEDS = (1729, 2718, 31415, 42424, 65537)
STEPS = 1600
BATCH_SIZE = 32
EVAL_BATCHES = 32
LEARNING_RATE = 0.006
TOKEN_A, TOKEN_B = 40, 41
CHANNEL_A, CHANNEL_B = 0, 3
# Experiment-local reserved IDs, disjoint from every ordinary synthetic input
# token and all six real ADGI context channels. This toy vocabulary is not the
# full ByteTokenizer vocabulary.
MASK_CONTENT_TOKEN = 64
MASK_CHANNEL_TYPE = 6
MODEL_VOCAB_SIZE = 66
MODEL_CONTEXT_TYPES = 7
TARGETS = (20, 21, 22, 23)
MASKS = ("complete", "content_missing", "channel_missing", "both_missing")


def make_batch(size: int, generator: torch.Generator):
    if size % 4:
        raise ValueError("batch size must be divisible by four")
    factors = torch.arange(4).repeat(size // 4)
    factors = factors[torch.randperm(size, generator=generator)]
    content = factors // 2
    channel = factors % 2
    x = torch.tensor([[1, 10, 2]]).repeat(size, 1)
    tokens = torch.where(content == 0, TOKEN_A, TOKEN_B).unsqueeze(1)
    types = torch.where(channel == 0, CHANNEL_A, CHANNEL_B).unsqueeze(1)
    target = 20 + 2 * content + channel
    return x, tokens, types, content, channel, target


def candidate_mask(content: torch.Tensor, channel: torch.Tensor, mode: str):
    """Boolean [batch, vocab=MODEL_VOCAB_SIZE] support of all targets consistent with evidence."""
    rows = []
    for c, h in zip(content.tolist(), channel.tolist()):
        if mode == "complete":
            candidates = [20 + 2 * c + h]
        elif mode == "content_missing":
            candidates = [20 + h, 22 + h]
        elif mode == "channel_missing":
            candidates = [20 + 2 * c, 21 + 2 * c]
        elif mode == "both_missing":
            candidates = list(TARGETS)
        else:
            raise ValueError(f"unknown evidence mode: {mode}")
        row = torch.zeros(MODEL_VOCAB_SIZE, dtype=torch.bool)
        row[candidates] = True
        rows.append(row)
    return torch.stack(rows)


def apply_evidence(tokens, types, content, channel, mode):
    tokens, types = tokens.clone(), types.clone()
    if mode in ("content_missing", "both_missing"):
        tokens.fill_(MASK_CONTENT_TOKEN)
    if mode in ("channel_missing", "both_missing"):
        types.fill_(MASK_CHANNEL_TYPE)
    return tokens, types


def soft_target_loss(logits: torch.Tensor, support: torch.Tensor):
    distribution = support.float()
    distribution = distribution / distribution.sum(dim=-1, keepdim=True)
    return -(distribution * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def build_training_evidence(tokens, types, content, channel, modes):
    """Apply a batch of evidence masks and build correctly sized soft targets."""
    input_tokens, input_types = tokens.clone(), types.clone()
    support = torch.zeros(tokens.shape[0], MODEL_VOCAB_SIZE, dtype=torch.bool)
    for index, mode in enumerate(MASKS):
        selected = modes == index
        if not selected.any():
            continue
        if mode in ("content_missing", "both_missing"):
            input_tokens[selected] = MASK_CONTENT_TOKEN
        if mode in ("channel_missing", "both_missing"):
            input_types[selected] = MASK_CHANNEL_TYPE
        support[selected] = candidate_mask(content[selected], channel[selected], mode)
    return input_tokens, input_types, support


def train(seed: int):
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)
    config = NativeTransformerConfig(vocab_size=MODEL_VOCAB_SIZE, context_types=MODEL_CONTEXT_TYPES, d_model=32, n_layers=1,
        n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0)
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed + 701)
    for _ in range(STEPS):
        x, tokens, types, content, channel, _ = make_batch(BATCH_SIZE, generator)
        # Uniformly expose all four evidence levels during training.
        modes = torch.randint(0, 4, (BATCH_SIZE,), generator=generator)
        input_tokens, input_types, support = build_training_evidence(
            tokens, types, content, channel, modes
        )
        model.train()
        output = model(x, context_input_ids=input_tokens, context_type_ids=input_types)
        logits = output["logits"][:, 2, :]
        loss = soft_target_loss(logits, support)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


def evaluate(model, mode: str, seed: int):
    generator = torch.Generator().manual_seed(seed + 9001)
    total_mass, entropies, uniform_errors, exact_correct = [], [], [], 0
    count = 0
    model.eval()
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            x, tokens, types, content, channel, target = make_batch(BATCH_SIZE, generator)
            tokens, types = apply_evidence(tokens, types, content, channel, mode)
            support = candidate_mask(content, channel, mode)
            logits = model(x, context_input_ids=tokens, context_type_ids=types)["logits"][:, 2, :]
            probs = torch.softmax(logits, dim=-1)
            mass = (probs * support).sum(dim=-1)
            conditional = (probs * support) / mass.unsqueeze(-1).clamp_min(1e-12)
            entropy = -(conditional * conditional.clamp_min(1e-12).log()).sum(dim=-1)
            k = support.sum(dim=-1).float()
            ideal = 1.0 / k
            error = ((conditional - ideal.unsqueeze(-1)) * support).abs().amax(dim=-1)
            prediction = probs.argmax(dim=-1)
            exact_correct += int((prediction == target).sum().item())
            total_mass.extend(mass.tolist())
            entropies.extend(entropy.tolist())
            uniform_errors.extend(error.tolist())
            count += target.numel()
    return {
        "candidate_count": int(support.sum(dim=-1)[0].item()),
        "candidate_mass_mean": statistics.mean(total_mass),
        "candidate_mass_min": min(total_mass),
        "conditional_entropy_mean": statistics.mean(entropies),
        "target_entropy": math.log(int(support.sum(dim=-1)[0].item())),
        "uniform_probability_max_abs_error_mean": statistics.mean(uniform_errors),
        "exact_target_accuracy": exact_correct / count,
    }


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False
    rows = []
    for seed in SEEDS:
        model = train(seed)
        rows.append({"seed": seed, "results": {
            mode: evaluate(model, mode, seed) for mode in MASKS
        }})
    aggregate = {}
    for mode in MASKS:
        aggregate[mode] = {
            key: statistics.mean(row["results"][mode][key] for row in rows)
            for key in ("candidate_mass_mean", "candidate_mass_min",
                        "conditional_entropy_mean",
                        "uniform_probability_max_abs_error_mean",
                        "exact_target_accuracy")
        }
        aggregate[mode]["target_entropy"] = rows[0]["results"][mode]["target_entropy"]
    per_seed_passes = {
        mode: sum(
            row["results"][mode]["candidate_mass_min"] >= 0.95
            and abs(row["results"][mode]["conditional_entropy_mean"]
                    - row["results"][mode]["target_entropy"]) <= 0.15
            and row["results"][mode]["uniform_probability_max_abs_error_mean"] <= 0.10
            for row in rows
        ) for mode in MASKS
    }
    gates = {
        "complete_context_is_decisive": (
            aggregate["complete"]["candidate_mass_min"] >= 0.95
            and aggregate["complete"]["exact_target_accuracy"] >= 0.95
            and aggregate["complete"]["conditional_entropy_mean"] <= 0.15
        ),
        "one_factor_missing_preserves_two_way_uncertainty": all(
            aggregate[mode]["candidate_mass_min"] >= 0.95
            and abs(aggregate[mode]["conditional_entropy_mean"] - math.log(2)) <= 0.15
            and aggregate[mode]["uniform_probability_max_abs_error_mean"] <= 0.10
            for mode in ("content_missing", "channel_missing")
        ),
        "both_factors_missing_preserves_four_way_uncertainty": (
            aggregate["both_missing"]["candidate_mass_min"] >= 0.95
            and abs(aggregate["both_missing"]["conditional_entropy_mean"] - math.log(4)) <= 0.15
            and aggregate["both_missing"]["uniform_probability_max_abs_error_mean"] <= 0.10
        ),
        "all_seed_evidence_calibration_passes": all(value == len(SEEDS) for value in per_seed_passes.values()),
    }
    result = {
        "schema_version": "adgi-uncertainty-composition-v1",
        "experiment": "five_seed_uncertainty_aware_factorial_context",
        "seeds": list(SEEDS), "steps_per_seed": STEPS,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "target_mapping": "target = 20 + 2*content_bit + channel_bit",
        "missing_evidence_semantics": {
            "complete": "one identifiable target; entropy 0",
            "content_missing": "two candidates indexed by observed channel; entropy ln(2)",
            "channel_missing": "two candidates indexed by observed content; entropy ln(2)",
            "both_missing": "four candidates; entropy ln(4)",
        },
        "per_seed": rows, "aggregate": aggregate,
        "per_seed_pass_counts": per_seed_passes,
        "acceptance_gates": gates,
        "failed_acceptance_gates": [name for name, passed in gates.items() if not passed],
        "mechanism_acceptance": all(gates.values()),
        "interpretation": (
            "Synthetic information-boundary and uncertainty-calibration experiment only. "
            "It does not establish natural-language understanding, factuality, or production quality."
        ),
    }
    path = Path("artifacts/context_uncertainty_experiment.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("SCIENTIFIC_ACCEPTANCE=" + ("ACCEPTED" if all(gates.values()) else "NOT_ACCEPTED"))
    if not all(gates.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
